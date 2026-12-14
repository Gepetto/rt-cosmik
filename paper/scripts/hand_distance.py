#!/usr/bin/env python3
"""The distance from each hand to the robot's end effector, on the robot tasks: each run against the reference.

Per trial and hand: the signed error of the distance from the hand centre to the
Panda's hand frame, its upper percentiles, and the close approaches missed below
each threshold of ``rtcosmik_paper.hand_distance``, causal and aligned. Needs the runs
(``scripts/table1.py``), the reference (``scripts/reference.py``), and COMFI's robot
states and video timestamps. Under ``<out>/hand/``: ``<run>.csv`` per trial and hand,
``pooled.csv``, ``skipped.csv`` (trials and hands left out, with the reason) and
``frames/`` (per-frame distances).

    python3 paper/scripts/hand_distance.py --dataset /path/to/COMFI [--out output/paper]

``tables.py`` then writes the distance columns of Table S5.
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtcosmik_paper import REPO  # noqa: E402
from rtcosmik_paper.jobs import use_settings  # noqa: E402
from rtcosmik_paper.settings import COMFI  # noqa: E402

import numpy as np  # noqa: E402

RUNS = ["nlf_0-2-4-6", "nlf_0-2", "nlf_0-4", "nlf_0", "nlf2d_0-2-4-6", "mmpose_0-2-4-6"]
HANDS = ("left", "right")
ID_FIELDS = ["arm", "participant", "task", "hand"]
SKIP_FIELDS = ["participant", "task", "arm", "hand", "reason"]
VERDICT_FIELDS = ["keep", "missed_threshold_mm", "missed_pct", "abs_p99_ok", "over_p95_ok", "missed_ok"]


def skip(participant, task, reason, arm="all", hand="all"):
    return dict(zip(SKIP_FIELDS, (participant, task, arm, hand, reason)))


def hand_centres(run_dir, subject):
    """(F, 2, 3) left and right hand centres by video frame, NaN where the run has none."""
    from rtcosmik_paper import robot, scoring
    from rtcosmik_paper.reba import joint_names
    q, _ = scoring.by_frame(run_dir, joint_names(run_dir))
    skeleton = robot.Skeleton(run_dir, *subject, q)
    index = [robot.SEGMENT_NAMES.index(f"{h}_hand") for h in HANDS]
    out = np.full((len(q), 2, 3), np.nan)
    for frame in np.flatnonzero(np.isfinite(q).all(1)):
        out[frame] = skeleton.segments(frame)[index].mean(axis=1)
    return out


def effector_positions(arm, by_frame):
    """(F, 3) origin of the Panda's hand frame by video frame, NaN without a robot state."""
    out = np.full((max(by_frame) + 1, 3), np.nan)
    for frame, joints in by_frame.items():
        out[frame] = arm.place(joints)[1]
    return out


def one_trial(job):
    """Every run of one trial: (rows, {(run, hand): per-frame distances}, skipped)."""
    out_root, reference_root, dataset, participant, task, arms, published = job
    from rtcosmik_paper import comfi, hand_distance as hd, robot, scoring, thorax
    from rtcosmik_paper.reba import joint_names
    thorax.select(published)
    why = lambda exc: f"{type(exc).__name__}: {exc}"
    by_frame = robot.robot_frames(participant, task, dataset)
    if not by_frame:
        return [], {}, [skip(participant, task, "no robot states")]
    ref_dir = Path(reference_root) / participant / task
    if not (ref_dir / "joint_angles.csv").exists():
        return [], {}, [skip(participant, task, "no reference run")]
    try:
        height, weight, gender = comfi.subject(dataset, participant)
        reference = hand_centres(ref_dir, (height, weight, gender))
        q_ref, _ = scoring.by_frame(ref_dir, joint_names(ref_dir))
        effector = effector_positions(robot.Robot(participant, dataset), by_frame)
        offset = comfi.clock_offset(participant, task)
    except Exception as exc:
        return [], {}, [skip(participant, task, why(exc))]
    rows, series, skipped = [], {}, []
    for arm in arms:
        run_dir = Path(out_root) / "runs" / participant / task / arm
        try:
            names = joint_names(run_dir)
            lag = scoring.joint_lag(names, scoring.by_frame(run_dir, names)[0], q_ref)[0]
            estimate = hand_centres(run_dir, (height, weight, gender))
        except Exception as exc:
            skipped.append(skip(participant, task, why(exc), arm))
            continue
        arrays = {}
        for k, hand in enumerate(HANDS):
            try:
                row, distances = hd.score_hand(estimate[:, k], reference[:, k], effector, offset, lag)
            except ValueError as exc:
                skipped.append(skip(participant, task, str(exc), arm, hand))
                continue
            rows.append({"arm": arm, "participant": participant, "task": task, "hand": hand, **row})
            series[arm, hand] = distances
            arrays.update({f"{hand}_{key}_mm": d for key, d in distances.items()})
        if arrays:
            target = Path(out_root) / "hand" / "frames" / arm
            target.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target / f"{participant}_{task}.npz", clock_offset=offset, lag=lag, **arrays)
    return rows, series, skipped


def write(path, fields, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(out, arms, rows, series, skipped):
    """The CSV files; ``series`` is ``{(run, hand, task or "all"): [per-frame distances]}``.

    Returns the pooled rows. ``skipped`` in pooled.csv counts what that row leaves out.
    """
    from rtcosmik_paper import hand_distance as hd
    out.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        write(out / f"{arm}.csv", ID_FIELDS + hd.ROW_FIELDS, [r for r in rows if r["arm"] == arm])
    write(out / "skipped.csv", SKIP_FIELDS, skipped)
    pooled = []
    for (arm, hand, task), trials in sorted(series.items()):
        row = hd.pool(trials)
        left_out = sum(s["arm"] in ("all", arm) and s["hand"] in ("all", hand)
                       and task in ("all", s["task"]) for s in skipped)
        pooled.append({"arm": arm, "hand": hand, "task": task, "trials": len(trials),
                       "skipped": left_out, **row, **hd.decide(row)})
    write(out / "pooled.csv", ["arm", "hand", "task", "trials", "skipped"] + hd.POOLED_FIELDS
          + VERDICT_FIELDS, pooled)
    return pooled


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True, help="COMFI's root folder")
    ap.add_argument("--out", type=Path, default=REPO / "output" / "paper",
                    help="holds runs/ and reference/; the analysis goes to <out>/hand")
    ap.add_argument("--reference", type=Path, default=None, help="default <out>/reference")
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--release-thorax", action="store_true",
                    help="scale the skeletons with the toolbox's thoracic joint (rtcosmik_paper.thorax)")
    args = ap.parse_args()
    use_settings(COMFI)
    from rtcosmik_paper import robot

    reference = args.reference or args.out / "reference"
    jobs = []
    for participant in sorted(p.name for p in (args.out / "runs").iterdir() if p.is_dir()):
        for task in robot.ROBOT_TASKS:
            arms = [a for a in args.runs if (args.out / "runs" / participant / task / a / "joint_angles.csv").exists()]
            if arms:
                jobs.append((str(args.out), str(reference), str(args.dataset), participant, task, arms,
                             not args.release_thorax))
    rows, series, skipped = [], {}, []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for job, (trial_rows, trial_series, trial_skipped) in zip(jobs, pool.map(one_trial, jobs)):
            for s in trial_skipped:
                print("  skipped " + " ".join(s.values()), flush=True)
            rows += trial_rows
            skipped += trial_skipped
            for (arm, hand), distances in trial_series.items():
                for key in ((arm, hand, "all"), (arm, hand, job[4])):
                    series.setdefault(key, []).append(distances)
    pooled = write_outputs(args.out / "hand", args.runs, rows, series, skipped)
    for arm in args.runs:
        hands = {r["hand"]: r for r in pooled if r["arm"] == arm and r["task"] == "all"}
        if set(hands) == set(HANDS):
            print(f"{arm}: " + ", ".join(f"{h} {r['trials']} trials ({r['skipped']} skipped)"
                                         for h, r in hands.items()), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
