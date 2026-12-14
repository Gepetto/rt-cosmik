#!/usr/bin/env python3
"""Table I's runs: the RTMPose + LSTM baseline, NLF-2D and NLF-3D, on COMFI's 108 trials, scored.

Needs the reference (``scripts/reference.py``). The NLF runs replay the recorded NLF
views, one ``<participant>/<task>.npz`` per trial (``--views``); the baseline reads
COMFI's RTMPose keypoints and runs OpenCap's LSTM augmenter (``--augmenter``, default
``rtcosmik_paper/models/augmenter``). CPU only: about 55 minutes on 8 cores.

    python3 paper/scripts/table1.py --dataset /path/to/COMFI --views /path/to/views [--arms nlf_0-2-4-6 ...]

Writes the runs to ``<out>/runs/<participant>/<task>/<arm>/`` (the toolbox's output
files), and per arm one row of scores per trial to ``<out>/results/<arm>.csv`` and
one per scored degree of freedom to ``<out>/results/<arm>_per_dof.csv`` (default
``<out>`` = output/paper; reference read from ``<out>/reference``). Trials already
scored there are skipped. ``--compare [FOLDER]`` then sets the scores beside the
published ones (``paper/results/table1``). ``--release-thorax`` places the thoracic
joint as the toolbox now does, instead of as the published numbers did.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtcosmik_paper import PAPER, REPO  # noqa: E402
from rtcosmik_paper.jobs import run_all, use_settings  # noqa: E402
from rtcosmik_paper.settings import COMFI  # noqa: E402


def scored(path):
    """``(participant, task)`` already scored in a results file."""
    if not path.exists():
        return set()
    with open(path) as handle:
        return {(r["participant"], r["task"]) for r in csv.DictReader(handle) if r["status"] == "ok"}


def append(path, fields, rows):
    fresh = not path.exists()
    with open(path, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if fresh:
            writer.writeheader()
        writer.writerows(rows)


def compare(results, published, arms):
    """Print, per arm, how many trials differ from the published scores, and by how much at most."""
    for name in arms:
        new_path, old_path = results / f"{name}.csv", published / f"{name}.csv"
        if not (new_path.exists() and old_path.exists()):
            continue
        with open(new_path) as handle:
            new = {(r["participant"], r["task"]): r for r in csv.DictReader(handle) if r["status"] == "ok"}
        with open(old_path) as handle:
            old = {(r["participant"], r["task"]): r for r in csv.DictReader(handle)}
        common = sorted(set(new) & set(old))
        worst = max((abs(float(new[k]["causal_rmse_mean"]) - float(old[k]["causal_rmse_mean"])), k)
                    for k in common) if common else (float("nan"), None)
        # The published study files (Table S1) count the frames paired with the time-aligned reference.
        fields = ("causal_rmse_mean", "aligned_rmse_mean", "jitter_deg") + (
            ("frames",) if "variant" not in next(iter(old.values())) else ())
        differ = [k for k in common if any(new[k][f] != old[k][f] for f in fields)]
        where = f" ({' '.join(worst[1])})" if worst[0] > 0 else ""
        print(f"{name}: {len(common)} trials beside the published ones, {len(differ)} differ; "
              f"largest whole-body RMSE difference {worst[0]:.3f} deg{where}")


def main(default_arms=None, published=PAPER / "results" / "table1", description=__doc__):
    ap = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True, help="COMFI's root folder")
    ap.add_argument("--views", type=Path, default=None, help="the recorded NLF views (for the NLF runs)")
    ap.add_argument("--augmenter", type=Path, default=None, help="OpenCap's LSTM models (for the baseline)")
    ap.add_argument("--out", type=Path, default=REPO / "output" / "paper")
    ap.add_argument("--reference", type=Path, default=None, help="default <out>/reference")
    ap.add_argument("--arms", nargs="*", default=None, help="default: every run of the table")
    ap.add_argument("--participants", nargs="*")
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--trials", nargs="*", metavar="PARTICIPANT/TASK", help="these trials only")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--release-thorax", action="store_true")
    ap.add_argument("--keep-landmarks", action="store_true",
                    help="keep the landmark files written from the views (about 12 MB a trial)")
    ap.add_argument("--compare", type=Path, nargs="?", const=published, default=None)
    args = ap.parse_args()
    use_settings(COMFI)
    from rtcosmik_paper import comfi
    from rtcosmik_paper.arms import FIELDS, run_trial
    from rtcosmik_paper.scoring import DOF_FIELDS

    arms = args.arms or default_arms or [name for name in comfi.CONFIGURATIONS if name not in comfi.VIEWS_OF]
    if args.views is None and any(comfi.CONFIGURATIONS.get(name, ("fuse3d",))[0] != "baseline" for name in arms):
        ap.error("the NLF runs need --views")
    results = args.out / "results"
    results.mkdir(parents=True, exist_ok=True)
    reference = args.reference or args.out / "reference"
    chosen = {tuple(trial.split("/")) for trial in args.trials or ()}
    trials = [(p, t) for p, t in comfi.trials(args.dataset, args.participants, args.tasks)
              if (not chosen or (p, t) in chosen)
              and any((p, t) not in scored(results / f"{name}.csv") for name in arms)]
    jobs = [(str(args.dataset), args.views and str(args.views), str(reference), str(args.out), p, t,
             [name for name in arms if (p, t) not in scored(results / f"{name}.csv")],
             not args.release_thorax, args.keep_landmarks, args.augmenter and str(args.augmenter))
            for p, t in trials]
    print(f"{len(jobs)} trials, {len(arms)} arms", flush=True)
    failed = 0
    for rows in run_all(run_trial, jobs, args.workers):
        for row in rows:
            name, p, t = row["configuration"], row["participant"], row["task"]
            if row["status"] == "ok":
                with open(args.out / "runs" / p / t / name / "per_dof.csv") as handle:
                    dofs = [{"participant": p, "task": t, **d} for d in csv.DictReader(handle)]
                append(results / f"{name}_per_dof.csv", ["participant", "task"] + DOF_FIELDS, dofs)
            append(results / f"{name}.csv", FIELDS, [row])
            failed += row["status"] != "ok"
            print(f"  {p} {t} {name}: "
                  + (f"{row['causal_rmse_mean']} deg" if row["status"] == "ok" else row["status"]), flush=True)
    print(f"done, {failed} failed: {results}")
    if args.compare:
        compare(results, args.compare, arms)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
