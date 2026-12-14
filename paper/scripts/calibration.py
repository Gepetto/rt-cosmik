#!/usr/bin/env python3
"""Calibration from a walking person, and the sensitivity to the extrinsics, on COMFI (Section S-III).

Stages, each writing under ``<out>/calibration``:

    calibrate  extrinsics from each participant's walks -> cam_params/, geometry.csv, recordings.csv
    replay     the six evaluation tasks under the walking calibration -> runs/, results/calib_human.csv
    perturb    the same under perturbed dataset extrinsics -> runs/, results/<perturbation>.csv
    report     calibration.md

``calibrate`` needs the recorded views of the walking recordings (``--walks``,
``<participant>/CircularWalking.npz`` and ``StraightWalking.npz``) and of the evaluation
trials (``--views``); ``replay`` and ``perturb`` need the evaluation views and the
reference (``scripts/reference.py``). The hand-to-robot distance under each calibration
is ``scripts/hand_distance.py --out <out>/calibration --reference <out>/reference --runs
calib_human rot_0.5 ...``; ``report`` adds it when ``<out>/calibration/hand/pooled.csv``
exists. ``report`` compares with the scores under the dataset calibration: NLF-3D on
cameras 0, 2, 4 and 6 (``--baseline``, default the published scores). CPU only:
``replay`` about 8 minutes on 8 cores, ``perturb`` about 75.

    python3 paper/scripts/calibration.py calibrate --dataset /path/to/COMFI --walks /path/to/walks --views /path/to/views
    python3 paper/scripts/calibration.py replay --dataset /path/to/COMFI --views /path/to/views
    python3 paper/scripts/calibration.py perturb --dataset /path/to/COMFI --views /path/to/views
    python3 paper/scripts/calibration.py report
    python3 paper/scripts/calibration.py report --published    (from the published results)
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtcosmik_paper import PAPER, REPO  # noqa: E402
from rtcosmik_paper.jobs import run_all, use_settings  # noqa: E402
from rtcosmik_paper.settings import COMFI  # noqa: E402

PUBLISHED = PAPER / "results" / "table1" / "nlf_0-2-4-6.csv"
PUBLISHED_HAND = PAPER / "results" / "applications" / "hand" / "pooled.csv"


def write(path, rows, fields=None):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["calibrate", "replay", "perturb", "report"])
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--views", type=Path, help="recorded views of the evaluation trials")
    ap.add_argument("--walks", type=Path, help="recorded views of the walking recordings")
    ap.add_argument("--out", type=Path, default=REPO / "output" / "paper",
                    help="holds reference/; the study goes to <out>/calibration")
    ap.add_argument("--reference", type=Path, default=None, help="default <out>/reference")
    ap.add_argument("--trials", nargs="+", default=None, metavar="PARTICIPANT/TASK",
                    help="replay only these trials (default all)")
    ap.add_argument("--baseline", type=Path, default=PUBLISHED,
                    help="scores under the dataset calibration (default the published NLF-3D, cameras 0-2-4-6)")
    ap.add_argument("--baseline-hand", type=Path, default=PUBLISHED_HAND,
                    help="the pooled hand distance under the dataset calibration (its NLF-3D, cameras 0-2-4-6 rows)")
    ap.add_argument("--published", type=Path, nargs="?", const=PAPER / "results" / "calibration", default=None,
                    help="report: read geometry, refusals, scores and hand distance from here "
                         "(default paper/results/calibration) instead of <out>/calibration")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--release-thorax", action="store_true")
    args = ap.parse_args()
    use_settings(COMFI)
    import pandas as pd
    from rtcosmik_paper import comfi
    from rtcosmik_paper import calibration_study as cs
    from rtcosmik_paper.arms import FIELDS

    study = args.out / "calibration"
    study.mkdir(parents=True, exist_ok=True)
    if args.stage != "report" and (args.dataset is None or args.views is None):
        ap.error(f"{args.stage} needs --dataset and --views")
    if args.stage == "calibrate":
        if args.walks is None:
            ap.error("calibrate needs --walks")
        geometry, recordings = cs.calibrate(args.dataset, args.walks, args.views, study)
        write(study / "geometry.csv", geometry)
        write(study / "recordings.csv", recordings)
    elif args.stage in ("replay", "perturb"):
        tags = [cs.HUMAN] if args.stage == "replay" else list(cs.PERTURBATIONS)
        trials = [(p, t) for p, t in comfi.trials(args.dataset)
                  if (args.views / p / f"{t}.npz").exists()
                  and (args.trials is None or f"{p}/{t}" in args.trials)]
        jobs = [(str(args.dataset), str(args.views), str(args.reference or args.out / "reference"), str(study),
                 p, t, tags, not args.release_thorax) for p, t in trials]
        print(f"{len(jobs)} trials, {len(jobs) * len(tags)} replays", flush=True)
        rows = {tag: [] for tag in tags}
        for trial_rows in run_all(cs.replay_trial, jobs, args.workers):
            for row in trial_rows:
                rows[row["configuration"]].append(row)
                if row["status"] != "ok":
                    print(f"  {row['configuration']} {row['participant']}/{row['task']}: {row['status']}", flush=True)
        (study / "results").mkdir(exist_ok=True)
        for tag, tag_rows in rows.items():
            write(study / "results" / f"{tag}.csv", sorted(tag_rows, key=lambda r: (r["participant"], r["task"])),
                  FIELDS)
    else:
        source = args.published or study
        results = {tag: pd.read_csv(source / "results" / f"{tag}.csv", dtype={"participant": str})
                   for tag in [cs.HUMAN] + list(cs.PERTURBATIONS) if (source / "results" / f"{tag}.csv").exists()}
        hand = None
        if (source / "hand" / "pooled.csv").exists():
            dataset_hand = pd.read_csv(args.baseline_hand)
            dataset_hand = dataset_hand[dataset_hand.arm == "nlf_0-2-4-6"].assign(arm="dataset")
            hand = pd.concat([dataset_hand, pd.read_csv(source / "hand" / "pooled.csv")])
        text = cs.report(pd.read_csv(source / "geometry.csv", dtype={"participant": str}),
                         pd.read_csv(source / "recordings.csv", dtype={"participant": str}),
                         pd.read_csv(args.baseline, dtype={"participant": str}), results, hand)
        (study / "calibration.md").write_text(text)
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
