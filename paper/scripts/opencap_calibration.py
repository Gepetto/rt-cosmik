#!/usr/bin/env python3
"""Calibration from a walking person on the second dataset, against its checkerboard (Section S-III).

Each walking trial gets extrinsics from the subject's other walking trials, is replayed
under them in each camera configuration, and is scored as the checkerboard runs are.
Needs the folder of ``scripts/opencap.py`` (``--evaluation``: synchronised views,
reference and checkerboard runs, their scores) and the recorded views of the static
trials (``--views``). Writes under ``--out``: calibration/, runs/, geometry.csv,
recordings.csv, trials.csv and calibration.md. CPU only: about 5 minutes on 8 cores.

    python3 paper/scripts/opencap_calibration.py calibrate --dataset /path/to/LabValidation_withVideos
    python3 paper/scripts/opencap_calibration.py replay --dataset ... --views /path/to/views
    python3 paper/scripts/opencap_calibration.py report --dataset ...
    python3 paper/scripts/opencap_calibration.py report --published        (from the published results)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtcosmik_paper import PAPER, REPO  # noqa: E402
from rtcosmik_paper.jobs import run_all, use_settings  # noqa: E402
from rtcosmik_paper.settings import COMFI  # noqa: E402

PUBLISHED = PAPER / "results" / "opencap_calibration"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["calibrate", "replay", "report"])
    ap.add_argument("--dataset", type=Path, help="LabValidation_withVideos")
    ap.add_argument("--views", type=Path, default=None, help="the recorded views (replay)")
    ap.add_argument("--evaluation", type=Path, default=REPO / "output" / "paper" / "opencap",
                    help="the folder of scripts/opencap.py")
    ap.add_argument("--out", type=Path, default=REPO / "output" / "paper" / "opencap_calibration")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--release-thorax", action="store_true")
    ap.add_argument("--published", type=Path, nargs="?", const=PUBLISHED, default=None,
                    help="report: from the published geometry, refusals and scores in this folder "
                         "(default paper/results/opencap_calibration) and the published checkerboard scores")
    args = ap.parse_args()
    use_settings(COMFI)
    import pandas as pd
    from rtcosmik_paper import opencap as oc
    from rtcosmik_paper import opencap_calibration as cal
    from rtcosmik_paper.opencap_runs import replay_arm

    args.out.mkdir(parents=True, exist_ok=True)
    if args.published is None and args.dataset is None:
        ap.error("--dataset is needed, unless report --published")
    if args.stage == "calibrate":
        geometry, recordings = cal.calibrate(args.dataset, args.evaluation, args.out)
        pd.DataFrame(geometry).to_csv(args.out / "geometry.csv", index=False)
        pd.DataFrame(recordings).to_csv(args.out / "recordings.csv", index=False)
    elif args.stage == "replay":
        if args.views is None:
            ap.error("replay needs --views")
        jobs = [(str(args.dataset), str(args.views), str(args.evaluation), subject, tag, not args.release_thorax,
                 str(args.out / "runs"), str(args.out / "calibration"))
                for tag in oc.ARMS for subject in oc.SUBJECTS]
        for subject, tag, count in run_all(replay_arm, jobs, args.workers):
            print(f"  {subject} {tag}: {count} trials", flush=True)
    else:
        if args.published:
            source, board = args.published, PAPER / "results" / "opencap" / "trials.csv"
            human = pd.read_csv(source / "trials.csv")
        else:
            source, board = args.out, args.evaluation / "results" / "trials.csv"
            human = cal.score(args.dataset, args.evaluation, args.out)
            human.to_csv(args.out / "trials.csv", index=False)
        text = cal.report(pd.read_csv(source / "geometry.csv"), pd.read_csv(source / "recordings.csv"),
                          human, pd.read_csv(board))
        (args.out / "calibration.md").write_text(text)
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
