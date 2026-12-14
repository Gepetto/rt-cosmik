#!/usr/bin/env python3
"""The second dataset (OpenCap's LabValidation): the paper's pipeline with 5, 3 and 2 cameras, scored.

Stages, each resumable, run in this order:

    sync       the cameras of each trial synchronised on their landmarks, the video clock
               set on the motion capture's (from the recorded views)
    reference  the motion-capture markers through the toolbox's model and IK
    replay     NLF-3D with 5, 3 and 2 cameras from the synchronised views
    report     scores and tables, OpenCap's released video results beside ours

    python3 paper/scripts/opencap.py sync --dataset /path/to/LabValidation_withVideos --views VIEWS

``--dataset`` is OpenCap's LabValidation_withVideos folder; ``--views`` holds the NLF
views recorded on each trial's five videos (``<subject>/<trial>.npz`` and ``.json``).
Writes under ``--out`` (default output/paper/opencap): ``calibration/``, ``synced/``,
``runs/`` and ``results/`` (``tables.md``: Tables S2 and S3 and the numbers of the
text). CPU only: about 7 minutes on 8 cores for the four stages. ``report --published``
writes the tables from the published scores (``paper/results/opencap``) without any run.
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtcosmik_paper import PAPER, REPO  # noqa: E402
from rtcosmik_paper.jobs import run_all, use_settings  # noqa: E402
from rtcosmik_paper.settings import COMFI  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["sync", "reference", "replay", "report"])
    ap.add_argument("--dataset", type=Path, required=True, help="LabValidation_withVideos")
    ap.add_argument("--views", type=Path, default=None, help="the recorded views (sync and replay)")
    ap.add_argument("--out", type=Path, default=REPO / "output" / "paper" / "opencap")
    ap.add_argument("--subjects", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--release-thorax", action="store_true")
    ap.add_argument("--published", type=Path, nargs="?", const=PAPER / "results" / "opencap", default=None,
                    help="report: the tables from the published scores (default paper/results/opencap)")
    args = ap.parse_args()
    use_settings(COMFI)
    from rtcosmik_paper import opencap as oc
    from rtcosmik_paper import opencap_runs as runs
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s | %(levelname)s | %(message)s")
    subjects = args.subjects or list(oc.SUBJECTS)
    published = not args.release_thorax
    if args.stage in ("sync", "replay") and args.views is None:
        ap.error(f"{args.stage} needs --views")
    if args.stage == "sync":
        jobs = [(str(args.dataset), str(args.views), str(args.out), s) for s in subjects]
        for subject, count in run_all(runs.sync_subject, jobs, args.workers):
            print(f"  {subject}: {count} trials synchronised", flush=True)
    elif args.stage == "reference":
        jobs = [(str(args.dataset), str(args.out), s, published) for s in subjects]
        for subject, count in run_all(runs.reference_subject, jobs, args.workers):
            print(f"  {subject}: {count} reference runs", flush=True)
    elif args.stage == "replay":
        jobs = [(str(args.dataset), str(args.views), str(args.out), s, tag, published)
                for tag in oc.ARMS for s in subjects]
        for subject, tag, count in run_all(runs.replay_arm, jobs, args.workers):
            print(f"  {subject} {tag}: {count} runs", flush=True)
    else:
        from rtcosmik_paper import opencap_report
        opencap_report.write(Path(args.dataset), Path(args.out), subjects, args.workers, args.published)
    return 0


if __name__ == "__main__":
    sys.exit(main())
