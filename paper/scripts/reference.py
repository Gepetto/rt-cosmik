#!/usr/bin/env python3
"""Build the reference of COMFI's trials: the motion-capture markers through the toolbox's model and IK.

Every estimate of the paper is scored against it (rtcosmik_paper.reference). CPU only:
about 4 minutes for the 108 trials on 8 cores.

    python3 paper/scripts/reference.py --dataset /path/to/COMFI [--participants 1012 ...] [--tasks Lifting ...]

Writes ``<out>/reference/<participant>/<task>/`` (default ``<out>`` = output/paper).
``--release-thorax`` places the thoracic joint as the toolbox now does, instead of
as the published numbers did (rtcosmik_paper.thorax).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtcosmik_paper import REPO  # noqa: E402
from rtcosmik_paper.jobs import run_all, use_settings  # noqa: E402
from rtcosmik_paper.settings import COMFI_MOCAP  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True, help="COMFI's root folder")
    ap.add_argument("--out", type=Path, default=REPO / "output" / "paper")
    ap.add_argument("--participants", nargs="*")
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--release-thorax", action="store_true")
    args = ap.parse_args()
    use_settings(COMFI_MOCAP)
    from rtcosmik_paper import comfi
    from rtcosmik_paper.reference import run_job

    trials = comfi.trials(args.dataset, args.participants, args.tasks)
    jobs = [(str(args.dataset), p, t, str(args.out / "reference"), not args.release_thorax)
            for p, t in trials]
    print(f"{len(jobs)} trials", flush=True)
    failed = 0
    for row in run_all(run_job, jobs, args.workers):
        print(f"  {row['participant']} {row['task']}: {row['status']}"
              + (f", {row['frames']} frames" if row["status"] == "ok" else ""), flush=True)
        failed += row["status"] != "ok"
    print(f"done, {failed} failed: {args.out / 'reference'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
