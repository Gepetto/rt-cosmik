#!/usr/bin/env python3
"""Table I's NLF-3D rows: replay the recorded NLF views of COMFI's trials in each camera configuration, and score them.

Needs the reference (``scripts/reference.py``) and the recorded views, one
``<participant>/<task>.npz`` per trial. CPU only: about 25 minutes for the 108 trials
and 4 configurations on 8 cores.

    python3 paper/scripts/table1_nlf.py --dataset /path/to/COMFI --views /path/to/views \\
        [--configurations nlf_0-2-4-6 nlf_0] [--participants 1012 ...] [--tasks Lifting ...]

Writes the runs to ``<out>/runs/<participant>/<task>/<configuration>/`` (the toolbox's
output files) and one score row per trial to ``<out>/results/<configuration>.csv``
(default ``<out>`` = output/paper; reference read from ``<out>/reference``). Trials
already scored there are skipped. ``--compare FOLDER`` then sets the scores beside
the published ones (``paper/results/table1``). ``--release-thorax`` places the
thoracic joint as the toolbox now does, instead of as the published numbers did.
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


def compare(results, published, configurations):
    """Print, per configuration, the largest per-trial difference from the published scores."""
    for name in configurations:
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
        differ = [k for k in common if any(new[k][f] != old[k][f] for f in ("frames", "causal_rmse_mean",
                                                                            "aligned_rmse_mean", "jitter_deg"))]
        where = f" ({' '.join(worst[1])})" if worst[0] > 0 else ""
        print(f"{name}: {len(common)} trials beside the published ones, {len(differ)} differ; "
              f"largest whole-body RMSE difference {worst[0]:.3f} deg{where}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True, help="COMFI's root folder")
    ap.add_argument("--views", type=Path, required=True, help="the recorded NLF views")
    ap.add_argument("--out", type=Path, default=REPO / "output" / "paper")
    ap.add_argument("--reference", type=Path, default=None, help="default <out>/reference")
    ap.add_argument("--configurations", nargs="*", default=None)
    ap.add_argument("--participants", nargs="*")
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--release-thorax", action="store_true")
    ap.add_argument("--keep-landmarks", action="store_true",
                    help="keep the landmark files written from the views (about 12 MB a trial)")
    ap.add_argument("--compare", type=Path, nargs="?", const=PAPER / "results" / "table1", default=None)
    args = ap.parse_args()
    use_settings(COMFI)
    from rtcosmik_paper import comfi
    from rtcosmik_paper.nlf import FIELDS, run_trial

    configurations = args.configurations or list(comfi.NLF_CONFIGURATIONS)
    results = args.out / "results"
    results.mkdir(parents=True, exist_ok=True)
    reference = args.reference or args.out / "reference"
    trials = [(p, t) for p, t in comfi.trials(args.dataset, args.participants, args.tasks)
              if any((p, t) not in scored(results / f"{name}.csv") for name in configurations)]
    jobs = [(str(args.dataset), str(args.views), str(reference), str(args.out), p, t, configurations,
             not args.release_thorax, args.keep_landmarks) for p, t in trials]
    print(f"{len(jobs)} trials x {len(configurations)} configurations", flush=True)
    failed = 0
    for rows in run_all(run_trial, jobs, args.workers):
        for row in rows:
            path = results / f"{row['configuration']}.csv"
            fresh = not path.exists()
            with open(path, "a", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS)
                if fresh:
                    writer.writeheader()
                writer.writerow(row)
            failed += row["status"] != "ok"
            print(f"  {row['participant']} {row['task']} {row['configuration']}: "
                  + (f"{row['causal_rmse_mean']} deg" if row["status"] == "ok" else row["status"]), flush=True)
    print(f"done, {failed} failed: {results}")
    if args.compare:
        compare(results, args.compare, configurations)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
