#!/usr/bin/env python3
"""The fusion rules under lost views and outliers (Section S-II), by replay of COMFI's recorded views.

Needs the reference (``scripts/reference.py``) and the recorded NLF views. The levels of
each perturbation are run on the participants of folds 0 and 1 (validation); the mildest
that costs the equal-weight mean at least 0.5 deg is then run on the twelve others.
Writes ``<out>/robustness/trials.csv`` and ``summary.md``. CPU only: about 45 minutes on 8
cores.

    python3 paper/scripts/robustness.py --dataset /path/to/COMFI --views /path/to/views
    python3 paper/scripts/robustness.py --published        (the summary from the published scores)
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtcosmik_paper import PAPER, REPO  # noqa: E402
from rtcosmik_paper.jobs import run_all, use_settings  # noqa: E402
from rtcosmik_paper.settings import COMFI  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--views", type=Path)
    ap.add_argument("--out", type=Path, default=REPO / "output" / "paper",
                    help="holds reference/; the study goes to <out>/robustness")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--release-thorax", action="store_true")
    ap.add_argument("--published", type=Path, nargs="?", const=PAPER / "results" / "robustness", default=None,
                    help="write the summary from the published scores (default paper/results/robustness)")
    args = ap.parse_args()
    use_settings(COMFI)
    from rtcosmik_paper import comfi
    from rtcosmik_paper import robustness as rb
    from rtcosmik_paper.scoring import ROW_FIELDS

    fields = ["phase", "condition", "rule", "participant", "task"] + ROW_FIELDS
    study = args.out / "robustness"
    study.mkdir(parents=True, exist_ok=True)

    def run(phase, people, conditions):
        jobs = [(str(args.out), str(args.views), str(args.dataset), p, t, c, r, not args.release_thorax)
                for c in conditions for r in rb.RULES for p, t in comfi.trials(args.dataset, people)
                if (args.views / p / f"{t}.npz").exists()]
        print(f"{phase}: {len(jobs)} replays", flush=True)
        for _ in run_all(rb.replay, jobs, args.workers):
            pass
        return [dict(row, phase=phase) for row in run_all(rb.score, jobs, args.workers)]

    def summary(validation, held_out, reported, rules):
        text = [f"Causal error (deg), mean ± SD over participants; in brackets the mean paired difference to "
                f"`{rb.BASELINE}` and its signed-rank p.", "",
                f"## Validation participants ({len(rb.VALIDATION)}): {' '.join(rb.VALIDATION)}"]
        text += rb.table(validation, list(rb.GRID), rules) + rb.effects(validation, list(rb.GRID))
        text += ["", f"Levels kept for the other participants: {', '.join(reported[1:])} "
                 f"(mildest costing `{rb.BASELINE}` at least {rb.MATERIAL_DEG} deg, else the strongest)."]
        if held_out:
            people = sorted({r["participant"] for r in held_out})
            text += ["", f"## Held-out participants ({len(people)}): {' '.join(people)}"]
            text += rb.table(held_out, reported, rules) + rb.effects(held_out, reported)
        return text

    if args.published:
        with open(args.published / "trials.csv") as handle:
            rows = list(csv.DictReader(handle))
        validation = [r for r in rows if r["phase"] == "validation"]
        held_out = [r for r in rows if r["phase"] == "held_out"]
        reported = ["clean"] + rb.chosen_levels(validation)
        text = summary(validation, held_out, reported, tuple(dict.fromkeys(r["rule"] for r in rows)))
    else:
        if args.dataset is None or args.views is None:
            ap.error("--dataset and --views are needed, unless --published")
        validation = run("validation", rb.VALIDATION, list(rb.GRID))
        reported = ["clean"] + rb.chosen_levels(validation)
        held_out = run("held_out", [p for p, _ in comfi.trials(args.dataset) if p not in rb.VALIDATION], reported)
        with open(study / "trials.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(validation + held_out)
        text = summary(validation, held_out, reported, rb.RULES)
    (study / "summary.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))
    return 0


if __name__ == "__main__":
    sys.exit(main())
