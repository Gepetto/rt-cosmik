#!/usr/bin/env python3
"""The paper's tables and statistics, from the scores of its runs.

    python3 paper/scripts/tables.py [--results output/paper/results]
    python3 paper/scripts/tables.py --results paper/results/table1      (the published scores)

Writes ``tables.md`` (Table I, per degree of freedom, per task) and ``statistics.json``
and ``statistics.md`` (the comparisons of the main text, Holm-corrected over their
declared family) to ``--out`` (default output/paper). The Fast SAM 3D Body runs, which the
statistics compare with NLF-3D, are read from ``--published`` (default
``paper/results/table1``) when the results folder does not hold them.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtcosmik_paper import PAPER, REPO  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=REPO / "output" / "paper" / "results")
    ap.add_argument("--published", type=Path, default=PAPER / "results" / "table1")
    ap.add_argument("--out", type=Path, default=REPO / "output" / "paper")
    args = ap.parse_args()
    from rtcosmik_paper import statistics, tables

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "tables.md").write_text(tables.document(args.results))

    result = statistics.run_family("arms", statistics.scores(args.results, "arms", args.published),
                                   statistics.EQUIVALENCE_MARGIN_DEG)
    (out / "statistics.json").write_text(json.dumps({"arms": result}, indent=1, default=str) + "\n")
    lines = [f"# {result['title']}", "",
             f"Whole-body joint-angle RMSE (deg), a - b; {result['tested']} of {result['declared']} comparisons "
             f"tested, Holm-corrected.", "",
             "| a | b | Participants | Mean difference | 95 % CI | p (Holm) |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['a']} | {r['b']} | {r['n']} | {r['mean_diff']:+.2f} | {r['ci95'][0]:+.2f} to "
              f"{r['ci95'][1]:+.2f} | {r['p_holm']:.4f} |" for r in result["comparisons"]]
    if result["missing"]:
        lines += ["", "Not tested (scores missing): " + ", ".join(f"{a} - {b}" for a, b in result["missing"])]
    (out / "statistics.md").write_text("\n".join(lines) + "\n")
    print((out / "tables.md").read_text())
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
