#!/usr/bin/env python3
"""The paper's tables and statistics, from the scores of its runs.

    python3 paper/scripts/tables.py [--results output/paper/results]
    python3 paper/scripts/tables.py --results paper/results/table1      (the published scores)

Writes to ``--out`` (default output/paper): ``tables.md`` (Table I, per degree of
freedom, per task, Table S1, the One-Euro choice, Table S8, and the REBA and distance
tables S5 to S7 from ``scripts/reba.py`` and ``scripts/hand_distance.py``), and
``statistics.json`` and ``statistics.md`` (each declared family of comparisons,
Holm-corrected over the family). A run the results
folder does not hold is read from the published scores (``--published``, default
``paper/results/table1`` and ``paper/results/tableS1``), and the output says which:
Fast SAM 3D Body's runs, and the fusion rules the toolbox no longer has, are only
there.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtcosmik_paper import PAPER, REPO  # noqa: E402


def family_markdown(result, from_published):
    lines = [f"## {result['family']}: {result['title']}", "",
             f"Whole-body joint-angle RMSE (deg), a - b; {result['tested']} of {result['declared']} comparisons "
             f"tested, Holm-corrected.", "",
             "| a | b | Participants | Mean difference | 95 % CI | p (Holm) |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['a']} | {r['b']} | {r['n']} | {r['mean_diff']:+.2f} | {r['ci95'][0]:+.2f} to "
              f"{r['ci95'][1]:+.2f} | {r['p_holm']:.4f} |" for r in result["comparisons"]]
    if result["missing"]:
        lines += ["", "Not tested (scores missing): " + ", ".join(f"{a} - {b}" for a, b in result["missing"])]
    if from_published:
        lines += ["", "From the published scores: " + ", ".join(from_published)]
    return lines + [""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=REPO / "output" / "paper" / "results")
    ap.add_argument("--published", type=Path, nargs="*",
                    default=[PAPER / "results" / "table1", PAPER / "results" / "tableS1"])
    ap.add_argument("--out", type=Path, default=REPO / "output" / "paper")
    ap.add_argument("--reba", type=Path, default=None,
                    help="the REBA analyses (scripts/reba.py); default <out>/reba, else the published ones")
    ap.add_argument("--hand", type=Path, default=None,
                    help="the distance analysis (scripts/hand_distance.py); default <out>/hand, else the published one")
    args = ap.parse_args()
    published_applications = PAPER / "results" / "applications"
    reba_root = args.reba or next((p for p in (args.out / "reba", published_applications / "reba") if p.is_dir()), None)
    hand_root = args.hand or next((p for p in (args.out / "hand", published_applications / "hand") if p.is_dir()), None)
    from rtcosmik_paper import statistics, tables

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tables.md").write_text(tables.document(args.results, args.published, reba_root, hand_root))
    print(f"REBA from {reba_root}; distances from {hand_root}", file=sys.stderr)
    results, lines = {}, ["# Statistics of the paper", ""]
    for family in statistics.FAMILIES:
        found, from_published = statistics.scores(args.results, family, args.published)
        results[family] = statistics.run_family(family, found, statistics.EQUIVALENCE_MARGIN_DEG)
        lines += family_markdown(results[family], from_published)
    (args.out / "statistics.json").write_text(json.dumps(results, indent=1, default=str) + "\n")
    (args.out / "statistics.md").write_text("\n".join(lines))
    print((args.out / "tables.md").read_text())
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
