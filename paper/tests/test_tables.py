"""The tables and statistics, from the published scores, give the paper's numbers."""
from pathlib import Path

PUBLISHED = Path(__file__).resolve().parents[1] / "results" / "table1"


def test_table1_from_the_published_scores_is_the_papers():
    from rtcosmik_paper.tables import accuracy
    rows = {tuple(line.split(" | ")[:2]): line.split(" | ")[2:] for line in accuracy(PUBLISHED)[2:-1]}
    assert rows[("| RTMPose+LSTM", "4")][:2] == ["12.34 (1.05)", "10.86 (1.12)"]
    assert rows[("| NLF-2D", "2F")][0] == "22.11 (8.35)"
    four = rows[("| NLF-3D", "4")]
    assert four[:7] == ["8.16 (0.82)", "6.69 (0.70)", "5.68 (0.75)", "6.30 (1.45)", "11.42 (1.50)",
                        "5.80 (0.79)", "4.87 (0.41)"]
    assert four[7] == "50.0 (4.8)"
    assert [rows[("| NLF-3D", c)][0] for c in ("2S", "2F", "1")] == ["8.69 (0.88)", "8.38 (0.86)", "9.03 (0.94)"]


def test_statistics_from_the_published_scores_are_the_papers():
    from rtcosmik_paper import statistics
    result = statistics.run_family("arms", statistics.scores(PUBLISHED, "arms"), statistics.EQUIVALENCE_MARGIN_DEG)
    first = result["comparisons"][0]
    assert (first["a"], first["b"]) == ("nlf_0-2-4-6", "mmpose_0-2-4-6")
    assert round(first["mean_diff"], 2) == -4.18 and [round(v, 2) for v in first["ci95"]] == [-4.74, -3.63]
    p = {(r["a"], r["b"]): r["p_holm"] for r in result["comparisons"]}
    assert round(p[("nlf_0-2-4-6", "nlf2d_0-2-4-6")], 4) == 0.0011
    assert round(p[("nlf_0-2", "nlf_0-4")], 4) == 0.0034
    assert min(p[(a, b)] for a, b in p if a.startswith("fastsam")) > 0.35
