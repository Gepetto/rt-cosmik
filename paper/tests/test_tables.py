"""The tables and statistics, from the published scores, give the paper's numbers."""
from pathlib import Path

PUBLISHED = Path(__file__).resolve().parents[1] / "results" / "table1"
PUBLISHED_S1 = PUBLISHED.parent / "tableS1"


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
    result = statistics.run_family("arms", statistics.scores(PUBLISHED, "arms")[0], statistics.EQUIVALENCE_MARGIN_DEG)
    first = result["comparisons"][0]
    assert (first["a"], first["b"]) == ("nlf_0-2-4-6", "mmpose_0-2-4-6")
    assert round(first["mean_diff"], 2) == -4.18 and [round(v, 2) for v in first["ci95"]] == [-4.74, -3.63]
    p = {(r["a"], r["b"]): r["p_holm"] for r in result["comparisons"]}
    assert round(p[("nlf_0-2-4-6", "nlf2d_0-2-4-6")], 4) == 0.0011
    assert round(p[("nlf_0-2", "nlf_0-4")], 4) == 0.0034
    assert min(p[(a, b)] for a, b in p if a.startswith("fastsam")) > 0.35


def rows_of(lines):
    return [line.strip("| ").split(" | ") for line in lines[2:-1]]


def test_table_s1_from_the_published_scores_is_the_papers():
    from rtcosmik_paper.tables import table_s1
    rows = {r[0]: r[1:3] for r in rows_of(table_s1(PUBLISHED, [PUBLISHED_S1]))}
    assert rows["Proposed (N = 7, 1-euro filter)"] == ["8.16 (0.82)", "0.153"]
    assert rows["Per-frame inverse kinematics"] == ["8.24 (0.83)", "0.144"]
    assert rows["N = 1 to 20"] == ["8.16-8.17", "0.144-0.164"]
    assert rows["No filter"][1] == "0.279" and rows["5 Hz Butterworth filter"] == ["8.40 (0.81)", "0.156"]
    assert rows["w_x = 1e-4"][1] == "0.161" and rows["w_x = 1e-2"][0].startswith("8.18")
    assert rows["Inverse-variance weights"][0].startswith("8.27")


def test_every_fold_chooses_2_hz_and_beta_15():
    from rtcosmik_paper.tables import one_euro_choice
    assert {r[2] for r in rows_of(one_euro_choice(PUBLISHED, [PUBLISHED_S1]))} == {"2 Hz, beta 15"}


def test_table_s8_from_the_published_scores_is_the_papers():
    from rtcosmik_paper.tables import table_s8
    rows = rows_of(table_s8(PUBLISHED))
    assert rows[0][2:] == ["7.93 (1.04)", "6.0 (1.0)", "6.8 (1.5)", "10.4 (2.1)", "22.4", "46"]
    assert rows[5][2:] == ["9.03 (0.94)", "6.6 (0.8)", "7.0 (1.4)", "12.3 (1.8)", "26.5", "115"]


def test_the_statistics_of_table_s1_are_the_papers():
    from rtcosmik_paper import statistics
    published = [PUBLISHED, PUBLISHED_S1]
    run = lambda family: {(r["a"], r["b"]): r for r in statistics.run_family(
        family, statistics.scores(PUBLISHED, family, published)[0], statistics.EQUIVALENCE_MARGIN_DEG)["comparisons"]}
    butterworth = run("ik_filter")[("mhe_N7_o4c5", "mhe_N7_1e_c2_b15")]
    assert round(butterworth["mean_diff"], 2) == 0.24 and round(butterworth["p_holm"], 3) == 0.002
    invvar = run("fusion")[("fusion_invvar", "fusion_mean")]
    assert round(invvar["mean_diff"], 2) == 0.11 and invvar["equivalent"]


APPLICATIONS = PUBLISHED.parent / "applications"


def test_table_s5_to_s7_from_the_published_analyses_are_the_papers():
    from rtcosmik_paper.tables import confusion, hand, reba
    _, agreement, peaks = reba(APPLICATIONS / "reba")
    own = {(r[0], r[1]): r[3:6] for r in rows_of(agreement) if r[2] == "neutral_own"}
    assert own[("NLF-3D", "4")] == ["0.71 (0.14)", "75.1 (6.2)", "0.70 (0.07)"]
    assert own[("RTMPose+LSTM", "4")][0] == "1.00 (0.17)"
    distance = {(r[0], r[1], r[2]): (r[5], r[6]) for r in rows_of(hand(APPLICATIONS / "hand"))}
    assert distance[("NLF-3D", "4", "right")] == ("+7.2", "33.4")
    assert distance[("NLF-3D", "4", "left")] == ("-11.3", "37.6")
    assert rows_of(confusion(APPLICATIONS / "reba"))[0][1:3] == ["94.7", "5.2"]
    every_task = {(r[0], r[1]): r for r in rows_of(peaks) if r[2] == "All tasks"}
    assert every_task[("NLF-3D", "4")][6].startswith("0.77") and every_task[("NLF-3D", "4")][7] == "73.1"
    assert every_task[("RTMPose+LSTM", "4")][6].startswith("1.19") and every_task[("RTMPose+LSTM", "4")][7] == "63.9"


def test_table_s2_and_the_error_without_pronation_from_the_published_scores_are_the_papers():
    import pandas as pd
    from rtcosmik_paper.opencap_report import table_s2, without_pronation
    folder = PUBLISHED.parent / "opencap"
    s2 = rows_of(table_s2(pd.read_csv(folder / "trials.csv")).split("\n") + [""])
    assert s2[0][2:] == ["8.8 (1.0)", "8.4 (1.2)", "8.6 (1.0)", "10.4 (1.2)", "7.4 (1.2)"]
    assert s2[1][2] == "58 (16)" and s2[4][2] == "9.2 (1.0)"
    pronation = rows_of(without_pronation(pd.read_csv(folder / "per_dof.csv")).split("\n") + [""])
    assert [r[1] for r in pronation] == ["7.05 (0.80)", "7.54 (0.90)", "7.41 (0.87)"]
