"""The supplementary studies, from their published results, give the paper's numbers."""
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"


def cells(lines):
    return [line.strip("| ").split(" | ") for line in lines if line.startswith("| ") and not line.startswith("|---")]


def test_tensorrt_views_change_the_whole_body_error_by_at_most_a_quarter_of_a_degree():
    from rtcosmik_paper.tables import other_networks
    rows = {r[0]: r[1:4] for r in cells(other_networks(RESULTS / "table1"))[1:]}
    assert rows["TensorRT"] == ["108", "0.049", "4665 RobotPolishing"]
    assert rows["TensorRT, tiled detection"] == ["108", "0.255", "4801 RobotWelding"]


def test_robustness_of_the_fusion_rules_from_the_published_scores_is_the_papers():
    from rtcosmik_paper import robustness as rb
    rows = pd.read_csv(RESULTS / "robustness" / "trials.csv", dtype={"participant": str}).to_dict("records")
    validation = [r for r in rows if r["phase"] == "validation"]
    held_out = [r for r in rows if r["phase"] == "held_out"]
    assert rb.chosen_levels(validation) == ["mask50", "out100"]
    assert len({r["participant"] for r in held_out}) == 12
    table = {r[0]: r[1:] for r in cells(rb.table(held_out, ["clean", "mask50", "out100"], rb.RULES)[:8])[1:]}
    assert table["clean"] == ["8.07 ± 0.71", "8.13 ± 0.82 (+0.06, p = 0.569)", "8.17 ± 0.78 (+0.10, p = 0.012)"]
    assert [c.split(" ± ")[0] for c in table["mask50"]] == ["8.68", "8.75", "8.87"]
    assert [c.split(" ± ")[0] for c in table["out100"]] == ["11.20", "11.19", "8.39"]


def test_calibration_from_a_walking_person_from_the_published_results_is_the_papers():
    from rtcosmik_paper import calibration_study as cs
    folder = RESULTS / "calibration"
    read = lambda path: pd.read_csv(path, dtype={"participant": str})
    hand = pd.concat([read(RESULTS / "applications" / "hand" / "pooled.csv").query("arm == 'nlf_0-2-4-6'")
                      .assign(arm="dataset"), read(folder / "hand" / "pooled.csv")])
    lines = cs.report(read(folder / "geometry.csv"), read(folder / "recordings.csv"),
                      read(RESULTS / "table1" / "nlf_0-2-4-6.csv"),
                      {tag: read(folder / "results" / f"{tag}.csv") for tag in [cs.HUMAN] + list(cs.PERTURBATIONS)},
                      hand).split("\n")
    rows = {tuple(r[:2]): r[2:] for r in cells(lines)}
    assert rows[("CircularWalking", "adjacent")][2:4] == ["0.84 (0.62, 1.27; 1.99)", "40.21 (29.40, 57.63; 112.61)"]
    assert rows[("CircularWalking", "opposite")][2:4] == ["1.58 (0.92, 2.15; 3.62)", "194.74 (127.90, 238.93; 316.92)"]
    assert rows[("dataset", "108")][:3] == ["8.16", "+0.000; 0.00", "50.0"]
    assert rows[("calib_human", "108")][:3] == ["8.16", "-0.004; 0.03", "98.0"]
    sd = {key: r[2] for key, r in rows.items() if key[1] in ("left", "right")}
    assert [sd[("dataset", h)] for h in ("right", "left")] == ["33.4", "37.6"]
    assert [sd[("calib_human", h)] for h in ("right", "left")] == ["47.7", "51.6"]


def test_walking_calibration_on_the_second_dataset_from_the_published_results_is_the_papers():
    from rtcosmik_paper.opencap_calibration import report
    folder = RESULTS / "opencap_calibration"
    text = report(pd.read_csv(folder / "geometry.csv"), pd.read_csv(folder / "recordings.csv"),
                  pd.read_csv(folder / "trials.csv"), pd.read_csv(RESULTS / "opencap" / "trials.csv"))
    rows = {r[0]: r[1:] for r in cells(text.split("\n"))}
    assert rows["nlf_5cam"][:4] == ["9", "54", "7.45", "7.47"]
