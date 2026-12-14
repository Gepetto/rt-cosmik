"""The scoring: pairing frames, the shoulder branch, and a run against itself."""
import csv

import numpy as np


def test_shift_pairs_run_frame_i_plus_lag_with_reference_frame_i():
    from rtcosmik_paper.scoring import shift
    run, reference = np.arange(10), np.arange(10)
    a, b = shift(run, reference, 3)
    np.testing.assert_array_equal(a - b, 3)
    a, b = shift(run, reference, -2)
    np.testing.assert_array_equal(b - a, 2)


def test_nearest_branch_takes_the_other_branch_when_it_is_closer():
    from rtcosmik.ik.shoulder_branch import other_branch
    from rtcosmik_paper.scoring import nearest_branch
    triple = np.array([[0.3], [0.2], [0.1]])
    np.testing.assert_allclose(nearest_branch(triple, triple), triple)
    np.testing.assert_allclose(nearest_branch(other_branch(triple), triple), triple, atol=1e-12)


def write_run(folder, names, q, frames, marker_names, markers):
    folder.mkdir(parents=True)
    with open(folder / "joint_angles.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(names + ["status"])
        writer.writerows([list(row) + ["tracking"] for row in q])
    with open(folder / "markers.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Frame"] + [f"{n}_{a}" for n in marker_names for a in "xyz"])
        writer.writerows([[f + 1] + list(row) for f, row in zip(frames, markers)])


def test_a_run_against_itself_scores_zero(tmp_path, paper_settings, expected):
    from rtcosmik_paper.landmarks import MOCAP_DROPPED, kept
    from rtcosmik_paper.scoring import score_trial
    names = list(expected["joint_names"])
    marker_names = kept(paper_settings.marker_names, MOCAP_DROPPED)
    markers = np.random.default_rng(0).normal(size=(60, 3 * len(marker_names)))
    for folder in ("run", "reference"):
        write_run(tmp_path / folder, names, expected["reference_q"], expected["reference_frames"],
                  marker_names, markers)
    row, dofs = score_trial(tmp_path / "run", tmp_path / "reference", 0, paper_settings, marker_names)
    assert row["scored_dof"] == 29 == len(dofs)
    assert row["causal_rmse_mean"] == 0 and row["aligned_rmse_mean"] == 0
    assert row["lag"] == 0 and row["causal_marker_mm"] == 0 and row["dropped_frames"] == 0
