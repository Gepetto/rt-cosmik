"""The toolbox, with the published thorax formula, gives the paper's own runs.

On 60 frames of COMFI 1012 Lifting (the fixture): the reference and the 4-camera
NLF-3D, NLF-2D and baseline runs equal the joint angles (and NLF-3D's markers) the
paper's runs wrote, to rounding. The first test builds the solvers, about a minute
each, unless they exist.
"""
import pytest
from pathlib import Path

import numpy as np

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "comfi_1012_lifting"

#: acados gives results that differ by about 1e-12 between a process that compiled
#: the solver and one that loaded it; anything above this is a real difference.
TOLERANCE = 1e-9


def by_frame(run_dir, joint_names):
    from rtcosmik_paper.scoring import by_frame
    return by_frame(run_dir, joint_names)


def test_the_reference_is_the_papers(tmp_path, mocap_settings, expected, published_thorax):
    from rtcosmik_paper.reference import build_reference
    build_reference(FIXTURE, "1012", "Lifting", tmp_path, mocap_settings)
    q, _ = by_frame(tmp_path, list(expected["joint_names"]))
    np.testing.assert_allclose(q[expected["reference_frames"]], expected["reference_q"], rtol=0, atol=TOLERANCE)


def replay_four_cameras(folder, settings, stand_in_scale=1.0):
    from rtcosmik_paper.landmarks import write_trial_landmarks
    from rtcosmik_paper.replay import replay
    write_trial_landmarks(FIXTURE / "views" / "1012" / "Lifting.npz", folder / "landmarks",
                          list(settings.marker_names), stand_in_scale)
    statuses = replay(folder / "landmarks", FIXTURE, "1012", "Lifting", [0, 2, 4, 6], folder / "run", settings)
    return statuses, by_frame(folder / "run", list(settings.joint_angles_names))


def test_the_four_camera_run_is_the_papers(tmp_path, paper_settings, expected, published_thorax):
    statuses, (q, markers) = replay_four_cameras(tmp_path, paper_settings)
    assert statuses == {"CALIBRATING": 1, "TRACKING": 59}
    np.testing.assert_allclose(q[expected["nlf_frames"]], expected["nlf_q"], rtol=0, atol=TOLERANCE)
    columns = list(expected["nlf_marker_columns"])
    for name in {column[:-2] for column in columns}:
        stored = expected["nlf_markers"][:, [columns.index(f"{name}_{a}") for a in "xyz"]]
        np.testing.assert_allclose(markers[name][expected["nlf_frames"]], stored, rtol=0, atol=TOLERANCE)


def test_the_stand_ins_change_nothing(tmp_path, paper_settings, published_thorax):
    _, (q, _) = replay_four_cameras(tmp_path / "a", paper_settings)
    _, (q_other, _) = replay_four_cameras(tmp_path / "b", paper_settings, stand_in_scale=0.6)
    np.testing.assert_array_equal(q_other, q)


def test_the_release_thorax_gives_other_angles(tmp_path, paper_settings, expected):
    from rtcosmik_paper import thorax
    thorax.select(False)
    _, (q, _) = replay_four_cameras(tmp_path, paper_settings)
    difference = np.nanmax(np.abs(q[expected["nlf_frames"]] - expected["nlf_q"]))
    assert 1e-4 < difference < 0.05, difference


def test_the_four_camera_nlf2d_run_is_the_papers(tmp_path, paper_settings, expected, published_thorax):
    from rtcosmik.calibration import Calibration
    from rtcosmik_paper.landmarks import triangulated_view
    from rtcosmik_paper.replay import replay
    calibration = Calibration.load(FIXTURE / "cam_params" / "1012", [0, 2, 4, 6])
    view = triangulated_view(FIXTURE / "views" / "1012" / "Lifting.npz", calibration,
                             list(paper_settings.marker_names))
    replay(view, FIXTURE, "1012", "Lifting", [0], tmp_path, paper_settings)
    q, _ = by_frame(tmp_path, list(paper_settings.joint_angles_names))
    np.testing.assert_allclose(q[expected["nlf2d_frames"]], expected["nlf2d_q"], rtol=0, atol=TOLERANCE)


def test_the_baseline_run_is_the_papers(tmp_path, paper_settings, expected, published_thorax):
    from rtcosmik_paper.augmenter import MODELS, Augmenter
    from rtcosmik_paper.baseline import run_baseline
    if not (MODELS / "v0.3_lower" / "model.onnx").exists():
        pytest.skip(f"OpenCap's LSTM models are not in {MODELS}")
    run_baseline(FIXTURE, "1012", "Lifting", [0, 2, 4, 6], tmp_path, paper_settings, Augmenter())
    q, _ = by_frame(tmp_path, list(paper_settings.joint_angles_names))
    np.testing.assert_allclose(q[expected["mmpose_frames"]], expected["mmpose_q"], rtol=0, atol=TOLERANCE)
