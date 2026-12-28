"""compare_to_mocap scores a run the same whatever the columns around its values.

Runs carry a frame counter and end with each frame's status (docs/outputs.md),
and every processed frame has a row, a LOST frame's being NaN.
"""
import csv
import importlib.util
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from rtcosmik.config_loader import DefaultSettings
from rtcosmik.pipeline.frame_pipeline import FrameResult, FrameStatus
from rtcosmik.saver.csv_saver import CSVSaver, frame_rows, status_header
from rtcosmik.saver.recorder import Recorder

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts/python/eval/compare_to_mocap.py"
_SPEC = importlib.util.spec_from_file_location("compare_to_mocap", _SCRIPT)
compare_to_mocap = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(compare_to_mocap)

JOINTS = ["Freeflyer_X[m]", "Freeflyer_Y[m]", "Freeflyer_Z[m]",
          "Freeflyer_quaternion_X", "Freeflyer_quaternion_Y", "Freeflyer_quaternion_Z",
          "Freeflyer_quaternion_W",
          "Left_Knee_Flexion_Extension[rad]", "Right_Knee_Flexion_Extension[rad]"]
MARKERS = ["RASI", "LASI"]
FRAMES, LOST = 20, 7


def _write(path, header, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _motion(seed):
    """(q, markers) over the trial: a walking knee, an upright pelvis."""
    rng = np.random.default_rng(seed)
    t = np.arange(FRAMES) / 40.0
    q = np.zeros((FRAMES, len(JOINTS)))
    q[:, :3] = [0.1, 0.2, 0.9] + 0.01 * rng.normal(size=(FRAMES, 3))
    q[:, 6] = 1.0
    q[:, 7] = 0.6 * np.sin(2 * np.pi * t) + 0.02 * rng.normal(size=FRAMES)
    q[:, 8] = 0.6 * np.cos(2 * np.pi * t) + 0.02 * rng.normal(size=FRAMES)
    markers = 0.9 + 0.01 * rng.normal(size=(FRAMES, len(MARKERS), 3))
    return q, markers


def _result(frame, q, markers):
    if frame == LOST:
        return FrameResult(FrameStatus.LOST, consecutive_lost=1, held_views=(1,))
    return FrameResult(FrameStatus.TRACKING, markers=markers[frame], q=q[frame],
                       valid_views=2, fused_views=(0, 1),
                       missing=np.zeros(len(MARKERS), bool), timings_ms={"pose": 20.0})


@pytest.fixture
def trial(tmp_path):
    """A reference, and one estimate written in each layout."""
    reference = tmp_path / "reference"
    reference.mkdir()
    q, markers = _motion(0)
    _write(reference / "joint_angles.csv", JOINTS, q)
    _write(reference / "markers_trajectories.csv",
           [f"{name}_{axis}[mm]" for name in MARKERS for axis in "XYZ"],
           1000 * markers.reshape(FRAMES, -1))

    q, markers = _motion(1)
    q[LOST], markers[LOST] = np.nan, np.nan
    runs = {}

    # Without status columns: a Frame counter, then the values.
    runs["plain"] = tmp_path / "plain"
    runs["plain"].mkdir()
    _write(runs["plain"] / "joint_angles.csv", JOINTS, q)
    _write(runs["plain"] / "markers.csv",
           ["Frame"] + [f"{name}_{axis}" for name in MARKERS for axis in "xyz"],
           [[frame + 1, *markers[frame].ravel()] for frame in range(FRAMES)])

    # Offline, as run_pipeline.py writes it.
    runs["offline"] = tmp_path / "offline"
    with CSVSaver(str(runs["offline"]), ["Frame"] + MARKERS, JOINTS,
                  status_header=status_header(2)) as saver:
        for frame in range(FRAMES):
            marker_row, angle_row, status_row = frame_rows(
                _result(frame, q, markers), MARKERS, JOINTS, 2)
            saver.save_markers(OrderedDict(
                [("Frame", frame + 1), *marker_row.items(), *status_row.items()]))
            saver.save_joint_angles(OrderedDict([*angle_row.items(), *status_row.items()]))

    # Live, as the Recorder writes it: per-camera counters and capture times.
    runs["live"] = tmp_path / "live"
    settings = SimpleNamespace(SAVE_CSV=True, SAVE_VID=False, SAVE_DIR=str(runs["live"]),
                               record_on_start=True,
                               marker_names=MARKERS, joint_angles_names=JOINTS)
    with Recorder(settings, num_cameras=2) as recorder:
        for frame in range(FRAMES):
            recorder.record([frame, frame], [frame / 40.0] * 2, _result(frame, q, markers))
    return reference, runs


def _score(run_dir, reference):
    run = compare_to_mocap.load_run(run_dir, joints=reference["joint_header"])
    joints, freeflyer = compare_to_mocap.compare_joint_angles(run, reference)
    return joints, freeflyer, compare_to_mocap.compare_markers(run, reference)


def test_every_layout_scores_the_same(trial):
    reference_dir, runs = trial
    reference = compare_to_mocap.load_run(reference_dir)

    plain = _score(runs["plain"], reference)
    joints, _, markers = plain
    assert [row["name"] for row in joints] == [
        name for name in JOINTS if "quaternion" not in name]
    assert [row["name"] for row in markers] == sorted(MARKERS)
    assert all(np.isfinite(row["rmse"]) for row in joints)   # the LOST row is left out
    for layout in ("offline", "live"):
        assert _score(runs[layout], reference) == plain, layout


def test_a_run_without_a_reference_joint_is_refused(trial):
    reference_dir, runs = trial
    reference = compare_to_mocap.load_run(reference_dir)
    with pytest.raises(ValueError, match="Head_Nod"):
        compare_to_mocap.load_run(runs["live"], joints=reference["joint_header"] + ["Head_Nod"])


# ---- Posture REBA ----

from rtcosmik.ergonomics.reba import ANGLES  # noqa: E402

STANDING = {"RASI": (0.05, -0.12, 1.0), "LASI": (0.05, 0.12, 1.0), "RPSI": (-0.08, -0.05, 1.02),
            "LPSI": (-0.08, 0.05, 1.02), "C7": (-0.05, 0.0, 1.5), "RSHO": (0.0, -0.18, 1.45),
            "LSHO": (0.0, 0.18, 1.45)}


def _posture_trial(still, moving, seed=0):
    """A trial as load_run gives it: ``still`` frames standing, then ``moving``
    frames of random joint angles."""
    angles = np.random.default_rng(seed).uniform(-1.5, 2.0, (moving, len(ANGLES)))
    values = np.vstack([np.zeros((still, len(ANGLES))), angles])
    markers = {name: np.tile(point, (still + moving, 1)) for name, point in STANDING.items()}
    return {"joint_header": list(ANGLES.values()), "joint_values": values,
            "markers": markers, "info": {}}


def test_a_run_and_its_reference_are_scored_each_from_its_own_neutral_posture():
    """The run started 3 frames after the reference: once aligned, it agrees
    with it frame for frame."""
    reference, run = _posture_trial(25, 200), _posture_trial(28, 200)
    for entry in (reference, run):
        entry["reba"] = compare_to_mocap.posture_reba(entry, 40)
    lag, _ = compare_to_mocap.estimate_lag(run, reference)
    assert lag == 3

    agreement = compare_to_mocap.compare_reba(*compare_to_mocap.apply_lag(run, reference, lag))

    assert agreement["frames"] == 25 + 200 - 20 and agreement["mae"] == 0.0   # 20 neutral frames
    assert agreement["same_risk_pct"] == 100.0 and agreement["kappa"] == pytest.approx(1.0)


def test_the_time_shift_comes_from_all_the_joints_not_from_still_knees():
    """Standing at a table, the knees barely move: on the sample, their small
    drifts alone put InstantHMR 83 frames early, and its markers 115 mm off
    instead of 47."""
    names = DefaultSettings().joint_angles_names[7:]
    t = np.arange(400) / 40
    arms = np.sin(np.outer(t, np.linspace(0.5, 2.5, len(names))) + np.arange(len(names)))
    knees = [i for i, name in enumerate(names) if "Knee_Flexion" in name]

    def trial(late, knees_late):
        values = np.roll(arms, late, axis=0)
        values[:, knees] = 0.03 * np.roll(np.sin(t) ** 3, knees_late)[:, None]
        values[50] = np.nan                                     # a LOST frame
        return {"joint_header": names, "joint_values": values, "markers": {}, "info": {}}

    lag, correlation = compare_to_mocap.estimate_lag(trial(4, -40), trial(0, 0))
    assert lag == 4 and correlation > 0.9


def test_a_runs_finger_angles_are_kept_apart_and_aligned_with_its_joints(trial, tmp_path):
    from rtcosmik.hands.stream import HAND_MARKERS
    from rtcosmik.human_model.hand_chain import FINGER_ANGLES
    reference_dir, runs = trial
    q, markers = _motion(1)
    fingers = np.random.default_rng(3).uniform(-0.5, 0.5, (FRAMES, len(FINGER_ANGLES)))
    fingers[4, 20:] = np.nan                    # the left hand, not seen
    path = tmp_path / "hands"
    # Offline with hands, as run_pipeline.py writes it.
    with CSVSaver(str(path), ["Frame"] + MARKERS + list(HAND_MARKERS), JOINTS + list(FINGER_ANGLES),
                  status_header=status_header(2, hands=True)) as saver:
        for frame in range(FRAMES):
            result = _result(frame, q, markers)
            result.fingers = None if frame == LOST else fingers[frame]
            marker_row, angle_row, status_row = frame_rows(result, MARKERS, JOINTS, 2, hands=True)
            saver.save_markers(OrderedDict([("Frame", frame + 1), *marker_row.items(),
                                            *status_row.items()]))
            saver.save_joint_angles(OrderedDict([*angle_row.items(), *status_row.items()]))
    reference = compare_to_mocap.load_run(reference_dir)

    run = compare_to_mocap.load_run(path, joints=reference["joint_header"])
    assert run["joint_header"] == JOINTS
    fingers[LOST] = np.nan
    np.testing.assert_array_equal(run["fingers"], fingers)
    run, _ = compare_to_mocap.apply_lag(run, reference, 3)
    np.testing.assert_array_equal(run["fingers"], fingers[3:])
    assert len(run["fingers"]) == len(run["joint_values"])
    assert compare_to_mocap.load_run(runs["offline"], joints=JOINTS)["fingers"] is None


def test_disagreement_is_measured():
    reference, run = _posture_trial(25, 200, seed=0), _posture_trial(25, 200, seed=1)
    for entry in (reference, run):
        entry["reba"] = compare_to_mocap.posture_reba(entry, 40)
    agreement = compare_to_mocap.compare_reba(run, reference)
    assert agreement["mae"] > 1 and agreement["same_risk_pct"] < 100 and agreement["kappa"] < 0.5


def test_no_reba_without_the_angles_it_reads(trial):
    reference_dir, _ = trial
    reference = compare_to_mocap.load_run(reference_dir)
    assert compare_to_mocap.posture_reba(reference, 40) is None
    assert compare_to_mocap.compare_reba({"reba": None}, reference) is None


def test_weighted_kappa():
    assert compare_to_mocap.weighted_kappa(np.diag([5, 3, 2])) == pytest.approx(1.0)
    assert np.isnan(compare_to_mocap.weighted_kappa(np.zeros((3, 3))))
    # Independent ratings agree only by chance.
    assert compare_to_mocap.weighted_kappa(np.outer([1, 2, 3], [3, 2, 1])) == pytest.approx(0.0)


# ---- The replay in the viewer ----

def test_the_replay_draws_every_source_in_its_colour_on_a_timeline():
    """Each source a body and markers in its colour, the reference near-black on
    the first run's body, one step of the timeline per frame, and REBA plotted."""
    import example_robot_data as robex
    from rtcosmik.config_loader import settings
    from rtcosmik.viewer.page import Page

    human = robex.human.HumanLoader(height=1.80, weight=75.0, gender="m").robot
    frames, names = 6, ["RASI", "LASI", "C7"]

    def source(knee):
        q = np.tile(np.array(human.q0, dtype=float), (frames, 1))
        q[:, 7 + 3] = knee                              # a knee, bent
        markers = {name: np.full((frames, 3), 0.1 * i) for i, name in enumerate(names)}
        reba = np.column_stack([np.arange(frames, dtype=float), np.zeros(frames)])
        reba[0] = np.nan                                # not scored: the neutral posture
        return {"joint_values": q, "markers": markers, "reba": reba, "info": {}, "lag": 0}

    reference = source(0.0)
    results = [("1cam", source(0.3)), ("4cam", source(0.5))]
    colours = [compare_to_mocap.modality_colour(i) for i in range(len(results))]
    page = Page()
    try:
        timeline = compare_to_mocap.replay(page, results, reference, colours)
        assert timeline.slider.max == frames - 1 and timeline.slider.value == 0

        for label, colour in (("mocap", compare_to_mocap.REFERENCE_COLOUR),
                              ("1cam", colours[0]), ("4cam", colours[1])):
            expected = [round(255 * c) for c in colour]
            meshes = [handle for name, handle in page.server.scene._handle_from_node_name.items()
                      if name.startswith(f"/bodies/{label}/")]
            assert len(meshes) == len(human.visual_model.geometryObjects)
            assert np.allclose(meshes[0].color, expected, atol=1)
            assert meshes[0].opacity == compare_to_mocap.MODEL_OPACITY
            points, shown = page._points[label]
            assert len(points.points) == len(names) and np.allclose(shown[0], expected, atol=1)
        (chart,) = [handle for handle in page.server.gui._container_handle_from_uuid["root"]
                    ._children.values() if hasattr(handle, "series")]
        assert [line["label"] for line in chart.series[1:]] == ["mocap", "1cam", "4cam"]
        for line in chart.data[1:]:
            np.testing.assert_array_equal(line, reference["reba"][:, 0])
    finally:
        page.close()
    assert len(settings.joint_angles_names) == human.model.nq


def test_a_run_with_hands_is_replayed_with_the_fingers_it_had_then():
    """On the model its IK ran on, a hand not seen keeping its fingers, whatever
    frame the slider jumps to; FAH's joints drawn as the run viewer draws them."""
    import example_robot_data as robex
    import pinocchio as pin
    from rtcosmik.hands.stream import HAND_MARKERS
    from rtcosmik.human_model.hand_chain import HAND_JOINTS, joint_indices, with_hands
    from rtcosmik.viewer.live_view import HANDS_SIZE
    from rtcosmik.viewer.page import Page

    human = robex.human.HumanLoader(height=1.80, weight=75.0, gender="m").robot
    # build_human_model's subject without run_info
    model, visual_model = with_hands(human.model, 1.80, 75.0, "m")
    frames = 6
    q = np.tile(np.array(human.q0, dtype=float), (frames, 1))
    iq = joint_indices(model, HAND_JOINTS)[0]
    rng = np.random.default_rng(4)
    first, second = rng.uniform(model.lowerPositionLimit[iq], model.upperPositionLimit[iq], (2, len(iq)))
    fingers = np.full((frames, len(iq)), np.nan)
    fingers[:3] = first
    fingers[3, :20] = second[:20]                   # then the left hand not seen any more
    markers = {name: np.full((frames, 3), 0.01 * i) for i, name in enumerate(["C7", *HAND_MARKERS])}
    run = {"joint_values": q, "markers": markers, "fingers": fingers, "info": {}, "lag": 0}
    reference = {"joint_values": q, "markers": {"C7": markers["C7"]}, "info": {}, "lag": 0}
    page = Page()
    try:
        timeline = compare_to_mocap.replay(page, [("hands", run)], reference,
                                           [compare_to_mocap.modality_colour(0)])
        timeline.go(5)
        data, placements = model.createData(), pin.GeometryData(visual_model)
        full = pin.neutral(model)
        full[joint_indices(model, list(human.model.names)[1:])[0]] = q[5]
        full[iq] = np.concatenate([second[:20], first[20:]])
        pin.forwardKinematics(model, data, full)
        pin.updateGeometryPlacements(model, data, visual_model, placements)
        meshes = page.server.scene._handle_from_node_name
        for index, geometry in enumerate(visual_model.geometryObjects):
            handle = meshes[f"/bodies/hands/{geometry.name}"]
            np.testing.assert_allclose(handle.position, placements.oMg[index].translation, atol=1e-6)
        assert len(page._points["hands"][0].points) == 1
        hands = page._points["hands_hands"][0]
        assert len(hands.points) == len(HAND_MARKERS) and hands.point_size == HANDS_SIZE
    finally:
        page.close()


def test_the_script_finds_the_package_by_itself(tmp_path):
    # As the other scripts do: from a checkout, without PYTHONPATH.
    import os
    import subprocess
    import sys
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    run = subprocess.run([sys.executable, str(_SCRIPT), "--help"], cwd=tmp_path, env=env,
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr[-2000:]


def test_errors_csv_names_what_each_number_is(trial, tmp_path, monkeypatch):
    """Joint rows give RMSE and MAE, marker rows their mean and median error."""
    import sys
    reference, runs = trial
    plots = tmp_path / "plots"
    monkeypatch.setattr(sys, "argv", ["compare_to_mocap.py", "--reference", str(reference),
                                      f"offline={runs['offline']}", "--plots", str(plots)])
    assert compare_to_mocap.main() == 0
    with open(plots / "errors.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert list(rows[0]) == ["run", "name", "unit", "rmse", "mae", "mean", "median"]
    knee = next(row for row in rows if row["name"].startswith("Left_Knee"))
    assert knee["rmse"] and knee["mae"] and not knee["mean"] and not knee["median"]
    marker = next(row for row in rows if row["name"] == "RASI")
    assert marker["mean"] and marker["median"] and not marker["rmse"] and not marker["mae"]
