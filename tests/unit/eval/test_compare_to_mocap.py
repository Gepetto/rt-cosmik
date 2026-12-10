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
                               record_hotkeys=False, record_on_start=True,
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
