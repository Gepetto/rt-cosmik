"""Landmarks an offline estimator computed beforehand, replayed as a front end.

What a replay gives, frame by frame, is what the files hold; files that do not
fit the run (other landmarks, a camera missing, lengths that differ, a run
longer than the files) are refused rather than replayed wrongly.
"""
import json
import logging
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))
sys.path.insert(0, SRC)

from rtcosmik.front_end import Views, check_views  # noqa: E402
from rtcosmik.front_end.precomputed import (  # noqa: E402
    FILE, PrecomputedFrontEnd, read_landmarks, write_landmarks)

NAMES = ["RASI", "LASI", "C7", "RKNE"]
SETTINGS = SimpleNamespace(marker_names=NAMES, fusion="invvar")
FRAMES = 4
K = np.array([[700.0, 0.0, 640.0], [0.0, 700.0, 360.0], [0.0, 0.0, 1.0]])


def _landmarks(offset):
    """(FRAMES, 4, 3) points about 3 m in front of a camera, moving a little."""
    base = np.array([[0.1, 0.0, 3.0], [-0.1, 0.0, 3.0], [0.0, -0.5, 3.1], [0.1, 0.5, 3.0]])
    return np.stack([base + offset + 0.01 * f for f in range(FRAMES)])


def _write_rig(directory, pixels=True, uncertainties=True, names=NAMES):
    """Cameras 0 and 2; camera 2 misses the person in frame 1; only camera 0 has pixels."""
    valid = {0: np.ones(FRAMES, bool), 2: np.array([True, False, True, True])}
    for camera, offset in ((0, 0.0), (2, 0.2)):
        write_landmarks(
            directory, camera, _landmarks(offset), valid[camera], names, "test estimator v1",
            pixels=np.full((FRAMES, len(names), 2), 7.0) if pixels and camera == 0 else None,
            uncertainties=(np.full((FRAMES, len(names)), 0.01 * (camera + 1))
                           if uncertainties else None))


def _front_end(directory, intrinsics=(K, K)):
    return PrecomputedFrontEnd(SETTINGS, SimpleNamespace(intrinsics=intrinsics), directory, [0, 2])


def test_the_views_are_what_the_files_hold(tmp_path):
    _write_rig(tmp_path)
    front_end = _front_end(tmp_path)
    assert (front_end.frames, front_end.estimator) == (FRAMES, "test estimator v1")
    for f in range(FRAMES):
        views, timings = front_end(frames=None)
        check_views(views, cameras=2, landmarks=len(NAMES))
        assert timings == {}
        np.testing.assert_array_equal(views.poses3d[0], _landmarks(0.0)[f].astype(np.float32))
        np.testing.assert_array_equal(views.keypoints[0], np.full((len(NAMES), 2), 7.0))
        if f == 1:      # camera 2 saw nobody
            assert views.valid_cam_ids == [0] and views.poses3d[1] is None
            assert views.keypoints[1] is None
            assert np.isnan(views.uncertainties[1]).all()
        else:           # camera 2 has no pixels: projected with its intrinsics
            assert views.valid_cam_ids == [0, 1]
            points = _landmarks(0.2)[f]
            np.testing.assert_allclose(views.keypoints[1],
                                       (points @ K.T)[:, :2] / (points @ K.T)[:, 2:], rtol=1e-5)
            np.testing.assert_array_equal(views.uncertainties[1], np.full(len(NAMES), 0.03))
        np.testing.assert_array_equal(views.uncertainties[0], np.full(len(NAMES), 0.01))


def test_without_pixels_or_intrinsics_the_keypoints_are_unknown(tmp_path):
    _write_rig(tmp_path, pixels=False)
    views, _ = _front_end(tmp_path, intrinsics=None)(frames=None)
    assert views.keypoints == [None, None]
    check_views(views, cameras=2, landmarks=len(NAMES))


def test_without_uncertainties_invvar_says_it_weights_the_views_equally(tmp_path, caplog):
    _write_rig(tmp_path, uncertainties=False)
    with caplog.at_level(logging.INFO, logger="rtcosmik.front_end.precomputed"):
        front_end = _front_end(tmp_path)
    assert "weighted equally" in caplog.text
    assert front_end(frames=None)[0].uncertainties is None


def test_other_landmarks_are_refused(tmp_path):
    _write_rig(tmp_path, names=list(reversed(NAMES)))
    with pytest.raises(ValueError, match="other landmarks than settings.marker_names"):
        _front_end(tmp_path)


def test_a_camera_without_a_file_is_refused(tmp_path):
    _write_rig(tmp_path)
    with pytest.raises(FileNotFoundError, match="camera 4"):
        PrecomputedFrontEnd(SETTINGS, SimpleNamespace(intrinsics=None), tmp_path, [0, 4])


def test_files_of_different_lengths_are_refused(tmp_path):
    _write_rig(tmp_path)
    write_landmarks(tmp_path, 2, _landmarks(0.2)[:3], np.ones(3, bool), NAMES, "test estimator v1")
    with pytest.raises(ValueError, match="different numbers of frames"):
        _front_end(tmp_path)


def test_a_run_longer_than_the_files_is_an_error(tmp_path):
    _write_rig(tmp_path)
    front_end = _front_end(tmp_path)
    for _ in range(FRAMES):
        front_end(frames=None)
    with pytest.raises(RuntimeError, match="hold 4 frames"):
        front_end(frames=None)


def test_a_malformed_file_is_refused(tmp_path):
    np.savez(tmp_path / FILE.format(0), landmarks=_landmarks(0.0), valid=np.ones(FRAMES, bool),
             marker_names=np.asarray(NAMES))
    with pytest.raises(ValueError, match="lacks estimator"):
        read_landmarks(tmp_path / FILE.format(0))
    with pytest.raises(ValueError, match=r"valid is \(3,\), expected \(4,\)"):
        write_landmarks(tmp_path, 0, _landmarks(0.0), np.ones(3, bool), NAMES, "x")


@pytest.mark.parametrize("breach, message", [
    (lambda v: v._replace(poses3d=[v.poses3d[0] * 1000, v.poses3d[1]]), "not metres"),
    (lambda v: v._replace(valid_cam_ids=[0]), "not in valid_cam_ids but has landmarks"),
    (lambda v: v._replace(poses3d=[v.poses3d[0][:3], v.poses3d[1]]), r"expected \(4, 3\)"),
    (lambda v: v._replace(held=(3,)), "held views"),
])
def test_the_contract_check_names_a_breach(tmp_path, breach, message):
    _write_rig(tmp_path)
    views, _ = _front_end(tmp_path)(frames=None)
    with pytest.raises(ValueError, match=message):
        check_views(breach(views), cameras=2, landmarks=len(NAMES))


def test_replaying_landmarks_needs_neither_the_gpu_stack_nor_nlf():
    # Views moved out of rtcosmik.front_end.nlf.estimator, which imports torch, ultralytics and meshcat.
    code = ("import sys, json; import rtcosmik.front_end.precomputed; "
            "print(json.dumps(sorted(m for m in ('torch', 'ultralytics', 'meshcat', "
            "'rtcosmik.front_end.nlf.estimator') if m in sys.modules)))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": SRC}, check=True)
    assert json.loads(out.stdout.strip().splitlines()[-1]) == []


def test_nlf_still_exports_views():
    nlf = pytest.importorskip("rtcosmik.front_end.nlf.estimator")
    assert nlf.Views is Views
