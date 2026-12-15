"""Calibration.load: a rig's calibration, written by the toolbox's own writers,
loaded in one place, with the camera order and the world-pose fallback stated."""
import logging

import numpy as np
import pytest

from rtcosmik.calibration import Calibration, files

K0 = np.array([[900.0, 0.0, 640.0], [0.0, 910.0, 360.0], [0.0, 0.0, 1.0]])
K2 = np.array([[880.0, 0.0, 630.0], [0.0, 885.0, 350.0], [0.0, 0.0, 1.0]])
D0 = np.array([[0.1, -0.2, 0.001, 0.002, 0.05]])
D2 = np.zeros((1, 5))
# A quarter turn about z: p_2 = R p_0 + T.
R_02 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
T_02 = np.array([[0.5], [0.0], [0.1]])
IDENTITY = np.hstack([np.eye(3), np.zeros((3, 1))])


def _rig(root, world_pose_of=None):
    files.save_intrinsics(K0, D0, 0.2, 0, root)
    files.save_intrinsics(K2, D2, 0.2, 2, root)
    files.save_stereo_pose(K0, D0, K2, D2, R_02, T_02, 0.6, 0, 2, root)
    if world_pose_of is not None:
        files.save_world_pose(np.eye(3), [0.0, 0.0, 1.0], world_pose_of, root)
    return root


def test_a_rig_loads_with_its_cameras_in_order(tmp_path):
    rig = Calibration.load(_rig(str(tmp_path), world_pose_of=0), [0, 2])

    assert rig.cameras == (0, 2) and rig.num_cameras == 2
    assert np.allclose(rig.intrinsics[1], K2) and np.allclose(rig.distortions[0], D0)
    assert np.allclose(rig.projections[0], IDENTITY)
    assert np.allclose(rig.projections[1], np.hstack([R_02, T_02]))
    assert np.allclose(rig.world_R, np.eye(3)) and np.allclose(rig.world_T, [0.0, 0.0, 1.0])


def test_the_camera_with_a_world_pose_comes_first(tmp_path):
    # A wand anchors one camera; asked second, it becomes the reference.
    rig = Calibration.load(_rig(str(tmp_path), world_pose_of=2), [0, 2])

    assert rig.cameras == (2, 0)
    assert np.allclose(rig.intrinsics[0], K2) and np.allclose(rig.projections[0], IDENTITY)
    assert np.allclose(rig.world_T, [0.0, 0.0, 1.0])


def test_without_a_world_pose_the_reference_frame_is_the_world_said_in_the_log(tmp_path, caplog):
    with caplog.at_level(logging.WARNING):
        rig = Calibration.load(_rig(str(tmp_path)), [0, 2])

    assert rig.cameras == (0, 2)
    assert np.array_equal(rig.world_R, np.eye(3)) and np.array_equal(rig.world_T, np.zeros(3))
    assert "No world pose for reference camera 0" in caplog.text


def test_a_world_pose_can_be_required(tmp_path):
    with pytest.raises(FileNotFoundError, match="reference camera 0"):
        Calibration.load(_rig(str(tmp_path)), [0, 2], require_world_pose=True)


def test_no_camera_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no camera"):
        Calibration.load(_rig(str(tmp_path), world_pose_of=0), [])
