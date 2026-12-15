"""What the calibration writes is what the toolbox's loaders read."""
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../src")))

from rtcosmik.calibration import files  # noqa: E402
from rtcosmik.camera import cam_utils  # noqa: E402

K0 = np.array([[900.0, 0.0, 640.0], [0.0, 910.0, 360.0], [0.0, 0.0, 1.0]])
K2 = np.array([[880.0, 0.0, 630.0], [0.0, 885.0, 350.0], [0.0, 0.0, 1.0]])
D0 = np.array([[0.1, -0.2, 0.001, 0.002, 0.05]])
D2 = np.zeros((1, 5))
# A quarter turn about z: p_2 = R p_0 + T.
R_02 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
T_02 = np.array([[0.5], [0.0], [0.1]])


def test_intrinsics_read_back(tmp_path):
    path = files.save_intrinsics(K0, D0, 0.21, 0, str(tmp_path))
    assert path == str(tmp_path / "intrinsics" / "camera_0_intrinsics.yaml")
    mtx, dist = cam_utils.load_cam_params(path)
    assert np.allclose(mtx, K0) and np.allclose(dist, D0)


def test_stereo_pose_reads_back_uninverted(tmp_path):
    path = files.save_stereo_pose(K0, D0, K2, D2, R_02, T_02, 0.6, 0, 2, str(tmp_path))
    assert path == str(tmp_path / "extrinsics" / "cam_to_cam" / "camera_0_to_camera_2.yaml")
    R, T = cam_utils.load_cam_to_cam(path)
    assert np.allclose(R, R_02) and np.allclose(T, [0.5, 0.0, 0.1])


def test_world_pose_reads_back_as_the_camera_in_the_world(tmp_path):
    path = files.save_world_pose(R_02, [1.0, 2.0, 1.5], 0, str(tmp_path))
    assert path == str(tmp_path / "extrinsics" / "cam_to_world" / "camera_0"
                       / "camera_0_extrinsics.yaml")
    R, T = cam_utils.load_world_transformation(str(tmp_path), ref_camera=0, required=True)
    assert np.allclose(R, R_02) and np.allclose(T, [1.0, 2.0, 1.5])
    placed = cam_utils.describe_camera_placement(str(tmp_path), camera_ids=[0, 2])
    assert list(placed) == [0] and np.allclose(placed[0], [1.0, 2.0, 1.5])


def test_written_rig_loads_as_stereo_pairs_plus_one_world_pose(tmp_path):
    root = str(tmp_path)
    files.save_intrinsics(K0, D0, 0.2, 0, root)
    files.save_intrinsics(K2, D2, 0.2, 2, root)
    files.save_stereo_pose(K0, D0, K2, D2, R_02, T_02, 0.6, 0, 2, root)
    files.save_world_pose(np.eye(3), [0.0, 0.0, 1.0], 0, root)

    mtxs, dists, projections, _, _ = cam_utils.load_camera_parameters(root, camera_ids=[0, 2])

    assert np.allclose(mtxs[1], K2) and np.allclose(dists[0], D0)
    assert np.allclose(projections[0], np.hstack([np.eye(3), np.zeros((3, 1))]))
    assert np.allclose(projections[1], np.hstack([R_02, T_02]))


def test_manifest_records_the_port_and_label_of_each_camera(tmp_path, monkeypatch):
    ports = {0: "usb-0000:00:14.0-7.1", 2: "usb-0000:00:14.0-8.1"}
    monkeypatch.setattr(files, "camera_bus_info", lambda index: ports.get(index))
    monkeypatch.setattr(cam_utils, "camera_bus_info", lambda index: ports.get(index))

    path = files.save_camera_manifest(str(tmp_path), [0, 2], labels={2: "front_right"},
                                      devices={0: 0, 2: 2})

    assert path == str(tmp_path / "cameras.yaml")
    manifest = cam_utils.load_camera_manifest(str(tmp_path))
    assert manifest[0]["bus_info"] == "usb-0000:00:14.0-7.1" and "label" not in manifest[0]
    assert manifest[2]["bus_info"] == "usb-0000:00:14.0-8.1"
    assert manifest[2]["label"] == "front_right"


def test_the_manifest_is_updated_for_the_cameras_of_a_run(tmp_path, monkeypatch):
    """Calibrating camera 2 again, captured from /dev/video5, keeps the other
    entries and camera 2's label."""
    monkeypatch.setattr(files, "camera_hardware_info",
                        lambda index: {"model": "Cam", "bus_info": f"port-{index}"})
    root = str(tmp_path)
    files.save_camera_manifest(root, [0, 2, 4], labels={2: "right"}, devices={0: 0, 2: 2, 4: 4})

    files.save_camera_manifest(root, [2], devices={2: 5})

    assert cam_utils.load_camera_manifest(root) == {
        0: {"id": 0, "model": "Cam", "bus_info": "port-0"},
        2: {"id": 2, "label": "right", "model": "Cam", "bus_info": "port-5"},
        4: {"id": 4, "model": "Cam", "bus_info": "port-4"}}


def test_cameras_calibrated_from_images_record_no_hardware(tmp_path, monkeypatch):
    """The images say nothing of the devices attached now: a camera keeps the
    hardware recorded, and a new one gets its id and label only."""
    monkeypatch.setattr(files, "camera_hardware_info", lambda index: {"bus_info": f"port-{index}"})
    root = str(tmp_path)
    files.save_camera_manifest(root, [0], devices={0: 3})

    files.save_camera_manifest(root, [0, 8], labels={8: "side"})

    assert cam_utils.load_camera_manifest(root) == {
        0: {"id": 0, "bus_info": "port-3"}, 8: {"id": 8, "label": "side"}}


def test_hardware_info_leaves_out_what_cannot_be_read(monkeypatch):
    monkeypatch.setattr(files, "camera_bus_info", lambda index: None)
    assert files.camera_hardware_info(987654) == {}


def test_relative_poses_are_read_back_and_replace_stale_world_poses(tmp_path):
    from rtcosmik.calibration.files import (save_intrinsics, save_relative_poses,
                                            save_world_pose)
    from rtcosmik.camera.cam_utils import load_camera_parameters
    cameras, root = [0, 2, 4], str(tmp_path)
    K, D = np.array([[700.0, 0, 640], [0, 700.0, 360], [0, 0, 1]]), np.zeros((1, 5))
    turn = cv2.Rodrigues(np.array([0.1, -0.4, 0.2]))[0]
    poses = [(np.eye(3), np.zeros(3)), (turn, np.array([0.8, 0.0, 0.1])),
             (turn @ turn, np.array([-0.3, 0.2, 5.0]))]
    for camera in cameras:
        save_intrinsics(K, D, 0.0, camera, root)
        save_world_pose(np.eye(3), np.array([9.0, 9.0, 9.0]), camera, root)
    save_relative_poses(poses, [(K, D)] * 3, cameras, root)
    rotations, translations = load_camera_parameters(root, cameras)[3:]
    for (R, T), rotation, translation in zip(poses, rotations, translations):
        assert np.allclose(rotation, R)
        assert np.allclose(np.ravel(translation), T)


def _poses(turn):
    """Cameras 0, 2 and 4 placed relative to camera 0, ``turn`` apart."""
    R = cv2.Rodrigues(np.array([0.1, -turn, 0.2]))[0]
    return [(np.eye(3), np.zeros(3)), (R, np.array([0.8, 0.0, 0.1])),
            (R @ R, np.array([-0.3, 0.2, 5.0]))]


def test_a_new_chain_replaces_the_pairs_between_its_cameras(tmp_path):
    # A walk places the cameras again, another camera first: the old pairs
    # between them, in either direction, must not be read beside the new ones.
    from rtcosmik.camera.cam_utils import load_camera_parameters
    root, K, D = str(tmp_path), K0, D0
    for camera in (0, 2, 4, 6):
        files.save_intrinsics(K, D, 0.0, camera, root)
    files.save_relative_poses(_poses(0.4), [(K, D)] * 3, [0, 2, 4], root)
    files.save_stereo_pose(K, D, K, D, R_02, T_02, 0.6, 4, 6, root)   # camera 6 not placed again
    new = _poses(-0.7)
    files.save_relative_poses(new, [(K, D)] * 3, [2, 0, 4], root)

    assert sorted(os.listdir(tmp_path / "extrinsics" / "cam_to_cam")) == [
        "camera_0_to_camera_4.yaml", "camera_2_to_camera_0.yaml", "camera_4_to_camera_6.yaml"]
    rotations, translations = load_camera_parameters(root, [2, 0, 4])[3:]
    for (R, T), rotation, translation in zip(new, rotations, translations):
        assert np.allclose(rotation, R) and np.allclose(np.ravel(translation), T)


def _fitted_against_motion_capture(root, camera, layout):
    """A camera's world pose as a dataset holds it, fitted against motion capture."""
    folder = tmp = os.path.join(root, "extrinsics", "cam_to_world", f"camera_{camera}")
    if layout == "session":
        tmp = os.path.join(folder, "calib_1")
    os.makedirs(tmp, exist_ok=True)
    if layout == "aggregated":
        files.save_world_pose(np.eye(3), [0.0, 0.0, 1.0], camera, root)
        path = files.world_pose_path(root, camera)
        with open(path, "a") as handle:
            handle.write("  rms_error: 0.001\n  source_file: soder.txt\n")
        return path
    path = os.path.join(tmp, "soder.txt")
    with open(path, "w") as handle:
        handle.write("R = [1 0 0; 0 1 0; 0 0 1]\nd = [0 0 1]\n")
    return path


@pytest.mark.parametrize("layout", ["session", "direct", "aggregated"])
def test_a_pose_fitted_against_motion_capture_is_never_removed_or_shadowed(tmp_path, layout):
    root = str(tmp_path)
    fitted = {camera: _fitted_against_motion_capture(root, camera, layout) for camera in (0, 2)}
    before = {camera: open(path).read() for camera, path in fitted.items()}

    assert files.foreign_world_poses(root, [0, 2, 4]) == [0, 2]
    with pytest.raises(FileExistsError, match="camera_2"):
        files.save_relative_poses(_poses(0.4), [(K0, D0)] * 3, [0, 2, 4], root)
    with pytest.raises(FileExistsError, match="camera_0"):
        files.save_world_pose(np.eye(3), [0.0, 0.0, 2.0], 0, root)

    assert {camera: open(path).read() for camera, path in fitted.items()} == before
    assert not os.path.exists(os.path.join(root, "extrinsics", "cam_to_cam"))
    assert sorted(os.listdir(os.path.join(root, "extrinsics", "cam_to_world", "camera_0"))) == (
        ["camera_0_extrinsics.yaml"] if layout == "aggregated" else
        ["calib_1"] if layout == "session" else ["soder.txt"])


def test_the_toolboxs_own_world_poses_are_replaced(tmp_path):
    root = str(tmp_path)
    files.save_world_pose(np.eye(3), [0.0, 0.0, 1.0], 0, root)
    assert files.foreign_world_poses(root, [0]) == []
    files.save_world_pose(R_02, [0.0, 0.0, 2.0], 0, root)
    R, T = cam_utils.load_world_transformation(root, ref_camera=0, required=True)
    assert np.allclose(R, R_02) and np.allclose(T, [0.0, 0.0, 2.0])
