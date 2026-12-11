"""calibrate_cameras.py run on rendered images of a rig of known geometry.

The rig is test_checkerboard's: camera 2 sits 0.8 m to the right of camera 0,
turned 20 degrees towards it, and both see the same ten board poses.
"""
import importlib.util
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../src")))

from rtcosmik.calibration import files  # noqa: E402
from rtcosmik.camera import cam_utils  # noqa: E402
from rtcosmik.config_loader import settings  # noqa: E402

from .test_checkerboard import (  # noqa: E402
    BASELINE, HEIGHT, SQUARE, SQUARES, TOE_IN, WIDTH, board_poses, render, rot_y)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))


def run_script(name, *arguments):
    """Run a calibration script's main() with these command-line arguments."""
    path = os.path.join(REPO, "scripts", "python", "calibration", f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    argv, sys.argv = sys.argv, [path, "--from-images", "--no-show", *arguments]
    try:
        module.main()
    finally:
        sys.argv = argv


def write_shots(images_root, hidden=()):
    """The rig's shots where calibrate_cameras.py reads them; ``hidden`` (camera, shot) show no board."""
    placements = {0: (np.eye(3), np.zeros(3)),
                  2: (rot_y(-TOE_IN), np.array([BASELINE, 0.0, 0.0]))}
    blank = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    for camera_id, placement in placements.items():
        folder = images_root / f"images_calib_cam_{camera_id}" / "color"
        folder.mkdir(parents=True)
        for shot, (board_R, board_T) in enumerate(board_poses()):
            image = blank if (camera_id, shot) in hidden else render(board_R, board_T, *placement)
            cv2.imwrite(str(folder / f"img_{shot}.png"), image)
    return str(images_root)


def written(root):
    return sorted(os.path.relpath(os.path.join(folder, name), root)
                  for folder, _, names in os.walk(root) for name in names)


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    """The patches every run needs: the rendered board, and the USB port behind each id."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(settings, "checkerboard_rows", SQUARES[0] - 1)
        patch.setattr(settings, "checkerboard_columns", SQUARES[1] - 1)
        patch.setattr(settings, "checkerboard_square_size", SQUARE)
        patch.setattr(files, "camera_hardware_info", lambda index: {"bus_info": f"port-{index}"})
        yield write_shots(tmp_path_factory.mktemp("images"))


@pytest.fixture(scope="module")
def two_cameras(rig, tmp_path_factory):
    """A calibration directory after calibrating cameras 0 and 2."""
    root = str(tmp_path_factory.mktemp("cam_params"))
    run_script("calibrate_cameras", "--cameras", "0", "2", "--cam-params", root,
               "--images", rig, "--labels", "0=left")
    return root


def test_checkerboard_writes_the_layout(two_cameras):
    assert written(two_cameras) == ["cameras.yaml",
                                    "extrinsics/cam_to_cam/camera_0_to_camera_2.yaml",
                                    "intrinsics/camera_0_intrinsics.yaml",
                                    "intrinsics/camera_2_intrinsics.yaml"]
    manifest = cam_utils.load_camera_manifest(two_cameras)
    assert manifest[0] == {"id": 0, "label": "left", "bus_info": "port-0"}
    assert manifest[2] == {"id": 2, "bus_info": "port-2"}


def test_checkerboard_places_the_second_camera(two_cameras):
    mtxs, _, _, rotations, translations = cam_utils.load_camera_parameters(
        two_cameras, camera_ids=[0, 2])
    for mtx in mtxs:
        assert mtx[0, 0] == pytest.approx(600.0, rel=0.02)
        assert mtx[1, 1] == pytest.approx(600.0, rel=0.02)
    # p_2 = R p_0 + T: camera 2's centre, in camera 0's frame, is -R^T T. The
    # intrinsics come from the same shots rather than given, so its depth is
    # less certain than the baseline (measured: 14 mm off).
    R, T = np.asarray(rotations[1]), np.ravel(translations[1])
    assert np.linalg.norm(T) == pytest.approx(BASELINE, abs=0.005)
    assert np.allclose(-R.T @ T, [BASELINE, 0.0, 0.0], atol=0.02)
    assert np.allclose(R.T @ [0.0, 0.0, 1.0], [-np.sin(TOE_IN), 0.0, np.cos(TOE_IN)], atol=0.01)


def test_one_camera_gets_its_intrinsics_only(rig, tmp_path):
    # One camera is enough for joint angles; it has no pair to relate.
    root = str(tmp_path / "cam_params")
    run_script("calibrate_cameras", "--cameras", "0", "--cam-params", root, "--images", rig)

    assert written(root) == ["cameras.yaml", "intrinsics/camera_0_intrinsics.yaml"]
    mtxs, _, _, _, _ = cam_utils.load_camera_parameters(root, camera_ids=[0])
    assert mtxs[0][0, 0] == pytest.approx(600.0, rel=0.02)


def test_a_pair_seen_together_too_rarely_is_refused(rig, tmp_path):
    # Camera 2 misses the board in half the shots: 5 shared, 6 needed.
    images = write_shots(tmp_path / "images", hidden={(2, shot) for shot in range(5)})
    root = str(tmp_path / "cam_params")

    with pytest.raises(SystemExit, match=r"only 5 of 10 shots show the checkerboard to both "
                                         r"cameras \(need 6\)"):
        run_script("calibrate_cameras", "--cameras", "0", "2", "--cam-params", root,
                   "--images", images)
    assert not os.path.exists(os.path.join(root, "extrinsics"))
