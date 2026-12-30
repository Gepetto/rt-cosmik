"""The calibration scripts run on rendered images of a rig of known geometry.

The rig is test_checkerboard's: camera 2 sits 0.8 m to the right of camera 0,
turned 20 degrees towards it, and both see the same ten board poses. The wand
is test_world_frame's, pointed at the corners of a world frame placed about
2 m in front of the cameras.
"""
import functools
import glob
import importlib.util
import os
import re
import sys
import time

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../src")))

from rtcosmik.calibration import files  # noqa: E402
from rtcosmik.camera import cam_utils  # noqa: E402
from rtcosmik.config_loader import settings  # noqa: E402

from .test_checkerboard import (  # noqa: E402
    BASELINE, HEIGHT, K, SQUARE, SQUARES, TOE_IN, WIDTH, board_poses, render,
    render_bowed, rot_y)
from .test_world_frame import (  # noqa: E402
    MARKER_SIZE, TIP_OFFSET, render_marker, with_stray_marker)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))

# Camera axes and centre in camera 0's frame.
PLACEMENTS = {0: (np.eye(3), np.zeros(3)),
              2: (rot_y(-TOE_IN), np.array([BASELINE, 0.0, 0.0]))}


def run_script(name, *arguments, live=False):
    """Run a calibration script's main() with these command-line arguments.

    Without windows, and from the images on disk unless ``live``.
    """
    path = os.path.join(REPO, "scripts", "python", "calibration", f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    flags = ["--no-show"] if live else ["--from-images", "--no-show"]
    argv, sys.argv = sys.argv, [path, *flags, *arguments]
    try:
        module.main()
    finally:
        sys.argv = argv


def write_shots(images_root, hidden=(), render=render):
    """The rig's shots where calibrate_cameras.py reads them; ``hidden`` (camera, shot) show no board."""
    blank = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    for camera_id, placement in PLACEMENTS.items():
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
    """The patches every run needs: the rendered board and wand, and the USB port behind each id."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(settings, "checkerboard_rows", SQUARES[0] - 1)
        patch.setattr(settings, "checkerboard_columns", SQUARES[1] - 1)
        patch.setattr(settings, "checkerboard_square_size", SQUARE)
        patch.setattr(settings, "wand_marker_size", MARKER_SIZE)
        patch.setattr(settings, "wand_tip_offset", TIP_OFFSET)
        patch.setattr(settings, "wand_marker_id", None)
        patch.setattr(cam_utils, "camera_hardware_info", lambda index: {"bus_info": f"port-{index}"})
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
    # From images: they say nothing of the devices attached now.
    manifest = cam_utils.load_camera_manifest(two_cameras)
    assert manifest[0] == {"id": 0, "label": "left"}
    assert manifest[2] == {"id": 2}


def test_checkerboard_places_the_second_camera(two_cameras):
    mtxs, _, _, rotations, translations = files.load_camera_parameters(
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


def test_a_bowed_board_calibrates_as_well_as_a_flat_one(rig, tmp_path, capsys):
    # The lab's board bulges by 4 mm. Taken for flat, it moved the focal
    # lengths by 2-4 % and the positions measured by 20 mm (median), with
    # reprojection errors of 0.2 px that showed nothing.
    images = write_shots(tmp_path / "images", render=functools.partial(render_bowed, 0.004))
    root = str(tmp_path / "cam_params")
    run_script("calibrate_cameras", "--cameras", "0", "2", "--cam-params", root, "--images", images)

    mtxs, _, _, rotations, translations = files.load_camera_parameters(
        root, camera_ids=[0, 2])
    for mtx in mtxs:
        assert mtx[0, 0] == pytest.approx(600.0, rel=0.005)
        assert mtx[1, 1] == pytest.approx(600.0, rel=0.005)
    R, T = np.asarray(rotations[1]), np.ravel(translations[1])
    assert np.allclose(-R.T @ T, [BASELINE, 0.0, 0.0], atol=0.01)
    # Said, so that a board that bends for good is replaced.
    bulges = [float(mm) for mm in re.findall(r"bulges by ([0-9.]+) mm", capsys.readouterr().out)]
    assert len(bulges) == 2 and np.allclose(bulges, 4.0, atol=1.0)


def test_one_camera_gets_its_intrinsics_only(rig, tmp_path):
    # One camera is enough for joint angles; it has no pair to relate.
    root = str(tmp_path / "cam_params")
    run_script("calibrate_cameras", "--cameras", "0", "--cam-params", root, "--images", rig)

    assert written(root) == ["cameras.yaml", "intrinsics/camera_0_intrinsics.yaml"]
    mtxs, _, _, _, _ = files.load_camera_parameters(root, camera_ids=[0])
    assert mtxs[0][0, 0] == pytest.approx(600.0, rel=0.02)


def test_cameras_that_never_share_the_board_get_their_intrinsics_without_pairs(rig, tmp_path):
    # Cameras facing each other: the board is shown to one at a time. Their
    # pairs come from calibrate_from_human.py instead.
    images = write_shots(tmp_path / "images",
                         hidden={(0, shot) for shot in range(5, 10)}
                         | {(2, shot) for shot in range(5)})
    root = str(tmp_path / "cam_params")

    run_script("calibrate_cameras", "--cameras", "0", "2", "--no-pairs",
               "--cam-params", root, "--images", images)

    assert written(root) == ["cameras.yaml", "intrinsics/camera_0_intrinsics.yaml",
                             "intrinsics/camera_2_intrinsics.yaml"]
    for camera_id in (0, 2):
        mtx, _ = files.load_cam_params(files.intrinsics_path(root, camera_id))
        assert mtx[0, 0] == pytest.approx(600.0, rel=0.02)


def test_a_capture_without_the_board_is_refused_in_words(rig, tmp_path):
    """``q`` pressed before any view was saved, or a camera that never saw the board."""
    empty = tmp_path / "empty"
    for camera_id in PLACEMENTS:
        (empty / f"images_calib_cam_{camera_id}" / "color").mkdir(parents=True)
    unseen = write_shots(tmp_path / "unseen", hidden={(0, shot) for shot in range(10)})

    for images in (empty, unseen):
        with pytest.raises(SystemExit, match="camera_0: no view shows the checkerboard"):
            run_script("calibrate_cameras", "--cameras", "0", "2", "--images", str(images),
                       "--cam-params", str(tmp_path / "cam_params"))


def test_a_pair_seen_together_too_rarely_is_refused(rig, tmp_path):
    # Camera 2 misses the board in half the shots: 5 shared, 6 needed.
    images = write_shots(tmp_path / "images", hidden={(2, shot) for shot in range(5)})
    root = str(tmp_path / "cam_params")

    with pytest.raises(SystemExit, match=r"only 5 of 10 shots show the checkerboard to both "
                                         r"cameras \(need 6\)"):
        run_script("calibrate_cameras", "--cameras", "0", "2", "--cam-params", root,
                   "--images", images)
    assert not os.path.exists(os.path.join(root, "extrinsics"))


def test_new_pairs_replace_the_old_ones_between_the_same_cameras(rig, tmp_path):
    # An earlier calibration, camera 2 first, left camera_2_to_camera_0: read
    # beside the new pair, it would place camera 2 where it was then.
    root = str(tmp_path / "cam_params")
    old = files.save_stereo_pose(K, np.zeros((1, 5)), K, np.zeros((1, 5)), np.eye(3),
                                 np.array([5.0, 0.0, 0.0]), 0.6, 2, 0, root)
    images = write_shots(tmp_path / "images", hidden={(2, shot) for shot in range(5)})
    with pytest.raises(SystemExit, match="only 5 of 10 shots"):
        run_script("calibrate_cameras", "--cameras", "0", "2", "--cam-params", root,
                   "--images", images)
    assert os.path.isfile(old)      # a calibration that fails leaves the old one whole

    run_script("calibrate_cameras", "--cameras", "0", "2", "--cam-params", root, "--images", rig)
    assert os.listdir(os.path.dirname(old)) == ["camera_0_to_camera_2.yaml"]
    R, T = (np.asarray(v) for v in files.load_camera_parameters(root, [2, 0])[3:])
    # Camera 0's centre in camera 2's frame: ahead of it, to its left.
    assert np.allclose(-R[1].T @ np.ravel(T[1]), [-BASELINE * np.cos(TOE_IN), 0.0,
                                                  BASELINE * np.sin(TOE_IN)], atol=0.02)


# --- the world frame, from the wand --------------------------------------------

# The world frame in camera 0's frame: x to the right, z up, y away from the
# cameras, its origin 2.2 m in front of camera 0 and 0.3 m below it.
WORLD_ORIGIN = np.array([0.3, 0.3, 2.2])
WORLD_AXES = np.column_stack([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
# Camera 0 in that world: p_world = R p_camera_0 + T.
CAMERA_0_IN_WORLD = (WORLD_AXES.T, -WORLD_AXES.T @ WORLD_ORIGIN)
# Where the tip is pointed, in world coordinates: the origin and a point along x
# on the ground; two points across the origin, then two across a point behind
# it on x, at the robot base.
GROUND_POSITIONS = [(0.0, 0.0, 0.0), (0.4, 0.0, 0.0), (0.0, 0.2, 0.0)]
ROBOT_POSITIONS = [(0.0, 0.2, 0.0), (0.0, -0.2, 0.0), (-0.4, 0.2, 0.0), (-0.4, -0.2, 0.0)]


def world_point(position):
    """A point given in world coordinates, in camera 0's frame."""
    return WORLD_ORIGIN + WORLD_AXES @ np.asarray(position, dtype=float)


def wand_views(tip):
    """``{camera_id: image}``: the wand held tip down at ``tip`` (camera 0's frame), its marker facing camera 0."""
    right, down = np.array([-1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0])
    # The tip lies along the marker's up edge, which points to the floor.
    centre = tip + np.asarray(TIP_OFFSET)[1] * down
    return {camera_id: render_marker(axes.T @ (centre - centre_of_camera),
                                     axes.T @ right, axes.T @ down)
            for camera_id, (axes, centre_of_camera) in PLACEMENTS.items()}


def wand_shots(positions):
    """``{camera_id: [image]}``: the wand at each position."""
    shots = {camera_id: [] for camera_id in PLACEMENTS}
    for position in positions:
        for camera_id, image in wand_views(world_point(position)).items():
            shots[camera_id].append(image)
    return shots


def write_wand_shots(images_root, positions):
    """The wand's shots where set_world_frame.py reads them."""
    for camera_id, images in wand_shots(positions).items():
        folder = images_root / f"images_world_cam_{camera_id}" / "color"
        folder.mkdir(parents=True)
        for index, image in enumerate(images):
            cv2.imwrite(str(folder / f"img_{index}.png"), image)
    return str(images_root)


def exact_calibration(root):
    """The rig's exact intrinsics and stereo pair in ``root``, so that only the wand is measured."""
    for camera_id in PLACEMENTS:
        files.save_intrinsics(K, np.zeros((1, 5)), 0.0, camera_id, root)
    axes, centre = PLACEMENTS[2]
    # p_2 = R p_0 + T
    files.save_stereo_pose(K, np.zeros((1, 5)), K, np.zeros((1, 5)), axes.T,
                           (-axes.T @ centre).reshape(3, 1), 0.0, 0, 2, root)
    return root


@pytest.fixture
def calibrated(tmp_path):
    return exact_calibration(str(tmp_path / "cam_params"))


def assert_camera_0_placed(root):
    """Camera 0's saved world pose against the rendered world frame.

    The marker is about 55 px wide at 2.2 m, so its distance, along the world
    y axis here, is the least certain. Measured: the robot frame 42 mm off,
    nearly all along y, and turned 0.05 degree; the ground frame 32 mm off,
    20 mm of it in height, and turned 0.5 degree, its plane resting on a
    single position 0.2 m from the origin.
    """
    R, T = files.load_world_transformation(root, ref_camera=0, required=True)
    R_true, T_true = CAMERA_0_IN_WORLD
    angle = np.degrees(np.arccos(np.clip((np.trace(R @ R_true.T) - 1.0) / 2.0, -1.0, 1.0)))
    assert angle < 1.0
    assert T[2] == pytest.approx(T_true[2], abs=0.03)
    assert np.linalg.norm(T - T_true) < 0.06


def test_robot_frame_anchors_the_reference_camera_only(rig, calibrated, tmp_path, capsys):
    images = write_wand_shots(tmp_path / "images", ROBOT_POSITIONS)

    run_script("set_world_frame", "--cameras", "0", "2", "--robot",
               "--cam-params", calibrated, "--images", images)

    assert os.listdir(os.path.join(calibrated, "extrinsics", "cam_to_world")) == ["camera_0"]
    assert_camera_0_placed(calibrated)
    assert os.path.isfile(os.path.join(calibrated, "world_frame_check.png"))
    told = capsys.readouterr().out
    assert "camera_0: the marker's corners within" in told
    assert "warning" not in told
    # The toolbox still places camera 2 through the stereo pair.
    _, _, _, _, translations = files.load_camera_parameters(calibrated, camera_ids=[0, 2])
    assert np.linalg.norm(translations[1]) == pytest.approx(BASELINE, abs=1e-9)


def test_a_robot_base_pointed_askew_is_warned_about(rig, calibrated, tmp_path, capsys):
    askew = np.array(ROBOT_POSITIONS, dtype=float)
    askew[0] += 0.4 * (askew[0] - askew[2])
    images = write_wand_shots(tmp_path / "images", askew)

    run_script("set_world_frame", "--cameras", "0", "2", "--robot",
               "--cam-params", calibrated, "--images", images)
    assert "deg from square" in capsys.readouterr().out


def test_both_cameras_place_the_world_frame(rig, calibrated, tmp_path):
    # From camera 0 alone the same images put it 42 mm off (assert_camera_0_placed).
    images = write_wand_shots(tmp_path / "images", ROBOT_POSITIONS)

    run_script("set_world_frame", "--cameras", "0", "2", "--robot",
               "--cam-params", calibrated, "--images", images)

    _, T = files.load_world_transformation(calibrated, ref_camera=0, required=True)
    assert np.linalg.norm(T - CAMERA_0_IN_WORLD[1]) < 0.015


def test_a_camera_that_moved_since_its_calibration_is_warned_about(rig, calibrated, tmp_path,
                                                                   capsys):
    axes, centre = PLACEMENTS[2]
    files.save_stereo_pose(K, np.zeros((1, 5)), K, np.zeros((1, 5)), rot_y(np.radians(2)) @ axes.T,
                           (-axes.T @ centre).reshape(3, 1), 0.0, 0, 2, calibrated)
    images = write_wand_shots(tmp_path / "images", ROBOT_POSITIONS)

    run_script("set_world_frame", "--cameras", "0", "2", "--robot",
               "--cam-params", calibrated, "--images", images)

    assert "warning: the cameras disagree" in capsys.readouterr().out


def test_ground_frame_from_three_positions(rig, calibrated, tmp_path):
    images = write_wand_shots(tmp_path / "images", GROUND_POSITIONS)

    run_script("set_world_frame", "--cameras", "0", "2", "--cam-params", calibrated,
               "--images", images)

    assert_camera_0_placed(calibrated)


def test_ground_frame_refuses_robot_images(rig, calibrated, tmp_path, capsys):
    images = write_wand_shots(tmp_path / "images", ROBOT_POSITIONS)

    with pytest.raises(SystemExit, match="no usable wand measurement"):
        run_script("set_world_frame", "--cameras", "0", "2", "--cam-params", calibrated,
                   "--images", images)
    assert "4 images (need 3)" in capsys.readouterr().out
    assert files.cam_to_world_path(calibrated, 0) is None


def test_world_frame_needs_intrinsics(rig, tmp_path):
    images = write_wand_shots(tmp_path / "images", ROBOT_POSITIONS)
    with pytest.raises(SystemExit, match="missing intrinsics"):
        run_script("set_world_frame", "--cameras", "0", "2", "--robot",
                   "--cam-params", str(tmp_path / "cam_params"), "--images", images)


def test_one_camera_gets_a_world_pose(rig, calibrated, tmp_path):
    images = write_wand_shots(tmp_path / "images", ROBOT_POSITIONS)

    run_script("set_world_frame", "--cameras", "0", "--robot", "--cam-params", calibrated,
               "--images", images)

    assert_camera_0_placed(calibrated)


class FakeRig:
    """Cameras showing their images in turn, one per read, ``frame_time`` apart on
    the rig's clock; q once all are read, and ``keys`` ({reads: key}) before.

    As in OpenCV, the keys reach the script only through a window it opened.
    """

    def __init__(self, shots, frame_time=1 / 40, keys=None):
        self.shots, self.frame_time, self.keys = shots, frame_time, keys or {}
        self.reads = {}
        self.window = False
        self.unheard = 0

    def device(self, index, api=None):
        rig = self
        rig.reads[index] = 0

        class Device:
            def set(self, *_):
                return True

            def read(self):
                images = rig.shots[index]
                image = images[min(rig.reads[index], len(images) - 1)]
                rig.reads[index] += 1
                return True, image.copy()

            def release(self):
                pass

        return Device()

    def monotonic(self):
        return max(self.reads.values(), default=0) * self.frame_time

    def imshow(self, name, image):
        self.window = True

    def wait_key(self, delay):
        if not self.window:
            self.unheard += 1
            if self.unheard > 100:
                raise RuntimeError("no window: the operator's keys never reach the script")
            return -1
        ended = all(self.reads[index] >= len(self.shots[index]) for index in self.reads)
        return ord("q") if ended else ord(self.keys.get(min(self.reads.values()), "\xff"))

    def patch(self, monkeypatch):
        """Put the rig in place of OpenCV's cameras, window and keys, and of the clock."""
        monkeypatch.setattr(cv2, "VideoCapture", self.device)
        monkeypatch.setattr(cv2, "imshow", self.imshow)
        monkeypatch.setattr(cv2, "waitKey", self.wait_key)
        monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
        monkeypatch.setattr(time, "monotonic", self.monotonic)


#: Frames the board is held at each pose, and moved between two poses.
HOLD_FRAMES, MOVE_FRAMES = 6, 3


def held(images):
    """Each image for HOLD_FRAMES frames: a board held still, then moved at once."""
    return [image for image in images for _ in range(HOLD_FRAMES)]


# --- the wand saved once held still ----------------------------------------------

#: The wand held at each position for WAND_HOLD_FRAMES frames, longer than the
#: hold, and carried between positions in WAND_MOVE_FRAMES, lifted 0.3 m.
WAND_FRAME_TIME, WAND_HOLD_FRAMES, WAND_MOVE_FRAMES = 0.25, 12, 4


def moving_wand(positions):
    """The wand held at each position in turn, lifted and carried between them.

    Returns ``{camera_id: [image]}`` and ``{camera_id: [image at each position]}``.
    """
    points = [world_point(position) for position in positions]
    up = WORLD_AXES[:, 2]
    tips = []
    for index, point in enumerate(points):
        if index:
            for step in range(1, WAND_MOVE_FRAMES + 1):
                fraction = step / (WAND_MOVE_FRAMES + 1)
                carried = points[index - 1] + fraction * (point - points[index - 1])
                tips.append((carried + 0.3 * np.sin(np.pi * fraction) * up, False))
        tips.append((point, True))
    shots = {camera_id: [] for camera_id in PLACEMENTS}
    still = {camera_id: [] for camera_id in PLACEMENTS}
    for tip, held_there in tips:
        for camera_id, image in wand_views(tip).items():
            shots[camera_id] += [image] * (WAND_HOLD_FRAMES if held_there else 1)
            if held_there:
                still[camera_id].append(image)
    return shots, still


@pytest.fixture(scope="module")
def pointed(rig, tmp_path_factory):
    """set_world_frame.py live, the wand pointed at the robot positions in turn, no key pressed.

    With --no-show, which leaves out the check window: capturing needs its own.
    The images folder holds a previous capture's extra image.
    """
    shots, still = moving_wand(ROBOT_POSITIONS)
    images = tmp_path_factory.mktemp("pointed")
    previous = images / "images_world_cam_0" / "color"
    previous.mkdir(parents=True)
    cv2.imwrite(str(previous / "img_4.png"), np.full((HEIGHT, WIDTH, 3), 255, np.uint8))
    root = exact_calibration(str(tmp_path_factory.mktemp("cam_params")))
    fake = FakeRig(shots, frame_time=WAND_FRAME_TIME)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cam_utils, "list_cameras", lambda: {0: "fake", 2: "fake"})
        fake.patch(patch)
        run_script("set_world_frame", "--cameras", "0", "2", "--robot",
                   "--cam-params", root, "--images", str(images), live=True)
    return str(images), root, still, fake


def test_the_wand_is_saved_at_each_position_once_held_still(pointed):
    images, _, still, _ = pointed
    for camera_id in PLACEMENTS:
        folder = os.path.join(images, f"images_world_cam_{camera_id}", "color")
        names = sorted(os.listdir(folder))
        # One image per position, never the wand moving, and the previous
        # capture's image gone.
        assert names == [f"img_{index}.png" for index in range(len(ROBOT_POSITIONS))]
        for name, image in zip(names, still[camera_id]):
            assert np.array_equal(cv2.imread(os.path.join(folder, name)), image)


def test_a_position_saved_by_mistake_is_undone(rig, tmp_path, monkeypatch):
    # In the lab, the wand paused on its way was saved as a position: every
    # position after it was then off by one, and the capture had to start again.
    first, *others = ROBOT_POSITIONS
    shots, still = moving_wand([first, (0.3, 0.3, 0.3), *others])
    root = exact_calibration(str(tmp_path / "cam_params"))
    monkeypatch.setattr(cam_utils, "list_cameras", lambda: {0: "fake", 2: "fake"})
    paused_until = 2 * WAND_HOLD_FRAMES + WAND_MOVE_FRAMES
    FakeRig(shots, frame_time=WAND_FRAME_TIME, keys={paused_until: "u"}).patch(monkeypatch)
    run_script("set_world_frame", "--cameras", "0", "2", "--robot", "--cam-params", root,
               "--images", str(tmp_path / "images"), live=True)

    folder = tmp_path / "images" / "images_world_cam_0" / "color"
    assert sorted(os.listdir(folder)) == [f"img_{index}.png" for index in range(4)]
    for index, image in enumerate([still[0][0], *still[0][2:]]):
        assert np.array_equal(cv2.imread(str(folder / f"img_{index}.png")), image)
    assert_camera_0_placed(root)


def test_a_tag_in_view_is_never_taken_for_the_wand(rig, tmp_path, monkeypatch):
    # A static 4x4 tag on the wall in every view: held still from the start, it
    # would be saved at every position instead of the wand.
    shots, _ = moving_wand(ROBOT_POSITIONS)
    shots = {camera_id: [with_stray_marker(image) for image in images]
             for camera_id, images in shots.items()}
    root = exact_calibration(str(tmp_path / "cam_params"))
    monkeypatch.setattr(settings, "wand_marker_id", 7)
    monkeypatch.setattr(cam_utils, "list_cameras", lambda: {0: "fake", 2: "fake"})
    FakeRig(shots, frame_time=WAND_FRAME_TIME).patch(monkeypatch)
    run_script("set_world_frame", "--cameras", "0", "2", "--robot", "--cam-params", root,
               "--images", str(tmp_path / "images"), live=True)
    assert_camera_0_placed(root)


def test_the_capture_ends_by_itself_after_the_last_position(pointed):
    _, root, _, fake = pointed
    assert fake.reads[0] < len(fake.shots[0])  # nobody pressed q: the frames were not all read
    assert_camera_0_placed(root)


# --- after recabling: the cameras found by their USB port ----------------------

#: The rig as calibrated: camera 0 on port a, camera 2 on port b.
CALIBRATED_PORTS = {0: "port-a", 2: "port-b"}
#: Recabled: camera 2 is now /dev/video4, and /dev/video2 another camera, on port c.
RECABLED = {0: "port-a", 2: "port-c", 4: "port-b"}


def recabled(monkeypatch, root, fake):
    """``root``'s cameras.yaml as calibrated, the devices as recabled, showing ``fake``'s images."""
    import yaml
    with open(os.path.join(root, "cameras.yaml"), "w") as handle:
        yaml.safe_dump({"cameras": [{"id": i, "bus_info": port}
                                    for i, port in CALIBRATED_PORTS.items()]}, handle)
    monkeypatch.setattr(cam_utils, "list_cameras", lambda: {i: "fake" for i in RECABLED})
    monkeypatch.setattr(cam_utils, "camera_bus_info", RECABLED.get)
    monkeypatch.setattr(cam_utils, "camera_hardware_info", lambda index: {"bus_info": RECABLED[index]})
    fake.patch(monkeypatch)


def test_the_world_frame_pairs_each_view_with_its_intrinsics_after_recabling(
        rig, calibrated, tmp_path, monkeypatch):
    shots, still = moving_wand(ROBOT_POSITIONS)
    other = [np.full_like(image, 255) for image in shots[2]]
    recabled(monkeypatch, calibrated,
             FakeRig({0: shots[0], 2: other, 4: shots[2]}, frame_time=WAND_FRAME_TIME))
    images = str(tmp_path / "images")

    run_script("set_world_frame", "--cameras", "0", "2", "--robot",
               "--cam-params", calibrated, "--images", images, live=True)

    saved = cv2.imread(os.path.join(images, "images_world_cam_2", "color", "img_0.png"))
    assert np.array_equal(saved, still[2][0])          # /dev/video4's view, not /dev/video2's
    assert_camera_0_placed(calibrated)


def dataset_world_pose(root, camera_id):
    """A camera's world pose as a dataset holds it, fitted against motion capture."""
    path = os.path.join(root, "extrinsics", "cam_to_world", f"camera_{camera_id}", "calib_1",
                        "soder.txt")
    os.makedirs(os.path.dirname(path))
    with open(path, "w") as handle:
        handle.write("R = [1 0 0; 0 1 0; 0 0 1]\nd = [0 0 1]\n")
    return path


def contents(root):
    return {name: open(os.path.join(root, name), "rb").read() for name in written(root)}


def test_a_dataset_folder_is_refused_before_the_wand_is_captured(rig, calibrated, tmp_path,
                                                                monkeypatch):
    # The world frame would replace a pose fitted against motion capture: said
    # before anyone holds the wand at every position, not after.
    dataset_world_pose(calibrated, 0)
    fake = FakeRig({index: [] for index in RECABLED})
    recabled(monkeypatch, calibrated, fake)
    before = contents(calibrated)

    with pytest.raises(SystemExit, match=r"(?s)did not write the world poses of camera_0.*cam_to_cam"):
        run_script("set_world_frame", "--cameras", "0", "2", "--robot", "--cam-params", calibrated,
                   "--images", str(tmp_path / "images"), live=True)
    assert fake.reads == {}
    assert contents(calibrated) == before


def test_a_dataset_folder_is_refused_before_the_cameras_are_calibrated(rig, tmp_path):
    # Its intrinsics, pairs and fitted world poses stay as the dataset gave them.
    root = exact_calibration(str(tmp_path / "cam_params"))
    for camera_id in PLACEMENTS:
        dataset_world_pose(root, camera_id)
    before = contents(root)

    with pytest.raises(SystemExit, match=r"(?s)of camera_0, camera_2 in .*new folder"):
        run_script("calibrate_cameras", "--cameras", "0", "2", "--cam-params", root, "--images", rig)
    assert contents(root) == before


def test_calibrating_again_takes_the_cameras_the_ids_name(rig, tmp_path, monkeypatch):
    """And records the device each was captured from, keeping the other entries."""
    shots = {camera_id: [cv2.imread(path) for path in sorted(
        glob.glob(os.path.join(rig, f"images_calib_cam_{camera_id}", "color", "*.png")),
        key=lambda path: int(os.path.basename(path)[4:-4]))] for camera_id in PLACEMENTS}
    root = str(tmp_path / "cam_params")
    os.makedirs(root)
    recabled(monkeypatch, root, FakeRig({0: held(shots[0]), 4: held(shots[2]),
                                       2: held([np.full_like(i, 255) for i in shots[2]])}))
    with open(os.path.join(root, "cameras.yaml"), "a") as handle:
        handle.write("- {id: 6, bus_info: port-d, label: far}\n")

    run_script("calibrate_cameras", "--cameras", "0", "2", "--cam-params", root,
               "--images", str(tmp_path / "images"), live=True)

    _, _, _, _, translations = files.load_camera_parameters(root, camera_ids=[0, 2])
    assert np.linalg.norm(translations[1]) == pytest.approx(BASELINE, abs=0.005)
    assert cam_utils.load_camera_manifest(root) == {
        0: {"id": 0, "bus_info": "port-a"}, 2: {"id": 2, "bus_info": "port-b"},
        6: {"id": 6, "bus_info": "port-d", "label": "far"}}


# --- capture: the views saved by themselves ------------------------------------

def moving_board():
    """The board held at each of the rig's poses in turn, moved between them.

    Returns ``{camera_id: [image]}`` and ``{camera_id: [image of a still pose]}``.
    """
    poses = board_poses()
    frames = []
    for index, (board_R, board_T) in enumerate(poses):
        if index:
            previous_R, previous_T = poses[index - 1]
            for step in range(1, MOVE_FRAMES + 1):
                fraction = step / (MOVE_FRAMES + 1)
                frames.append((previous_R if fraction < 0.5 else board_R,
                               previous_T + fraction * (board_T - previous_T), False))
        frames.append((board_R, board_T, True))
    shots, still = {}, {}
    for camera_id, placement in PLACEMENTS.items():
        images = [(render(R, T, *placement), is_still) for R, T, is_still in frames]
        shots[camera_id] = [image for image, is_still in images
                            for _ in range(HOLD_FRAMES if is_still else 1)]
        still[camera_id] = [image for image, is_still in images if is_still]
    return shots, still


@pytest.fixture(scope="module")
def captured(rig, tmp_path_factory):
    """calibrate_cameras.py on the moving board, with no key pressed but the final q.

    The images folder holds a previous, longer capture.
    """
    shots, still = moving_board()
    images = tmp_path_factory.mktemp("captured")
    previous = images / "images_calib_cam_0" / "color"
    previous.mkdir(parents=True)
    cv2.imwrite(str(previous / "img_99.png"), np.full((HEIGHT, WIDTH, 3), 255, np.uint8))
    root = str(tmp_path_factory.mktemp("cam_params"))
    fake = FakeRig(shots)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(cam_utils, "list_cameras", lambda: {0: "fake", 2: "fake"})
        fake.patch(patch)
        run_script("calibrate_cameras", "--cameras", "0", "2", "--cam-params", root,
                   "--images", str(images), live=True)
    return str(images), root, still


def saved_images(images, camera_id):
    folder = os.path.join(images, f"images_calib_cam_{camera_id}", "color")
    return [cv2.imread(os.path.join(folder, name)) for name in sorted(os.listdir(folder))]


def test_only_the_board_held_still_is_saved(captured):
    images, _, still = captured
    for camera_id in PLACEMENTS:
        saved = saved_images(images, camera_id)
        assert len(saved) >= 6  # what a pair needs
        # Each saved image is the board at one of its poses, never moving, and
        # no pose twice: the previous capture's image is gone.
        poses = [next((pose for pose, image in enumerate(still[camera_id])
                       if np.array_equal(image, shot)), None) for shot in saved]
        assert None not in poses
        assert len(set(poses)) == len(poses)


def test_the_views_saved_by_themselves_place_the_second_camera(captured):
    _, root, _ = captured
    _, _, _, rotations, translations = files.load_camera_parameters(root, camera_ids=[0, 2])
    R, T = np.asarray(rotations[1]), np.ravel(translations[1])
    assert np.linalg.norm(T) == pytest.approx(BASELINE, abs=0.005)
    assert np.allclose(-R.T @ T, [BASELINE, 0.0, 0.0], atol=0.02)
