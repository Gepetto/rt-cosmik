"""The worn camera followed through a live run: the marker found in the images, placed, watched."""
import logging

import cv2
import numpy as np
import pytest

from rtcosmik.calibration.files import save_intrinsics
from rtcosmik.calibration.world_frame import marker_points
from rtcosmik.calibration.worn_camera import WornTracker, worn_calibration
from rtcosmik.config_loader import settings

from .test_scene_tracker import texture
from .test_worn_camera import DISTORTION, FIXED, K, MARKER_R, MARKER_T, looking, off
from .test_worn_camera import rig  # noqa: F401  (a fixture)

#: The marker on its white plate, and that plate's corners in the marker's frame (m).
PLATE = cv2.copyMakeBorder(cv2.aruco.generateImageMarker(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), settings.wand_marker_id, 480),
    120, 120, 120, 120, cv2.BORDER_CONSTANT, value=255)
AT = MARKER_T + [0.05, -0.55, 0.4]          # where the worn camera is
BLANK = np.full((720, 1280, 3), 90, np.uint8)
MAT = texture(3, 400)


def paint(image, picture, scale, shift, pose):
    """``picture``, ``scale`` times the marker's size, in the marker's plane, into ``image``."""
    world = (scale * marker_points() + shift[0]) @ MARKER_R.T + MARKER_T + shift[1]
    corners = cv2.projectPoints(world, cv2.Rodrigues(pose[:, :3])[0], pose[:, 3], K, DISTORTION)[0]
    n = len(picture)
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [n, 0], [n, n], [0, n]]),
                                    corners.reshape(4, 2).astype(np.float32))
    there = cv2.warpPerspective(np.full_like(picture, 255), H, (1280, 720)) > 127
    image[there] = cv2.warpPerspective(picture, H, (1280, 720), flags=cv2.INTER_AREA)[there, None]


def photo(pose, moved=np.zeros(3), marker=True, mats=False):
    """The image a camera at ``pose`` takes of the marker, ``moved`` (m) from its
    place, and of the ``mats`` around it."""
    image = BLANK.copy()
    for side in ((-0.24, 0.0, 0.24) if mats else ()):    # between them, bare: the marker's place
        paint(image, MAT, 1.1, (np.array([side, -0.24, 0.0]), 0.0), pose)
    if marker:
        paint(image, PLATE, 1.5, (0.0, moved), pose)
    return image


def fixed_images(moved=np.zeros(3)):
    return [photo(looking(eye, MARKER_T), moved) for eye in FIXED]


@pytest.fixture
def tracker(rig):  # noqa: F811
    return WornTracker(rig, K, DISTORTION, fs=40)


def place(tracker, images, frames=60):
    for _ in range(frames):
        tracker.view(images, None)
    return tracker


def test_once_the_marker_is_placed_each_image_of_the_worn_camera_has_its_pose(tracker):
    assert tracker.view(fixed_images(), photo(looking(AT, MARKER_T))).pose is None     # not yet
    place(tracker, fixed_images())

    for sway in np.linspace(0, 0.1, 5):
        true = looking(AT + [sway, 0.0, 0.0], MARKER_T)
        image = photo(true)
        view = tracker.view([BLANK, BLANK], image)      # hidden from the fixed cameras: it lies there
        assert view.image is image and off(view.pose, true)[0] < 1.0 and off(view.pose, true)[1] < 0.02


def test_one_fixed_camera_is_enough(rig):  # noqa: F811
    from rtcosmik.calibration import Calibration
    alone = Calibration(rig.intrinsics[:1], rig.projections[:1], rig.world_R, rig.world_T,
                        rig.distortions[:1])
    tracker = place(WornTracker(alone, K, DISTORTION, fs=40), fixed_images()[:1])

    true = looking(AT, MARKER_T)
    error = off(tracker.view(fixed_images()[:1], photo(true)).pose, true)
    assert error[0] < 2.0 and error[1] < 0.05


def test_no_pose_without_the_marker_or_the_worn_camera(tracker):
    place(tracker, fixed_images())

    assert tracker.view(fixed_images(), BLANK).pose is None
    assert tracker.view(fixed_images(), None) is None                # unplugged
    assert tracker.view([None, None], photo(looking(AT, MARKER_T))).pose is not None


def swaying(step):
    return looking(AT + [0.002 * step, 0.0, 0.0], MARKER_T)


def test_the_scene_carries_the_camera_once_the_marker_is_out_of_view(tracker):
    place(tracker, fixed_images())
    seen = [tracker.view(fixed_images(), photo(swaying(step), mats=True)) for step in range(20)]
    assert [view.by for view in seen] == ["marker"] * 20 and len(seen[-1].scene) > 50

    for step in range(20, 60):                                       # 1 s at 40 fps
        view = tracker.view(fixed_images(), photo(swaying(step), marker=False, mats=True))
        assert view.by == "scene"
        assert off(view.pose, swaying(step))[0] < 1.0 and off(view.pose, swaying(step))[1] < 0.02

    view = tracker.view(fixed_images(), BLANK)                       # nothing to follow
    assert view.pose is None and view.by is None


def test_the_hands_given_are_hidden_from_the_scene(tracker):
    place(tracker, fixed_images())
    everywhere = [np.array([[x, 100.0 + 35 * k] for k in range(21)]) for x in range(50, 1300, 60)]
    view = tracker.view(fixed_images(), photo(swaying(0), mats=True), hands=everywhere)
    assert view.by == "marker" and len(view.scene) < 20


def test_the_scene_carries_the_camera_while_a_moved_marker_is_placed_again(tracker):
    place(tracker, fixed_images())
    for step in range(20):
        tracker.view(fixed_images(), photo(swaying(step), mats=True))
    moved, placed = np.array([0.25, 0.1, 0.0]), []

    for step in range(20, 60):
        view = tracker.view(fixed_images(moved), photo(swaying(step), moved, mats=True))
        placed.append(tracker.marker is not None)
        assert off(view.pose, swaying(step))[1] < 0.02

    assert not all(placed) and placed[-1]


def test_a_marker_moved_is_placed_again(tracker, caplog):
    place(tracker, fixed_images())
    moved = np.array([0.25, 0.1, 0.0])

    with caplog.at_level(logging.INFO):
        place(tracker, fixed_images(moved))

    # The camera has not moved: the marker it sees has.
    true = looking(AT, MARKER_T)
    assert off(tracker.view(fixed_images(moved), photo(true, moved)).pose, true)[1] < 0.02
    assert "moved" in caplog.text and "placed" in caplog.text


def test_it_is_placed_without_a_fixed_camera_that_is_offline(tracker):
    place(tracker, [fixed_images()[0], None])
    assert tracker.marker is not None


def test_a_marker_being_carried_is_not_placed(tracker):
    for step in range(60):
        tracker.view(fixed_images(np.array([0.01 * step, 0.0, 0.0])), None)
    assert tracker.marker is None


def warned(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


@pytest.mark.parametrize("worn, said", [(BLANK, False), (photo(looking(AT, MARKER_T)), True)])
def test_a_marker_no_fixed_camera_sees_is_said_once(tracker, caplog, worn, said):
    for _ in range(199):
        tracker.view([BLANK, BLANK], worn)
    assert not warned(caplog)                                        # 5 s at 40 fps, not yet

    for _ in range(300):
        tracker.view([BLANK, BLANK], worn)

    message, = warned(caplog)
    assert "no fixed camera sees" in message and ("worn camera does" in message) == said


def test_the_frames_missed_count_in_how_long_it_is_waited_for(tracker, caplog):
    for _ in range(50):
        tracker.view([BLANK, BLANK], BLANK, advance=4)
    assert len(warned(caplog)) == 1


def test_a_marker_never_still_is_said_to_be_so(tracker, caplog):
    images = [fixed_images(np.array([x, 0.0, 0.0])) for x in (0.0, 0.05)]
    for step in range(200):
        tracker.view(images[step // 2 % 2], None)
    message, = warned(caplog)
    assert "still" in message


def test_nothing_is_said_of_a_marker_placed_in_time(tracker, caplog):
    place(tracker, fixed_images())
    place(tracker, [BLANK, BLANK], frames=300)                       # hidden since: it lies there
    assert not warned(caplog)


def test_the_worn_camera_has_its_own_calibration(tmp_path):
    save_intrinsics(K, DISTORTION, 0.2, 4, str(tmp_path))

    matrix, distortion = worn_calibration(str(tmp_path), 4)

    np.testing.assert_allclose(matrix, K)
    np.testing.assert_allclose(np.ravel(distortion), DISTORTION)
    with pytest.raises(FileNotFoundError, match="rtcosmik calibrate cameras --cameras 5 --no-pairs"):
        worn_calibration(str(tmp_path), 5)


def test_the_images_can_be_written_over_once_the_view_is_given(rig):  # noqa: F811
    """The live run's are in shared memory, and the next ones come while the tracker rests."""
    tracker = WornTracker(rig, K, DISTORTION, 40)
    fixed, worn = fixed_images(), photo(looking(AT, MARKER_T))
    images = [image.copy() for image in fixed]
    for _ in range(45):
        for image, new in zip(images, fixed):
            image[:] = new
        tracker.view(images, worn)
        for image in images:
            image[:] = 0
        tracker.rest()
    assert tracker.marker is not None
