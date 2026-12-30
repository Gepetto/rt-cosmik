"""The worn camera followed by the scene it sees once the marker is out of view, on rendered images."""
import cv2
import numpy as np
import pytest

from rtcosmik.calibration.scene_tracker import KEYFRAMES, SceneTracker
from rtcosmik.calibration.worn_camera import Marker

from .test_worn_camera import DISTORTION, looking, off

SIZE = (640, 360)
K = np.array([[430.0, 0.0, 320.0], [0.0, 430.0, 180.0], [0.0, 0.0, 1.0]])
TABLE = 0.8                                             # its height (m)
WORK = np.array([0.3, -0.2, TABLE])                     # where the person looks
MARKER = Marker(np.eye(3), WORK + [0.1, 0.1, 0.0], 0.1)


def texture(seed, size):
    """A mat: blobs of several sizes, ``size`` pixels a side."""
    rng = np.random.default_rng(seed)
    image = sum(cv2.resize(rng.normal(size=(size // n, size // n)).astype(np.float32), (size, size),
                           interpolation=cv2.INTER_CUBIC) for n in (6, 14, 40))
    return np.clip(128 + 45 * image, 0, 255).astype(np.uint8)


GREY = 110                                              # the rest of the scene, plain
MAT, BOOK = texture(0, 1000), texture(1, 300)


def paint(image, picture, centre, side, pose):
    """``picture``, ``side`` m wide, lying at ``centre``, into the ideal pinhole's ``image``."""
    half = side / 2
    corners = centre + np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
    seen = (corners @ pose[:, :3].T + pose[:, 3]) @ K.T
    n = picture.shape[0]
    H = cv2.getPerspectiveTransform(np.float32([[0, 0], [n, 0], [n, n], [0, n]]),
                                    np.float32(seen[:, :2] / seen[:, 2:]))
    there = cv2.warpPerspective(np.full_like(picture, 255), H, SIZE)
    image[there > 127] = cv2.warpPerspective(picture, H, SIZE, flags=cv2.INTER_AREA)[there > 127]


def photo(pose, mat=MAT, book=None, floor=None, distortion=None):
    """What the camera sees: a mat on the table, None without, and something at ``book``;
    with a ``floor`` around it, a table half as wide."""
    image = np.full(SIZE[::-1], GREY, np.uint8)
    if floor is not None:
        paint(image, floor, WORK * [1, 1, 0], 3.0, pose)
    if mat is not None:
        paint(image, mat, WORK, 0.9 if floor is None else 0.45, pose)
    if book is not None:
        paint(image, BOOK, np.asarray(book), 0.22, pose)
    if distortion is not None:                          # through the lens: where each pixel's ray lands
        grid = np.stack(np.meshgrid(*map(np.arange, SIZE)), -1).reshape(-1, 1, 2).astype(np.float32)
        ideal = cv2.undistortPoints(grid, K, distortion, P=K).reshape(*SIZE[::-1], 2)
        image = cv2.remap(image, ideal.astype(np.float32), None, cv2.INTER_LINEAR)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def head(t):
    """The pose of a head that looks around, ``t`` seconds in: some 15 deg/s."""
    eye = WORK + [0.08 * np.sin(1.1 * t), -0.45 + 0.05 * np.sin(0.7 * t), 0.5 + 0.04 * np.sin(1.7 * t)]
    return looking(eye, WORK + [0.13 * np.sin(0.9 * t), 0.08 * np.sin(1.3 * t), 0.0])


def tracker(distortion=None):
    return SceneTracker(K, distortion, SIZE, fs=30)


def follow(scene, times, marker=False, **view):
    """The poses given over ``times``, with the marker's or without it."""
    return [scene.pose(scene.look(photo(head(t), **view)), marker_pose=head(t) if marker else None, marker=MARKER)
            for t in times]


START, AFTER = np.arange(0, 1.5, 1 / 30), np.arange(1.5, 6.5, 1 / 30)


@pytest.mark.parametrize("distortion", [None, DISTORTION])
def test_the_camera_is_followed_after_the_marker_is_gone(distortion):
    scene = tracker(distortion)
    follow(scene, START, marker=True, distortion=distortion)

    errors = [off(pose, head(t)) for t, pose in
              zip(AFTER, follow(scene, AFTER, distortion=distortion))]

    assert np.max(errors, axis=0)[0] < 1.0 and np.max(errors, axis=0)[1] < 0.01


def test_the_floor_around_a_small_table_is_not_taken_for_its_top():
    scene, floor = tracker(), texture(2, 2000)
    follow(scene, START, marker=True, floor=floor)

    errors = [off(pose, head(t)) for t, pose in zip(AFTER, follow(scene, AFTER, floor=floor))]

    assert np.max(errors, axis=0)[1] < 0.03
    assert np.percentile(scene.points[:, 2], 10) < 0.4      # points of the floor, down there


def test_nothing_is_known_before_the_marker():
    assert follow(tracker(), START[:5]) == [None] * 5


def test_a_bare_table_gives_no_pose_rather_than_a_wrong_one():
    scene = tracker()
    follow(scene, START, marker=True, mat=None)
    assert follow(scene, AFTER[:10], mat=None) == [None] * 10


def test_something_moved_does_not_carry_the_camera_away():
    scene = tracker()
    at = WORK + [-0.1, 0.05, 0.03]
    follow(scene, START, marker=True, book=at)

    for t in AFTER:                                     # pushed 20 cm aside, then left there
        push = 0.2 * np.clip(t - 2.5, 0, 1)
        pose = scene.pose(scene.look(photo(head(t), book=at + [push, 0, 0])), marker=MARKER)
        assert off(pose, head(t))[0] < 1.5 and off(pose, head(t))[1] < 0.02


def test_the_map_grows_after_the_pose_is_given():
    """Growing takes longer than a pose, which is waited for; it changes nothing to do it
    at once or when the next image comes."""
    at_once, later = tracker(), tracker()
    for scene in (at_once, later):
        follow(scene, START[:1], marker=True)
    assert not len(later.points)
    at_once.grow()
    assert len(at_once.points)

    for t in AFTER[:20]:
        poses = [follow(scene, [t], marker=t < AFTER[5])[0] for scene in (at_once, later)]
        at_once.grow()
        np.testing.assert_array_equal(*poses)


def test_the_hands_are_hidden():
    """What moves with the hand is no scene, over the hand and up the arm."""
    scene = tracker()
    hand = np.array([[200.0, 200.0]] * 21)
    hand[0], hand[9] = [200, 260], [200, 200]           # the wrist, the middle finger's knuckle
    hand[5], hand[17] = [180, 205], [220, 205]
    hidden = scene.hidden([hand])

    assert hidden[230, 200] and hidden[340, 200]        # the palm, the arm
    assert not hidden[100, 200] and not hidden[230, 500]


def test_a_covered_lens_is_found_again():
    scene = tracker()
    follow(scene, START, marker=True)
    dark = np.zeros((*SIZE[::-1], 3), np.uint8)
    assert [scene.pose(scene.look(dark), marker=MARKER) for _ in range(5)] == [None] * 5

    poses = follow(scene, AFTER[60:75])                 # 2 s later, elsewhere

    assert poses[-1] is not None and off(poses[-1], head(AFTER[74]))[1] < 0.01


def test_the_frames_missed_let_the_camera_go_farther():
    scene = tracker()
    follow(scene, START, marker=True)
    for t in AFTER[::6]:
        pose = scene.pose(scene.look(photo(head(t))), marker=MARKER, advance=6)
        assert off(pose, head(t))[0] < 1.0


def test_the_marker_brings_a_wrong_map_back():
    """Its frame and its scale are the marker's, each time it is seen."""
    scene = tracker()
    away = np.c_[np.zeros((3, 3)), [0.03, 0.0, 0.0]]
    for t in START:                                     # a first placing 3 cm off
        scene.pose(scene.look(photo(head(t))), marker_pose=head(t) + away, marker=MARKER)
    follow(scene, AFTER[:60], marker=True)
    error = off(follow(scene, AFTER[60:75])[-1], head(AFTER[74]))
    assert error[1] < 0.015


def test_one_wrong_sight_of_the_marker_changes_nothing():
    """A finger on its edge, or the marker being pushed: the scene knows better."""
    scene = tracker()
    follow(scene, START, marker=True)
    wrong = head(AFTER[0]) + np.c_[np.zeros((3, 3)), [0.06, 0.0, 0.0]]

    poses = [scene.pose(scene.look(photo(head(AFTER[0]))), marker_pose=wrong, marker=MARKER)]
    poses += follow(scene, AFTER[1:30])

    assert max(off(pose, head(t))[1] for pose, t in zip(poses, AFTER)) < 0.01


def test_a_long_run_keeps_a_map_of_one_size():
    scene = tracker()
    follow(scene, START, marker=True)
    sizes = []
    for step in range(KEYFRAMES * 3):                   # far apart in time: a keyframe each
        t = 1.5 + step * 0.35
        scene.pose(scene.look(photo(head(t))), marker_pose=head(t), marker=MARKER, advance=60)
        sizes.append(len(scene.points))
    assert scene.keyframes <= KEYFRAMES
    assert sizes[-1] < 1.2 * sizes[KEYFRAMES]
