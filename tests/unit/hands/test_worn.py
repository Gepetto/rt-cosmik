"""The hands with a camera the person wears beside the fixed ones."""
import numpy as np
import pytest

from rtcosmik.calibration.worn_camera import WornView
from rtcosmik.hands.placement import BodyPlacement
from rtcosmik.hands.stream import HandStream

from .test_placement import DEPTH, FS, _true_body
from .test_stream import (BODY, K, LEFT, RIGHT, FakeFAH, _body, _fah_hand, _left_hand, _pixels,
                          _rig, _right_hand, _turned)

LENS = np.array([0.05, -0.08, 0.001, -0.001, 0.02])
#: The image of the worn camera, as FakeFAH names images: the camera after the rig's two.
WORN = 2


def _pose(sway=0.0):
    """World to a camera at the head, 55 cm from the hands, looking at them."""
    at = (RIGHT + LEFT) / 2
    eye = at + np.array([0.45, 0.10 * np.sin(sway), -0.30 + 0.10 * np.cos(sway)])
    z = (at - eye) / np.linalg.norm(at - eye)
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return np.c_[R, -R @ eye]


def _frame(rig, pose, cameras=(0, 1), flip=False):
    """What FAH finds in the fixed ``cameras`` and in the worn one, at ``pose``."""
    hands = [(_right_hand(), True), (_left_hand(), False)]
    more = rig.with_camera(K, LENS, pose)
    return [[_fah_hand(more, c, joints, right != (flip and c == WORN)) for joints, right in hands]
            if c in (*cameras, WORN) else [] for c in range(3)]


def _view(pose):
    return WornView(WORN, K, LENS, pose)


def _off(points):
    return np.linalg.norm(points - np.vstack([_right_hand(), _left_hand()]), axis=1).max()


def test_one_fixed_camera_and_a_moving_worn_one_put_the_body_and_the_hands_in_place():
    rig = _rig()
    _, views = _body(rig, cameras=(0,))
    beside = _true_body(rig) + 0.10 * DEPTH
    fah = FakeFAH(None)
    stream = HandStream(rig, BODY, fah, BodyPlacement(rig, BODY, FS), fs=FS)
    alone = HandStream(rig, BODY, fah, BodyPlacement(rig, BODY, FS), fs=FS)

    for k in range(FS):
        pose = _pose(sway=k / 5)
        fah.hands = _frame(rig, pose, cameras=(0,))
        with_it = stream([0, 1], views, beside, offline=(1,), worn=_view(pose))
        without = alone([0, 1], views, beside, offline=(1,))

    # A hand's wrist is put at the depth of the body's two landmarks, 2 cm beside it.
    assert with_it.views.tolist() == [2, 2] and _off(with_it.points) < 0.020
    assert (with_it.err_px < 12).all()
    assert without.views.tolist() == [1, 1] and _off(without.points) > 0.08


def test_the_hands_found_in_the_worn_image_are_given_back():
    """All of them, the person's or not: they hide the scene."""
    rig = _rig()
    world, views = _body(rig)
    found = _frame(rig, _pose())
    stream = HandStream(rig, BODY, FakeFAH(found), BodyPlacement(rig, BODY, FS))

    hands = stream([0, 1], views, world, worn=_view(_pose()))
    np.testing.assert_array_equal(hands.in_worn, [hand["joints2d"] for hand in found[WORN]])
    assert len(stream([0, 1], views, world).in_worn) == 0


@pytest.mark.parametrize("found", [_pose(), None])
def test_the_camera_is_located_while_the_hands_are_sought_in_its_image(found):
    rig = _rig()
    world, views = _body(rig)
    fah = FakeFAH(_frame(rig, _pose()))
    stream = HandStream(rig, BODY, fah, BodyPlacement(rig, BODY, FS))

    def locate():
        assert fah.calls == [0, 1, WORN]                  # everything the GPU does is done
        return _view(found)

    hands = stream([0, 1], views, world, worn=_view(None), locate=locate)

    assert hands.views.tolist() == ([2, 2] if found is None else [3, 3])
    assert len(hands.in_worn) == 2                         # lost or not, they hide the scene


@pytest.mark.parametrize("worn", [None, _view(None)])
def test_without_its_pose_the_worn_camera_is_not_there(worn):
    rig = _rig()
    world, views = _body(rig)
    fah = FakeFAH(_frame(rig, _pose()))
    stream = HandStream(rig, BODY, fah, BodyPlacement(rig, BODY, FS))
    stream([0, 1], views, world, worn=_view(_pose()))       # it was a frame ago
    fah.calls.clear()
    hands = stream([0, 1], views, world, worn=worn)

    assert fah.calls == [0, 1] and hands.views.tolist() == [2, 2]


def test_the_worn_cameras_hands_are_looked_for_by_the_detector():
    # From the head a forearm is seen from its end: it does not tell the hand's box.
    rig = _rig()
    world, views = _body(rig)
    fah = FakeFAH(_frame(rig, _pose()))

    HandStream(rig, BODY, fah)([0, 1], views, world, worn=_view(_pose()))

    assert fah.arms[WORN] is None and None not in fah.arms[:WORN]


def test_the_worn_cameras_hands_go_to_the_side_of_the_body_they_are_at():
    rig, pose = _rig(), _pose()
    world, views = _body(rig)
    fah = FakeFAH(_frame(rig, pose, flip=True))     # FAH takes each for the other one

    seen = []
    HandStream(rig, BODY, fah, placement=lambda hands, points, advance, calibration:
               seen.extend(hands) or np.zeros_like(points))([0, 1], views, world, worn=_view(pose))

    more = rig.with_camera(K, LENS, pose)
    for side, hand in ((0, _right_hand()), (1, _left_hand())):
        np.testing.assert_allclose(seen[WORN][side]["joints2d"], _pixels(more, WORN, hand), atol=1e-6)


def test_a_wrist_behind_the_worn_camera_gets_no_hand():
    # Looking back at the elbows: what it sees, its lens would put the wrists there too.
    rig = _rig()
    world, views = _body(rig)
    pose = _pose()
    away = np.diag([-1.0, 1.0, -1.0]) @ pose
    fah = FakeFAH(_frame(rig, pose))

    hands = HandStream(rig, BODY, fah)([0, 1], views, world, worn=_view(away))

    assert hands.views.tolist() == [2, 2] and _off(hands.points) < 0.03


def test_a_hand_found_on_one_side_helps_find_the_other_ones():
    # A body one camera places 40 cm off: its wrists land too far from the hands
    # in the worn camera's image, 50 cm from them, for these to be the person's.
    rig, pose = _rig(), _pose()
    world, views = _body(rig, cameras=(0,))
    beside = 0.40 * pose[0, :3]
    seen = []

    def right_side_only(hands, points, advance, calibration):
        seen.append(sorted(hands[WORN]))
        shift = np.tile(-beside / 2, (len(points), 1))
        for name, share in (("RWRI", 1.0), ("RMWRI", 1.0), ("LWRI", 0.0), ("LMWRI", 0.0)):
            shift[BODY.index(name)] = -beside * share
        return shift

    stream = HandStream(rig, BODY, FakeFAH(_frame(rig, pose, cameras=())), right_side_only)
    for _ in range(2):
        stream([0, 1], views, world + beside, offline=(1,), worn=_view(pose))

    assert 1 not in seen[0] and seen[1] == [0, 1]


def test_the_camera_that_sees_the_hand_large_tells_its_direction():
    # The fixed camera, 3 m away, draws the hand turned 20 deg; the worn one, 55 cm away, does not.
    rig, pose = _rig(), _pose()
    world, views = _body(rig, cameras=(0,))
    fah = FakeFAH(_frame(rig, pose, cameras=(0,)))
    fah.hands[0][0] = _turned(fah.hands[0][0], 20.0)
    stream = HandStream(rig, BODY, fah, BodyPlacement(rig, BODY, FS), fs=FS)

    for _ in range(FS):
        hands = stream([0, 1], views, world, offline=(1,), worn=_view(pose))

    seen = _pixels(rig.with_camera(K, LENS, pose), WORN, hands.points[:21])
    assert np.linalg.norm(seen - fah.hands[WORN][0]["joints2d"], axis=1).mean() < 15       # of 200 px


def test_hands_only_the_worn_camera_sees_are_the_persons_where_it_sees_them():
    # The person's back to the only fixed camera, which puts the body 25 cm too near the worn one.
    rig, pose = _rig(), _pose()
    _, views = _body(rig, cameras=(0,))
    beside = _true_body(rig) - 0.25 * pose[2, :3]
    fah = FakeFAH(_frame(rig, pose, cameras=()))
    stream = HandStream(rig, BODY, fah, BodyPlacement(rig, BODY, FS), fs=FS)

    for _ in range(FS):
        hands = stream([0, 1], views, beside, offline=(1,), worn=_view(pose))

    assert hands.views.tolist() == [1, 1] and _off(hands.points) < 0.03


def test_a_hand_beyond_the_persons_is_someone_elses_though_their_images_touch():
    rig, pose = _rig(), _pose()
    world, views = _body(rig)
    fah = FakeFAH(_frame(rig, pose, cameras=()))
    away = 0.6 * pose[2, :3]                                  # along the worn camera's axis
    fah.hands[WORN] = [_fah_hand(rig.with_camera(K, LENS, pose), WORN, _right_hand() + away)]

    hands = HandStream(rig, BODY, fah)([0, 1], views, world, worn=_view(pose))

    assert hands.views.tolist() == [0, 0]


def test_a_touch_is_told_from_the_worn_cameras_image_only():
    rig, pose = _rig(), _pose()
    world, views = _body(rig)
    found = _frame(rig, pose)
    for hands in found:                                  # both hands' thumbs on their index
        for hand in hands:
            for key in ("joints3d", "joints2d"):
                hand[key] = np.array(hand[key], dtype=float)
                hand[key][1:5] += np.arange(1, 5)[:, None] / 4 * (hand[key][8] - hand[key][4])
    stream = HandStream(rig, BODY, FakeFAH(found), fs=FS)
    for _ in range(FS // 2):
        fixed = stream([0, 1], views, world)
    assert fixed.touches == ((None, 0.0), (None, 0.0))
    for _ in range(FS // 2):
        worn = stream([0, 1], views, world, worn=_view(pose))
    assert worn.touches == ((0, 1.0), (0, 1.0))
