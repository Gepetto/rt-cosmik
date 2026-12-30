"""The body moved onto the hands the cameras see (rtcosmik.hands.placement)."""
import cv2
import numpy as np
import pytest

from rtcosmik.calibration import Calibration
from rtcosmik.hands.placement import WRIST_LANDMARKS, BodyPlacement, surface_shift
from rtcosmik.hands.stream import HandStream
from rtcosmik.human_model.hand_chain import _palm_frame

from .test_stream import (BODY, K, LEFT, QUARTER, RIGHT, FakeFAH, _body, _fah_hand, _left_hand,
                          _rig, _right_hand)

FS = 40
DEPTH = QUARTER @ [0.0, 0.0, 1.0]          # the reference camera's axis, in the world
SIDEWAYS = QUARTER @ [1.0, 0.0, 0.0]


def _close_rig(degrees):
    """Two cameras ``degrees`` apart, seen from the person 3 m ahead."""
    turn = cv2.Rodrigues(np.array([0.0, np.radians(degrees), 0.0]))[0]
    ahead = np.array([0.0, 0.0, 3.0])
    return Calibration(intrinsics=[K, K], world_R=QUARTER, world_T=np.array([0.3, -0.2, 1.0]),
                       projections=np.asarray([np.hstack([np.eye(3), np.zeros((3, 1))]),
                                               np.hstack([turn, (ahead - turn @ ahead)[:, None]])]),
                       distortions=[np.zeros(5)] * 2)


def _seen(calibration, right=True, left=True):
    """Each camera's hands, as the stream gives them, the ones asked for."""
    hands = {side: joints for side, joints, wanted in ((0, _right_hand(), right), (1, _left_hand(), left))
             if wanted}
    return [{side: _fah_hand(calibration, c, joints, side == 0) for side, joints in hands.items()}
            for c in range(2)]


def _true_body(calibration):
    """The person's landmarks, the wrists' where they are on a hand such as
    this one: beside the hand's own wrist, not on it."""
    world, _ = _body(calibration)
    for wrist, hand, rows in ((RIGHT, _right_hand(), (1, 2)), (LEFT, _left_hand(), (3, 4))):
        mirror = np.diag([1.0, 1.0, 1.0 if wrist is RIGHT else -1.0])
        palm = (hand - hand[0]) @ mirror
        world[list(rows)] += mirror @ _palm_frame(palm[5], palm[9], palm[17]) @ mirror @ WRIST_LANDMARKS
    return world


def _settle(placement, seen, body, frames=FS):
    for _ in range(frames):
        shift = placement(seen, body)
    return shift


def test_a_body_beside_its_hands_is_moved_onto_them():
    calibration = _rig()
    truth, error = _true_body(calibration), 0.10 * DEPTH + 0.03 * SIDEWAYS

    shift = _settle(BodyPlacement(calibration, BODY, FS), _seen(calibration), truth + error)

    np.testing.assert_allclose(shift, np.tile(-error, (len(BODY), 1)), atol=0.010)


def test_a_body_on_its_hands_stays():
    calibration = _rig((0.1, -0.05, 0.0, 0.0, 0.0))

    shift = _settle(BodyPlacement(calibration, BODY, FS), _seen(calibration), _true_body(calibration))

    np.testing.assert_allclose(shift, 0.0, atol=1e-6)


def test_the_body_goes_with_both_hands_and_each_arm_with_its_own():
    # The left hand is not seen: its side has nothing to correct.
    calibration = _rig()
    body = _true_body(calibration) + 0.10 * SIDEWAYS

    shift = _settle(BodyPlacement(calibration, BODY, FS), _seen(calibration, left=False), body)

    moved = -shift @ SIDEWAYS / 0.10
    share = dict(zip(BODY, moved / moved[BODY.index("RWRI")]))
    assert moved[BODY.index("RWRI")] == pytest.approx(1.0, abs=0.02)
    assert share == pytest.approx({
        "C7": 0.5, "RELB": 0.75, "RMELB": 0.75, "LELB": 0.25, "LMELB": 0.25,
        **dict.fromkeys(("RWRI", "RMWRI", "RTHU", "RMID", "RPIN"), 1.0),
        **dict.fromkeys(("LWRI", "LMWRI", "LTHU", "LMID", "LPIN"), 0.0)})


def test_close_cameras_correct_sideways_and_hardly_in_depth():
    # Two cameras 2 deg apart see where a hand is in the image, not how far:
    # a pixel is 13 cm there. No angle at which it all stops.
    calibration = _close_rig(2.0)
    truth = _true_body(calibration)

    sideways = BodyPlacement(calibration, BODY, FS)(_seen(calibration), truth + 0.05 * SIDEWAYS)
    depth = BodyPlacement(calibration, BODY, FS)(_seen(calibration), truth + 0.05 * DEPTH)

    assert -sideways[1] @ SIDEWAYS > 0.9 * 0.05
    assert 0.0 < -depth[1] @ DEPTH < 0.2 * 0.05


def test_a_hand_the_views_draw_turned_from_one_another_hardly_moves_the_body():
    # A lab recording: the right hand behind the robot in one camera, where FAH
    # drew one all the same, on the robot, 73 deg from the other camera's. Its
    # wrist sent the body 18 cm away.
    calibration = _rig()
    body = _true_body(calibration)
    fooled, turned = _seen(calibration, left=False), _seen(calibration, left=False)
    for seen in (fooled, turned):
        seen[1][0]["joints2d"] = seen[1][0]["joints2d"] + [25.0, 0.0]
    joints = turned[1][0]["joints3d"]
    turn = cv2.Rodrigues(np.radians(73.0) * np.array([0.6, 0.8, 0.0]))[0]
    turned[1][0]["joints3d"] = joints[0] + (joints - joints[0]) @ turn.T

    far = _settle(BodyPlacement(calibration, BODY, FS), fooled, body, frames=3)
    near = _settle(BodyPlacement(calibration, BODY, FS), turned, body, frames=3)

    assert np.linalg.norm(far[1]) > 0.10
    assert np.linalg.norm(near[1]) < 0.3 * np.linalg.norm(far[1])


def test_a_hand_only_one_view_sees_moves_nothing():
    calibration = _rig()
    seen = [_seen(calibration)[0], {}]

    shift = _settle(BodyPlacement(calibration, BODY, FS), seen, _true_body(calibration) + 0.1 * DEPTH)

    np.testing.assert_array_equal(shift, 0.0)


def test_a_body_whose_hands_are_hidden_goes_back_slowly():
    calibration = _rig()
    body = _true_body(calibration) + 0.10 * DEPTH
    every, thirds = (BodyPlacement(calibration, BODY, FS) for _ in range(2))
    last = [_settle(placement, _seen(calibration), body) for placement in (every, thirds)][0]

    hidden = [every([{}, {}], body) for _ in range(3 * FS)]
    behind = [thirds([{}, {}], body, advance=3) for _ in range(FS)]

    # No step, a third of the way left after 3 s, however many frames were processed.
    assert np.linalg.norm(hidden[0][0] - last[0]) < 0.001
    np.testing.assert_allclose(hidden[-1], last * np.exp(-1.0), atol=1e-9)
    np.testing.assert_allclose(behind[-1], hidden[-1], atol=1e-9)


def test_the_stream_places_the_hands_at_the_moved_body():
    calibration = _rig()
    truth = _true_body(calibration)
    _, views = _body(calibration)
    seen = _seen(calibration)
    stream = HandStream(calibration, BODY, FakeFAH([list(hands.values()) for hands in seen]),
                        placement=BodyPlacement(calibration, BODY, FS))

    for _ in range(FS):
        hands = stream([0, 1], views, truth + 0.10 * DEPTH)
    without = HandStream(calibration, BODY, stream.estimator)([0, 1], views, truth + hands.shift
                                                              + 0.10 * DEPTH)

    np.testing.assert_allclose(hands.shift, np.tile(-0.10 * DEPTH, (len(BODY), 1)), atol=0.010)
    np.testing.assert_allclose(hands.points, without.points, atol=1e-9)
    assert without.shift is None


def test_the_persons_surface_moves_with_the_landmarks_of_its_segment():
    # As BodyPlacement moves them: the right side by 4, the left by none.
    shift = np.zeros((len(BODY), 3))
    for row, name in enumerate(BODY):
        shift[row, 0] = {"C7": 2.0, "RELB": 3.0, "RMELB": 3.0, "LELB": 1.0, "LMELB": 1.0}.get(
            name, 4.0 if name[0] == "R" else 0.0)
    names = ["right_hand", "right_lowerarm", "right_upperarm", "left_hand", "head"]

    moved = surface_shift(shift, BODY, names)

    np.testing.assert_allclose(moved[:, 0], [4.0, 3.5, 2.5, 0.0, 2.0])
    np.testing.assert_array_equal(moved[:, 1:], 0.0)
