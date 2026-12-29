"""The hand stream: FAH's hands in each view, as the tracked person's hands in the world."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from rtcosmik.calibration import Calibration
from rtcosmik.front_end import Views
from rtcosmik.hands.stream import HAND_MARKERS, HandFilter, Hands, HandStream

K = np.array([[700.0, 0.0, 640.0], [0.0, 700.0, 360.0], [0.0, 0.0, 1.0]])
QUARTER = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
BODY = ["C7", "RWRI", "RMWRI", "LWRI", "LMWRI", "RTHU", "RMID", "RPIN", "LTHU", "LMID", "LPIN",
        "RELB", "RMELB", "LELB", "LMELB"]

# A right-hand-like set of 21 joints around its wrist (OpenPose order), in metres:
# five rays from the wrist, four joints each, 9-19 cm long.
RAYS = np.array([[0.035, -0.03, 0.0], [0.02, -0.09, 0.0], [0.0, -0.095, 0.0],
                 [-0.018, -0.09, 0.0], [-0.034, -0.08, 0.0]])
SHAPE = np.vstack([np.zeros(3)] + [ray * (0.6 + 0.4 * k) for ray in RAYS for k in range(4)])


def _rig(distortion=(0.0, 0.0, 0.0, 0.0, 0.0)):
    """Two cameras 0.8 m apart, the second turned 15 deg towards the first's axis
    3 m ahead, and a world frame that is neither."""
    turn = cv2.Rodrigues(np.array([0.0, np.radians(15.0), 0.0]))[0]
    projections = [np.hstack([np.eye(3), np.zeros((3, 1))]),
                   np.hstack([turn, [[-0.8], [0.0], [0.1]]])]
    return Calibration(intrinsics=[K, K], projections=np.asarray(projections),
                       world_R=QUARTER, world_T=np.array([0.3, -0.2, 1.0]),
                       distortions=[np.array(distortion)] * 2)


def _in_camera(calibration, camera, world):
    reference = (np.asarray(world) - calibration.world_T) @ calibration.world_R
    P = calibration.projections[camera]
    return reference @ P[:, :3].T + P[:, 3]


def _pixels(calibration, camera, world, lens=True):
    """Where ``world`` points land in ``camera``'s image: through its lens, as
    an image detector sees them, or on the ideal pinhole, as NLF gives them."""
    points = _in_camera(calibration, camera, world)
    distortion = calibration.distortions[camera] if lens else np.zeros(5)
    pixels, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), K, distortion)
    return pixels[:, 0, :]


def _body(calibration, cameras=(0, 1)):
    """A person 3 m in front of the rig with the right wrist at RIGHT, the left
    at LEFT, the hands beyond them, the elbows 27 cm from them: their world
    landmarks (BODY), and the views that saw them."""
    elbows = [RIGHT + FOREARM, LEFT + FOREARM]
    world = np.array([[0.3, -0.7, 3.6], RIGHT + [0.0, 0.02, 0.0], RIGHT - [0.0, 0.02, 0.0],
                      LEFT + [0.0, 0.02, 0.0], LEFT - [0.0, 0.02, 0.0],
                      *(wrist - FOREARM * k for wrist in (RIGHT, LEFT) for k in (0.3, 0.6, 0.5)),
                      elbows[0] + [0.0, 0.03, 0.0], elbows[0] - [0.0, 0.03, 0.0],
                      elbows[1] + [0.0, 0.03, 0.0], elbows[1] - [0.0, 0.03, 0.0]])
    keypoints = [_pixels(calibration, c, world, lens=False) if c in cameras else None
                 for c in range(calibration.num_cameras)]
    poses = [_in_camera(calibration, c, world) if c in cameras else None
             for c in range(calibration.num_cameras)]
    return world, Views(keypoints, poses, None, list(cameras))


def _direction_to_camera(calibration, camera, world):
    """The unit vector from the ``world`` point to the camera's centre."""
    P = calibration.projections[camera]
    centre = -P[:, :3].T @ P[:, 3] @ calibration.world_R.T + calibration.world_T
    return (centre - world) / np.linalg.norm(centre - world)


def _fah_hand(calibration, camera, world, is_right=True, score=0.9):
    """FAH's output for a hand whose joints are at ``world``."""
    joints2d = _pixels(calibration, camera, world)
    low, high = joints2d.min(axis=0), joints2d.max(axis=0)
    return {"is_right": is_right, "score": score, "bbox": np.concatenate([low, high]),
            "joints2d": joints2d, "joints3d": _in_camera(calibration, camera, world)}


class FakeFAH:
    """FAH's place: frame i (here just the camera index) gives hands[i]."""

    def __init__(self, hands):
        self.hands, self.calls, self.arms = hands, [], []

    def __call__(self, image, K, arms):
        self.calls.append(image)
        self.arms.append(arms)
        return self.hands[image]


# The wrists' midpoints in the world, whose z is the reference camera's depth
# axis 1 m behind it: the person is about 3 m in front of the rig.
RIGHT = np.array([0.2, -0.4, 4.0])
LEFT = np.array([0.2, -1.0, 4.0])
FOREARM = np.array([0.25, 0.0, 0.1])     # from the wrist to the elbow


def _right_hand():
    return RIGHT + SHAPE


def test_a_hand_two_views_see_is_placed_in_the_world():
    calibration = _rig()
    world, views = _body(calibration)
    hand = _right_hand()
    fah = FakeFAH([[_fah_hand(calibration, c, hand)] for c in range(2)])

    hands = HandStream(calibration, BODY, fah)([0, 1], views, world)

    right = hands.points[:21]
    np.testing.assert_allclose(right, hand, atol=1e-6)
    assert hands.views.tolist() == [2, 0]
    assert hands.err_px[0] < 1e-3
    assert np.isnan(hands.points[21:]).all() and np.isnan(hands.err_px[1])
    assert len(HAND_MARKERS) == 42 and HAND_MARKERS[0] == "RHAND_WRIST"


def _left_hand():
    return LEFT + SHAPE * [-1.0, 1.0, 1.0]


def _mirror_image(hand):
    """The other reading of the same image FAH may give: the hand's joints, each
    on its ray from the camera, their depths reflected about the wrist's, as the
    other side's hand (a right hand facing the camera looks like a left hand
    facing away)."""
    joints = np.asarray(hand["joints3d"], dtype=float)
    depth = 2 * joints[0, 2] - joints[:, 2]
    return dict(hand, is_right=not hand["is_right"],
                joints3d=np.c_[joints[:, :2] / joints[:, 2:] * depth[:, None], depth])


def test_a_hand_fah_takes_for_the_other_one_is_read_as_the_hand_of_the_wrist_it_is_at():
    # Camera 1's FAH takes each hand for the other one, and gives its mirror
    # image: the body's wrist tells which hand it is, and so how to read it.
    calibration = _rig()
    world, views = _body(calibration)
    right, left = _right_hand(), _left_hand()
    fah = FakeFAH([[_fah_hand(calibration, 0, right, True), _fah_hand(calibration, 0, left, False)],
                   [_mirror_image(_fah_hand(calibration, 1, right, True)),
                    _mirror_image(_fah_hand(calibration, 1, left, False))]])

    hands = HandStream(calibration, BODY, fah)([0, 1], views, world)

    np.testing.assert_allclose(hands.points[:21], right, atol=1e-6)
    np.testing.assert_allclose(hands.points[21:], left, atol=1e-6)
    assert hands.views.tolist() == [2, 2]


def test_a_hand_far_from_the_persons_wrists_is_someone_elses():
    calibration = _rig()
    world, views = _body(calibration)
    stranger = RIGHT + [1.0, 0.0, 0.0] + SHAPE
    fah = FakeFAH([[_fah_hand(calibration, c, stranger, True, score=0.99)] for c in range(2)])

    hands = HandStream(calibration, BODY, fah)([0, 1], views, world)

    assert hands.views.tolist() == [0, 0]
    assert np.isnan(hands.points).all()


def test_a_view_that_did_not_see_the_person_gives_no_hand():
    calibration = _rig()
    world, views = _body(calibration, cameras=(0,))
    fah = FakeFAH([[_fah_hand(calibration, c, _right_hand())] for c in range(2)])

    hands = HandStream(calibration, BODY, fah)([0, 1], views, world)

    assert hands.views.tolist() == [1, 0]


def test_a_frame_set_without_images_gives_no_hand_and_says_so_once(caplog):
    # Landmarks replayed from files come without images: no camera sees a hand.
    calibration = _rig()
    world, views = _body(calibration)
    fah = FakeFAH([[_fah_hand(calibration, c, _right_hand())] for c in range(2)])
    stream = HandStream(calibration, BODY, fah)

    with caplog.at_level("WARNING", logger="rtcosmik.hands.stream"):
        results = [stream(None, views, world) for _ in range(2)]

    for hands in results:
        assert hands.views.tolist() == [0, 0]
        assert np.isnan(hands.points).all() and np.isnan(hands.err_px).all()
    assert fah.calls == []
    assert [r.getMessage() for r in caplog.records] == [
        "[HANDS] the frames come without images: no hands are estimated"]


def test_a_hand_one_view_sees_keeps_its_shape_at_the_body_wrist():
    calibration = _rig()
    world, views = _body(calibration)
    seen = _fah_hand(calibration, 1, _right_hand())
    # FAH's own 3D, too close to the camera by 18 % and so too small by as much.
    seen["joints3d"] = 0.82 * seen["joints3d"]
    fah = FakeFAH([[], [seen]])

    hands = HandStream(calibration, BODY, fah)([0, 1], views, world)

    # The wrist where FAH saw it, here the body's (the midpoint of RWRI and
    # RMWRI), the fingers as FAH shaped them, turned from camera 1 into the world.
    np.testing.assert_allclose(hands.points[:21], RIGHT + 0.82 * SHAPE, atol=1e-9)
    assert hands.views.tolist() == [1, 0] and np.isnan(hands.err_px).all()


def _length(hand):
    """From the wrist to the middle finger's tip, joint after joint."""
    return np.linalg.norm(np.diff(hand[[0, 9, 10, 11, 12]], axis=0), axis=1).sum()


@pytest.mark.parametrize("length", [0.15, 0.19])
def test_hands_drawn_too_small_are_given_the_persons_size(length):
    # FAH takes a small, distant hand for a smaller one, by a fifth or so, and
    # not the same in every view: only the size changes, about the wrist.
    calibration = _rig()
    world, views = _body(calibration)
    right, left = _right_hand(), _left_hand()
    seen = [[_fah_hand(calibration, c, right, True), _fah_hand(calibration, c, left, False)] for c in range(2)]
    for c, size in enumerate((0.82, 0.7)):
        for hand in seen[c]:
            hand["joints3d"] = size * hand["joints3d"]
    stream = HandStream(calibration, BODY, FakeFAH(seen), length=length)

    for _ in range(3):                                   # nor does it drift with the frames
        hands = stream([0, 1], views, world)
        for points, truth, wrist in ((hands.points[:21], right, RIGHT), (hands.points[21:], left, LEFT)):
            assert _length(points) == pytest.approx(length)
            np.testing.assert_allclose(points, wrist + (truth - wrist) * length / _length(truth), atol=1e-6)


def test_a_hand_larger_than_the_persons_height_tells_keeps_its_size():
    # Seen close, FAH's size is nearer the truth than the height's.
    calibration = _rig()
    good = [_fah_hand(calibration, c, _right_hand()) for c in range(2)]

    points = _replay([good], length=0.9 * _length(SHAPE))

    np.testing.assert_allclose(points[0], _right_hand(), atol=1e-6)


def test_views_that_disagree_do_not_shrink_the_hand():
    # Averaged, two hands turned from each other make a shorter one.
    calibration = _rig()
    good = [_fah_hand(calibration, c, _right_hand()) for c in range(2)]

    points = _replay([[good[0], _turned(good[1], 40.0)]] * 3, length=0.19)

    assert [_length(hand) for hand in points] == pytest.approx([0.19] * 3)


def test_an_offline_camera_gives_no_hand():
    calibration = _rig()
    world, views = _body(calibration)
    fah = FakeFAH([[_fah_hand(calibration, c, _right_hand())] for c in range(2)])

    hands = HandStream(calibration, BODY, fah)([0, 1], views, world, offline=(0,))

    assert hands.views.tolist() == [1, 0] and fah.calls == [1]


def test_views_that_disagree_still_give_the_hand_with_their_disagreement():
    calibration = _rig()
    world, views = _body(calibration)
    off = _fah_hand(calibration, 1, _right_hand())
    # Camera 1 sees the hand 20 px lower than camera 0 does.
    off["joints2d"] = off["joints2d"] + [0.0, 20.0]
    fah = FakeFAH([[_fah_hand(calibration, 0, _right_hand())], [off]])

    hands = HandStream(calibration, BODY, fah)([0, 1], views, world)

    assert np.isfinite(hands.points[:21]).all()
    assert hands.views[0] == 2 and hands.err_px[0] > 5.0


def test_fingertips_two_views_misplace_along_their_epipolar_lines_keep_the_hands_shape():
    # Triangulated, a joint shifted along the epipolar lines (horizontal here)
    # moves in depth only: a fingertip stretched its bone by centimetres, and
    # the views still agreed.
    calibration = _rig()
    world, views = _body(calibration)
    off = _fah_hand(calibration, 1, _right_hand())
    off["joints2d"][[4, 8, 12, 16, 20]] += [6.0, 0.0]
    fah = FakeFAH([[_fah_hand(calibration, 0, _right_hand())], [off]])

    hands = HandStream(calibration, BODY, fah)([0, 1], views, world)

    np.testing.assert_allclose(hands.points[:21], _right_hand(), atol=1e-6)


def test_a_hand_is_where_fah_saw_it_in_the_image_at_the_body_wrists_depth():
    # FAH's wrist is not the body's: its joint lies inside the hand, a few cm
    # from the midpoint of the styloids (RWRI, RMWRI), which NLF also places
    # less sharply in the image than FAH places the hand.
    calibration = _rig()
    world, views = _body(calibration)
    wrist = RIGHT + [0.03, 0.02, 0.05]
    fah = FakeFAH([[], [_fah_hand(calibration, 1, wrist + SHAPE)]])

    hands = HandStream(calibration, BODY, fah)([0, 1], views, world)

    placed = hands.points[:21]
    np.testing.assert_allclose(_pixels(calibration, 1, placed[:1]), _pixels(calibration, 1, wrist[None]), atol=1e-6)
    assert _in_camera(calibration, 1, placed[0])[2] == pytest.approx(_in_camera(calibration, 1, RIGHT)[2])
    np.testing.assert_allclose(placed - placed[0], SHAPE, atol=1e-9)


def _turned(hand, degrees, axis=(0.6, 0.8, 0.0)):
    """The hand turned about its wrist in its camera's frame: what FAH draws in
    a box where the hand is hidden."""
    joints = np.asarray(hand["joints3d"], dtype=float)
    turn = cv2.Rodrigues(np.radians(degrees) * np.asarray(axis))[0]
    return dict(hand, joints3d=joints[0] + (joints - joints[0]) @ turn.T)


def _degrees_off(points, truth):
    """The rotation between two hands, each from its wrist."""
    a, b = points - points.mean(axis=0), truth - truth.mean(axis=0)
    U, _, Vt = np.linalg.svd(a.T @ b)
    R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def _replay(frames, calibration=None, **options):
    """The right hand's points on each frame: ``frames``, the right hand each of
    the two views saw (None: none), one after another through one stream."""
    calibration = calibration or _rig()
    world, views = _body(calibration)
    fah = FakeFAH(None)
    stream, points = HandStream(calibration, BODY, fah, **options), []
    for seen in frames:
        fah.hands = [[] if hand is None else [hand] for hand in seen]
        points.append(stream([0, 1], views, world).points[:21])
    return points


def test_a_view_that_loses_the_hand_behind_an_object_does_not_turn_it():
    # A lab recording: the robot hides the hand from camera 1, whose FAH draws
    # one there all the same, turned any way, as sure of it as before. The hand
    # of the frame before tells which of the two views is wrong.
    calibration = _rig()
    good = [_fah_hand(calibration, c, _right_hand()) for c in range(2)]
    hidden = [good[0], _turned(good[1], 73.0)]

    points = _replay([good] * 3 + [hidden] * 40)

    assert max(_degrees_off(frame, _right_hand()) for frame in points) < 10.0


def test_of_three_hands_the_one_turned_from_the_others_hardly_counts():
    # On the very first frame too, without a past.
    calibration = _rig()
    third = np.hstack([cv2.Rodrigues(np.array([0.0, np.radians(-15.0), 0.0]))[0], [[0.8], [0.0], [0.1]]])
    calibration = Calibration(intrinsics=[K] * 3, world_R=calibration.world_R, world_T=calibration.world_T,
                              projections=np.asarray([*calibration.projections, third]),
                              distortions=[np.zeros(5)] * 3)
    world, views = _body(calibration, cameras=(0, 1, 2))
    seen = [_fah_hand(calibration, c, _right_hand()) for c in range(3)]
    seen[2] = _turned(seen[2], 73.0)

    hands = HandStream(calibration, BODY, FakeFAH([[hand] for hand in seen]))([0, 1, 2], views, world)

    assert _degrees_off(hands.points[:21], _right_hand()) < 4.0


def test_a_hand_that_turns_over_in_one_frame_is_followed_within_a_second():
    # One view, one frame wrong: the hand stays. It stays so: that is the hand.
    calibration = _rig()
    good = [_fah_hand(calibration, 0, _right_hand()), None]
    over = [_turned(good[0], 90.0), None]
    turned = _replay([over])[0]

    points = _replay([good] * 5 + [over] + [good] * 5 + [over] * 40)

    assert max(_degrees_off(frame, _right_hand()) for frame in points[:11]) < 15.0
    assert _degrees_off(points[-1], turned) < 2.0


def test_a_bad_first_hand_is_not_held():
    # A new hand is trusted once the next frame agrees with it.
    calibration = _rig()
    good = [_fah_hand(calibration, c, _right_hand()) for c in range(2)]
    bad = [_turned(good[0], 80.0), _turned(good[1], 80.0)]

    points = _replay([bad] + [good] * 2)

    assert _degrees_off(points[1], _right_hand()) < 2.0


def test_a_hand_that_moves_is_not_held_back():
    # 200 deg/s, 5 deg a frame, seen well: the hand is the one seen now.
    calibration = _rig()
    frames, truth = [], []
    for k in range(20):
        turn = cv2.Rodrigues(np.radians(5.0 * k) * np.array([0.0, 0.0, 1.0]))[0]
        truth.append(RIGHT + SHAPE @ turn.T)
        frames.append([_fah_hand(calibration, c, truth[-1]) for c in range(2)])

    points = _replay(frames, calibration)

    assert max(_degrees_off(frame, hand) for frame, hand in zip(points, truth)) < 1.0


def test_the_past_is_forgotten_by_the_clock_not_by_the_call():
    # A loop that skips camera frames says so (advance): the hand of long ago
    # does not weigh as the last one.
    calibration = _rig()
    world, views = _body(calibration)
    good, fah = _fah_hand(calibration, 0, _right_hand()), FakeFAH(None)
    turned = _replay([[_turned(good, 90.0), None]])[0]
    off = []
    for advance in (1, 80):
        stream = HandStream(calibration, BODY, fah)
        for _ in range(5):
            fah.hands = [[good], []]
            stream([0, 1], views, world)
        fah.hands = [[_turned(good, 90.0)], []]
        off.append(_degrees_off(stream([0, 1], views, world, advance=advance).points[:21], turned))

    assert off[0] > 60.0 and off[1] < 2.0


def test_landmarks_without_the_wrists_are_refused():
    with pytest.raises(ValueError, match="hands need the wrist landmarks.*lacks RMWRI"):
        HandStream(_rig(), ["C7", "RWRI", "LWRI", "LMWRI"], FakeFAH([[], []]))


def test_landmarks_without_the_elbows_are_refused():
    with pytest.raises(ValueError, match="hands need the elbow landmarks.*lacks LMELB"):
        HandStream(_rig(), BODY[:-1], FakeFAH([[], []]))


def test_landmarks_without_the_hands_are_refused():
    with pytest.raises(ValueError, match="hands need the hand landmarks.*lacks LPIN"):
        HandStream(_rig(), [name for name in BODY if name != "LPIN"], FakeFAH([[], []]))


def test_a_hand_nlf_is_unsure_of_in_a_view_is_not_looked_for_at_its_forearm_there():
    # NLF is unsure of a hand that view does not see (hidden, out of the image),
    # where FAH, given the box at the end of the forearm, would find one anyway.
    calibration = _rig()
    world, views = _body(calibration)
    uncertainties = np.full((2, len(BODY)), 0.05)
    uncertainties[0, [BODY.index(name) for name in ("RTHU", "RMID", "RPIN")]] = 0.2
    fah = FakeFAH([[], []])

    HandStream(calibration, BODY, fah)([0, 1], views._replace(uncertainties=uncertainties), world)

    assert [[arm["is_right"] for arm in arms] for arms in fah.arms] == [[False], [True, False]]


def test_a_hand_near_the_camera_is_looked_for_though_nlf_is_less_sure_of_it():
    # NLF's uncertainty grows as the person comes near: 0.05 m at 3 m, 0.14 at
    # 1.1 m, hands in full view (lab, 2026-12-29).
    calibration = _rig()
    world, views = _body(calibration)
    uncertainties = np.full((2, len(BODY)), 0.16)
    fah = FakeFAH([[], []])
    HandStream(calibration, BODY, fah)([0, 1], views._replace(uncertainties=uncertainties), world)
    assert fah.arms == [[], []]                         # 3 m away: hidden

    near = views._replace(uncertainties=uncertainties, poses3d=[pose * 0.5 for pose in views.poses3d])
    fah = FakeFAH([[], []])
    HandStream(calibration, BODY, fah)([0, 1], near, world)
    assert [len(arms) for arms in fah.arms] == [2, 2]   # 1.5 m away: seen


def test_the_estimator_is_given_each_views_forearms_where_they_are_in_its_image():
    # A hand lies at the end of its forearm: the estimator may look for it
    # there (hand_boxes = "body"). NLF's keypoints are on the ideal pinhole;
    # the estimator works on the image as the lens bent it.
    calibration = _rig(distortion=(0.16, -0.34, 0.0, 0.0, 0.2))
    world, views = _body(calibration)
    fah = FakeFAH([[], []])

    HandStream(calibration, BODY, fah)([0, 1], views, world)

    # Each joint is the midpoint of its two landmarks in the image: a hair
    # (under 0.05 px here) off where the midpoint between them in space lands.
    for camera, arms in enumerate(fah.arms):
        assert [arm["is_right"] for arm in arms] == [True, False]
        for arm, wrist in zip(arms, (RIGHT, LEFT)):
            np.testing.assert_allclose(arm["wrist"], _pixels(calibration, camera, wrist[None])[0], atol=0.05)
            np.testing.assert_allclose(arm["elbow"], _pixels(calibration, camera, (wrist + FOREARM)[None])[0],
                                       atol=0.05)


def test_a_forearm_pointing_at_a_camera_keeps_its_length():
    # The hand's box is sized by it (hand_boxes = "body"): sized by the
    # forearm's length in the image, a hand held out towards the camera had a
    # box of a part of its palm, and FAH drew a tiny hand there (lab, 2026-12-29).
    calibration = _rig()
    world, views = _body(calibration)
    towards = np.linalg.norm(FOREARM) * _direction_to_camera(calibration, 0, RIGHT)
    for name, side in (("RELB", 0.03), ("RMELB", -0.03)):
        world[BODY.index(name)] = RIGHT - towards + [0.0, side, 0.0]
    views = views._replace(
        keypoints=[_pixels(calibration, c, world, lens=False) for c in range(2)],
        poses3d=[_in_camera(calibration, c, world) for c in range(2)])
    fah = FakeFAH([[], []])

    HandStream(calibration, BODY, fah)([0, 1], views, world)

    right = fah.arms[0][0]
    assert np.linalg.norm(right["wrist"] - right["elbow"]) < 5
    for camera, arms in enumerate(fah.arms):
        for arm, wrist in zip(arms, (RIGHT, LEFT)):
            across = K[0, 0] * np.linalg.norm(FOREARM) / _in_camera(calibration, camera, wrist[None])[0, 2]
            np.testing.assert_allclose(arm["length"], across, rtol=1e-6)


def test_hands_seen_through_a_lens_land_where_they_are():
    # The rig's webcams bend straight lines about this much (calibration of 2026-12-15).
    calibration = _rig(distortion=(0.16, -0.34, 0.0, 0.0, 0.2))
    world, views = _body(calibration)
    right, left = _right_hand(), _left_hand()
    fah = FakeFAH([[_fah_hand(calibration, c, right), _fah_hand(calibration, c, left, False)]
                   for c in range(2)])

    hands = HandStream(calibration, BODY, fah)([0, 1], views, world)

    np.testing.assert_allclose(hands.points, np.vstack([right, left]), atol=1e-6)
    assert (hands.err_px < 1e-3).all()


def test_a_finger_that_bends_fast_is_not_smoothed_away():
    # The index's middle joint, to and fro three times a second: its bend, once smoothed
    # with the default filter, is one camera frame late at most and keeps most of its size.
    settings = SimpleNamespace(fs=40, filter_type="one_euro", one_euro_min_cutoff=1.0,
                               one_euro_beta=5.0, marker_names=BODY)
    smooth, body, t = HandFilter(BODY, settings), np.zeros((len(BODY), 3)), np.arange(160) / 40
    bend = np.radians(45 - 35 * np.cos(2 * np.pi * 3 * t))
    knuckle, middle = SHAPE[5], SHAPE[6]
    along = (middle - knuckle) / np.linalg.norm(middle - knuckle)
    smoothed = []
    for angle in bend:
        joints = SHAPE.copy()
        for k, length in ((7, 0.025), (8, 0.045)):
            joints[k] = middle + length * (np.cos(angle) * along + np.sin(angle) * np.array([0.0, 0.0, 1.0]))
        hands = Hands(points=np.vstack([joints, np.full((21, 3), np.nan)]), views=np.array([1, 0]),
                      err_px=np.full(2, np.nan))
        p = smooth(hands, body, body).points
        a, b = p[6] - p[5], p[7] - p[6]
        smoothed.append(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
    smoothed = np.array(smoothed)

    late = {k: np.sqrt(np.mean((smoothed[80 + k:150 + k] - bend[80:150]) ** 2)) for k in range(5)}
    assert min(late, key=late.get) <= 1
    assert np.ptp(smoothed[80:]) > 0.8 * np.ptp(bend[80:])
