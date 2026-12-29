"""The fingers' chains under the body model's hands.

The chain's frames are the body hand's: X palmar, Y proximal, Z = X x Y (the
person's right: radial on the right hand, ulnar on the left).
"""
import example_robot_data as robex
import numpy as np
import pinocchio as pin
import pytest

from rtcosmik.hands.stream import HAND_MARKERS
from rtcosmik.human_model.hand_chain import (HAND_JOINTS, HAND_SHAPE, chain_lengths, close, hand_length,
                                             hand_lengths_from_markers, joint_indices, retarget, with_hands)


@pytest.fixture(scope="module")
def robot():
    return robex.human.HumanLoader(height=1.75, weight=70, gender="m").robot


@pytest.fixture(scope="module")
def body(robot):
    """A body calibrated on someone: its placements, limits and markers are not the library's."""
    model, rng = robot.model, np.random.default_rng(5)
    for i in range(2, model.njoints):
        model.jointPlacements[i].translation = model.jointPlacements[i].translation + rng.normal(scale=0.01, size=3)
    model.upperPositionLimit[model.idx_qs[model.getJointId("left_knee_Z")]] = 0.5
    for name in ("right_elbow_Z", "left_wrist_X"):
        joint = model.getJointId(name)
        model.addFrame(pin.Frame(f"on_{name}", joint, 0, pin.SE3(np.eye(3), rng.normal(size=3)),
                                 pin.FrameType.OP_FRAME), False)
    return model


@pytest.fixture(scope="module")
def model(body):
    return with_hands(body, 1.75, 70, "m")[0]


def _frames(model, q):
    data = model.createData()
    pin.framesForwardKinematics(model, data, q)
    return data


def test_the_body_keeps_its_joints_limits_and_frames_and_each_hand_follows_its_wrist(body, model):
    assert model.nq == body.nq + 40 and len(HAND_JOINTS) == 40
    names, hands = list(model.names), {side: [n for n in HAND_JOINTS if n.startswith(side)] for side in ("right", "left")}
    assert [name for name in names if name not in HAND_JOINTS] == list(body.names)
    for side, joints in hands.items():
        after = names.index(f"{side}_wrist_X") + 1
        assert sorted(names[after:after + 20]) == sorted(joints)
    joints = list(body.names)[1:]
    here, there = joint_indices(body, joints)[0], joint_indices(model, joints)[0]
    assert np.array_equal(model.lowerPositionLimit[there], body.lowerPositionLimit[here])
    assert np.array_equal(model.upperPositionLimit[there], body.upperPositionLimit[here])
    q, full = pin.neutral(body), pin.neutral(model)
    q[7:] = np.random.default_rng(0).uniform(body.lowerPositionLimit[7:], body.upperPositionLimit[7:])
    q[:3] = (0.3, -0.2, 0.9)
    full[there] = q[here]
    before, after = _frames(body, q), _frames(model, full)
    for name in joints:
        assert np.allclose(after.oMi[model.getJointId(name)].homogeneous,
                           before.oMi[body.getJointId(name)].homogeneous), name
    markers = [frame.name for frame in body.frames if frame.type == pin.FrameType.OP_FRAME]
    assert markers == ["on_right_elbow_Z", "on_left_wrist_X"]
    for name in markers:
        assert np.allclose(after.oMf[model.getFrameId(name)].homogeneous,
                           before.oMf[body.getFrameId(name)].homogeneous), name


def test_a_marker_frame_for_each_hand_joint_the_estimator_gives_in_its_order(model):
    names = [frame.name for frame in model.frames if frame.name in HAND_MARKERS]
    assert names == list(HAND_MARKERS)


def _hand_frame(model, data, side, name):
    """The placement of frame ``name`` in ``side``'s hand frame."""
    hand = data.oMi[model.getJointId(f"{side}_wrist_X")]
    return hand.actInv(data.oMf[model.getFrameId(name)])


def _angle(u, v):
    return np.degrees(np.arccos(np.clip(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))


@pytest.mark.parametrize("side, prefix, radial", [("right", "R", 1.0), ("left", "L", -1.0)])
def test_at_zero_the_hand_is_in_the_anatomical_position(model, side, prefix, radial):
    data = _frames(model, pin.neutral(model))
    at = lambda name: _hand_frame(model, data, side, f"{prefix}{name}").translation
    assert np.allclose(at("HAND_WRIST"), 0)
    for finger in ("INDEX", "MIDDLE", "RING", "PINKY"):
        joints = np.array([at(f"{finger}{k}") for k in range(1, 5)])
        assert np.allclose(joints[:, [0, 2]], joints[0, [0, 2]])  # straight, along Y
        assert np.all(np.diff(joints[:, 1]) < 0)  # distal
    knuckles = [radial * at(f"{finger}1")[2] for finger in ("INDEX", "MIDDLE", "RING", "PINKY")]
    assert knuckles == sorted(knuckles, reverse=True)  # radial to ulnar
    # Y along the third metacarpal, X from the palm plane (the wrist, the index
    # and little fingers' MCPs): Z lies in that plane.
    assert np.allclose(at("MIDDLE1")[[0, 2]], 0)
    assert abs(np.dot(np.cross(at("INDEX1"), at("PINKY1")), (0, 0, 1))) < 1e-8
    thumb = at("THUMB1")
    assert thumb[0] > 0 and radial * thumb[2] > 0 and thumb[1] > at("INDEX1")[1]  # palmar, radial, proximal


@pytest.mark.parametrize("side, radial", [("right", 1.0), ("left", -1.0)])
def test_the_thumbs_neutral_is_cooneys_from_the_third_metacarpal(model, side, radial):
    """Buchholz & Armstrong 1992 (p. 150), after Cooney et al. 1981: the
    trapezium's axes "flexed 48 deg, abducted 38 deg and pronated (rotated
    medially) 80 deg with respect to the reference axes of the third
    metacarpal", in that model's order: abduction about the dorsal axis, then
    flexion, then the axial rotation."""
    data = _frames(model, pin.neutral(model))
    frame = _hand_frame(model, data, side, f"{side}_thumb_cmc_Z").rotation
    along, pad = -frame[:, 1], frame[:, 0]
    assert np.degrees(np.arcsin(along[0])) == pytest.approx(48)  # out of the palm, palmar
    assert np.degrees(np.arctan2(radial * along[2], -along[1])) == pytest.approx(38)  # radial
    unturned = np.array([1.0, 0, 0]) - along[0] * along
    assert _angle(pad, unturned) == pytest.approx(80)
    assert -radial * pad[2] > -radial * unturned[2]  # turned towards the fingers: ulnar


FINGERS_ONLY = ("index", "middle", "ring", "pinky")
#: Which way each joint's positive angle moves its digit's tip, in the hand
#: frame: palmar (X), or ulnar (-Z on the right hand, +Z on the left).
TOWARDS = {**{f"{f}_{j}": "palmar" for f in FINGERS_ONLY for j in ("mcp_Z", "pip_Z", "dip_Z")},
           **{f"{f}_mcp_X": "ulnar" for f in FINGERS_ONLY},
           # The thumb's pad faces the fingers: it flexes across the palm, and
           # abducts away from it.
           "thumb_cmc_Z": "ulnar", "thumb_mcp_Z": "ulnar", "thumb_ip_Z": "ulnar",
           "thumb_cmc_X": "palmar"}


@pytest.mark.parametrize("side, prefix, radial", [("right", "R", 1.0), ("left", "L", -1.0)])
@pytest.mark.parametrize("joint", sorted(TOWARDS))
def test_flexion_ulnar_deviation_and_thumb_abduction_are_positive_on_both_hands(model, side, prefix, radial, joint):
    digit = joint.split("_")[0].upper()
    tip = lambda q: _hand_frame(model, _frames(model, q), side, f"{prefix}{digit}4").translation
    q = pin.neutral(model)
    q[model.idx_qs[model.getJointId(f"{side}_{joint}")]] = 0.2
    moved = tip(q) - tip(pin.neutral(model))
    towards = np.array([1.0, 0, 0]) if TOWARDS[joint] == "palmar" else np.array([0, 0, -radial])
    assert moved @ towards > 0.5 * np.linalg.norm(moved)


#: The clinical limits, in degrees; the thumb's CMC abduction, -10 to 70 from
#: the palm, from its zero 48 out of the palm.
LIMITS = {**{f"{f}_mcp_Z": (-40, 95) for f in FINGERS_ONLY},
          **{f"{f}_mcp_X": (-25, 25) for f in FINGERS_ONLY},
          **{f"{f}_pip_Z": (-5, 115) for f in FINGERS_ONLY},
          **{f"{f}_dip_Z": (-25, 90) for f in FINGERS_ONLY},
          "thumb_cmc_Z": (-45, 50), "thumb_cmc_X": (-58, 22),
          "thumb_mcp_Z": (-15, 60), "thumb_ip_Z": (-25, 90)}


@pytest.mark.parametrize("side", ["right", "left"])
def test_each_joint_has_its_clinical_limits(model, side):
    for joint, (lower, upper) in LIMITS.items():
        i = model.idx_qs[model.getJointId(f"{side}_{joint}")]
        assert np.degrees([model.lowerPositionLimit[i], model.upperPositionLimit[i]]) == pytest.approx(
            [lower, upper], abs=1e-3), joint


@pytest.mark.parametrize("side, prefix", [("right", "R"), ("left", "L")])
def test_the_thumb_abducts_from_the_palm_to_70_degrees_out_of_it(model, side, prefix):
    q, out = pin.neutral(model), []
    i = model.idx_qs[model.getJointId(f"{side}_thumb_cmc_X")]
    for q[i] in (model.lowerPositionLimit[i], model.upperPositionLimit[i]):
        data = _frames(model, q)
        base, end = (_hand_frame(model, data, side, f"{prefix}THUMB{k}").translation for k in (1, 2))
        out.append(np.degrees(np.arcsin((end - base)[0] / np.linalg.norm(end - base))))
    assert out == pytest.approx([-10, 70], abs=3)


DIGITS = ("THUMB", "INDEX", "MIDDLE", "RING", "PINKY")


@pytest.mark.parametrize("side, prefix", [("right", "R"), ("left", "L")])
def test_each_marker_moves_with_its_segment(model, side, prefix):
    markers = [name for name in HAND_MARKERS if name.startswith(prefix)]
    at = lambda q: np.array([_frames(model, q).oMf[model.getFrameId(name)].translation for name in markers])
    rest = at(pin.neutral(model))
    for digit in DIGITS:
        joints = [name for name in HAND_JOINTS if name.startswith(f"{side}_{digit.lower()}_")]
        # Joints 0 and 1 (flexion and abduction) at the digit's first joint
        # centre, 2 and 3 at the next ones: each moves the joints beyond it.
        for joint, beyond in zip(joints, (2, 2, 3, 4)):
            q = pin.neutral(model)
            q[model.idx_qs[model.getJointId(joint)]] = 0.3
            moved = {markers[i] for i in np.flatnonzero(np.linalg.norm(at(q) - rest, axis=1) > 1e-9)}
            assert moved == {f"{prefix}{digit}{k}" for k in range(beyond, 5)}, joint


def _lengths(model, side, prefix):
    """``{digit: (base, bones)}`` of ``model``'s ``side`` hand at q = 0, in the
    right hand's frame."""
    data = _frames(model, pin.neutral(model))
    at = lambda name: _hand_frame(model, data, side, f"{prefix}{name}").translation
    mirror = np.diag([1.0, 1.0, -1.0 if side == "left" else 1.0])
    return {digit: (mirror @ at(f"{digit}1"),
                    tuple(np.linalg.norm(at(f"{digit}{k + 1}") - at(f"{digit}{k}")) for k in (1, 2, 3)))
            for digit in DIGITS}


#: Another hand than the default one, in the right hand's frame.
OTHER = {"THUMB": ((0.02, -0.03, 0.025), (0.05, 0.035, 0.03)),
         "INDEX": ((0.0, -0.09, 0.025), (0.045, 0.025, 0.02)),
         "MIDDLE": ((0.0, -0.088, 0.0), (0.05, 0.03, 0.022)),
         "RING": ((0.005, -0.08, -0.018), (0.047, 0.028, 0.023)),
         "PINKY": ((0.01, -0.072, -0.035), (0.037, 0.02, 0.02))}


def _another_hand(model):
    """``model`` with :data:`OTHER`'s hands."""
    model = pin.Model(model)
    for side, mirror in (("right", 1.0), ("left", -1.0)):
        for digit, (base, bones) in OTHER.items():
            first, _, *others = [name for name in HAND_JOINTS if name.startswith(f"{side}_{digit.lower()}_")]
            model.jointPlacements[model.getJointId(first)].translation = np.multiply(base, (1, 1, mirror))
            for name, bone in zip(others, bones):
                model.jointPlacements[model.getJointId(name)].translation = np.array([0, -bone, 0])
            tip = model.getFrameId(f"{side[0].upper()}{digit}4")
            model.frames[tip].placement = pin.SE3(model.frames[tip].placement.rotation, np.array([0, -bones[2], 0]))
    return model


def _seen(model, side, prefix, postures=10, seed=1):
    """``side``'s 21 marker positions (n, 21, 3) in the world, the body and the
    hand in random postures within their limits, the body anywhere."""
    rng = np.random.default_rng(seed)
    names = [name for name in HAND_MARKERS if name.startswith(prefix)]
    frames = []
    for _ in range(postures):
        q = pin.neutral(model)
        q[7:] = rng.uniform(model.lowerPositionLimit[7:], model.upperPositionLimit[7:])
        q[:3] = rng.uniform(-1, 1, 3)
        q[3:7] = pin.Quaternion(pin.utils.rotate("z", rng.uniform(-3, 3)) @ pin.utils.rotate("x", rng.uniform(-3, 3))).coeffs()
        data = _frames(model, q)
        frames.append([data.oMf[model.getFrameId(name)].translation for name in names])
    return np.array(frames)


def _same(lengths, expected):
    return all(np.allclose(lengths[d][0], expected[d][0]) and np.allclose(lengths[d][1], expected[d][1])
               for d in DIGITS)


@pytest.mark.parametrize("side, prefix", [("right", "R"), ("left", "L")])
def test_a_hands_lengths_come_back_from_its_markers_in_any_posture(model, side, prefix):
    seen = _seen(model, side, prefix)
    assert _same(hand_lengths_from_markers(seen, side), _lengths(model, side, prefix))


@pytest.mark.parametrize("side, prefix", [("right", "R"), ("left", "L")])
def test_frames_with_a_missing_joint_are_left_out_and_a_few_stretched_ones_do_not_count(model, side, prefix):
    seen = _seen(model, side, prefix, postures=13)
    seen[:3] = seen[:3, :1] + 1.3 * (seen[:3] - seen[:3, :1])  # stretched about the wrist
    missing = seen[:2].copy()
    missing[:, 7] = np.nan
    assert _same(hand_lengths_from_markers(np.concatenate([seen, missing]), side),
                 _lengths(model, side, prefix))


def test_no_complete_frame_gives_no_lengths():
    seen = np.full((3, 21, 3), np.nan)
    with pytest.raises(ValueError):
        hand_lengths_from_markers(seen, "right")


def test_joints_are_found_by_name(body, model):
    iq, iv = joint_indices(model, HAND_JOINTS)
    assert len(iq) == len(iv) == len(HAND_JOINTS)
    assert [model.names[list(model.idx_qs).index(i)] for i in iq] == list(HAND_JOINTS)
    iq, iv = joint_indices(model, list(body.names)[1:])
    assert len(iq) == body.nq and len(iv) == body.nv        # the free flyer's seven values, and six
    with pytest.raises(ValueError, match="right_wrist_W"):
        joint_indices(model, ["right_wrist_W"])


@pytest.mark.parametrize("height, gender", [(1.60, "f"), (1.75, "m"), (1.95, "m")])
def test_a_persons_hand_is_as_long_as_their_models(body, height, gender):
    base, bones = chain_lengths(with_hands(body, height, 70, gender)[0], "right")["MIDDLE"]
    assert hand_length(height, gender) == pytest.approx(np.linalg.norm(base) + sum(bones))


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("height, gender", [(1.60, "f"), (1.80, "m")])
def test_a_persons_hand_has_the_proportions_of_the_estimators(body, side, height, gender):
    size = hand_length(height, gender)
    lengths = chain_lengths(with_hands(body, height, 70, gender)[0], side)
    for digit, (base, bones) in HAND_SHAPE.items():
        assert np.allclose(lengths[digit][0], size * np.array(base), atol=1e-6)
        assert np.allclose(lengths[digit][1], size * np.array(bones), atol=1e-6)
    # As FAH gives them: a palm of 0.55 of the hand, and a middle finger of the rest.
    assert np.linalg.norm(HAND_SHAPE["MIDDLE"][0]) + sum(HAND_SHAPE["MIDDLE"][1]) == pytest.approx(1)


@pytest.mark.parametrize("side, prefix", [("right", "R"), ("left", "L")])
def test_each_bone_is_drawn_as_long_as_it_is(body, side, prefix):
    model, visual_model = with_hands(body, 1.75, 70, "m")
    lengths, drawn = chain_lengths(model, side), {g.name: g for g in visual_model.geometryObjects}
    for digit in DIGITS:
        for bone, length in zip(("metacarpal", "proximal", "distal") if digit == "THUMB" else
                                ("proximal", "middle", "distal"), lengths[digit][1]):
            geometry = drawn[f"{side}_{digit.lower()}_{bone}_0"]
            assert geometry.meshScale[1] == pytest.approx(length / 10), (digit, bone)   # RViz's
            # The viewer's: the mesh's vertices, from the joint to the next one, its round end beyond.
            reach = -np.asarray(geometry.geometry.vertices())[:, 1].min()
            assert length <= reach + 1e-6 and reach < 1.35 * length, (digit, bone)
    palm = np.asarray(drawn[f"{side}_hand_0"].geometry.vertices())
    assert -palm[:, 1].min() == pytest.approx(np.linalg.norm(lengths["MIDDLE"][0]), abs=0.01)


@pytest.mark.parametrize("side, prefix", [("right", "R"), ("left", "L")])
def test_a_chains_lengths_are_read_from_the_model(model, side, prefix):
    assert _same(chain_lengths(model, side), _lengths(model, side, prefix))
    # Another hand is not in its own palm's frame, where the lengths come back:
    # its links and the distances between its digits' first joints do.
    read = chain_lengths(_another_hand(model), side)
    distances = lambda lengths: [np.linalg.norm(np.subtract(lengths[a][0], lengths[b][0]))
                                 for a in DIGITS for b in DIGITS] + [np.linalg.norm(lengths[d][0]) for d in DIGITS]
    assert all(np.allclose(read[d][1], OTHER[d][1]) for d in DIGITS)
    assert np.allclose(distances(read), distances(OTHER))


def _bones(hand):
    """Each digit's links, (5, 3, 3), wrist to tip."""
    return np.array([np.diff(hand[[0] + [1 + 4 * k + j for j in range(4)]], axis=0)[1:] for k in range(5)])


@pytest.mark.parametrize("side, prefix", [("right", "R"), ("left", "L")])
def test_a_hand_already_the_chains_comes_back_as_it_is(model, side, prefix):
    for hand in _seen(model, side, prefix, postures=5):
        assert np.allclose(retarget(hand, chain_lengths(model, side), side), hand - hand[0])


@pytest.mark.parametrize("side, prefix", [("right", "R"), ("left", "L")])
def test_a_hand_drawn_small_comes_back_at_the_chains_size(model, side, prefix):
    # The estimator draws a hand about 0.7 of a real one's size.
    for hand in _seen(model, side, prefix, postures=5):
        small = hand[0] + 0.7 * (hand - hand[0])
        assert np.allclose(retarget(small, chain_lengths(model, side), side), hand - hand[0])


@pytest.mark.parametrize("side, prefix", [("right", "R"), ("left", "L")])
def test_another_hand_keeps_its_palm_and_its_links_directions_at_the_chains_lengths(model, side, prefix):
    lengths = _lengths(model, side, prefix)
    hands = _seen(_another_hand(model), side, prefix, postures=20)
    # A thumb near a fingertip is bent towards it: the next test's.
    apart = [hand for hand in hands if np.linalg.norm(hand[8::4] - hand[4], axis=1).min() > 0.08]
    assert len(apart) >= 3
    for hand in apart:
        rebuilt = retarget(hand, lengths, side)
        assert np.allclose(rebuilt[0], 0)
        given, got = _bones(hand), _bones(rebuilt)
        assert np.allclose(np.linalg.norm(got, axis=2), [lengths[d][1] for d in DIGITS])
        cosine = np.sum(given * got, axis=2) / np.linalg.norm(given, axis=2) / np.linalg.norm(got, axis=2)
        assert np.allclose(cosine, 1)
        # The palm turned as the hand's: the same third metacarpal, and across
        # it the same normal to the palm plane (the wrist, the index and little
        # fingers' MCPs).
        mcp = lambda joints, digit: joints[1 + 4 * DIGITS.index(digit)] - joints[0]
        along = lambda j: mcp(j, "MIDDLE") / np.linalg.norm(mcp(j, "MIDDLE"))
        across = lambda j: (lambda n: n - n @ along(j) * along(j))(np.cross(mcp(j, "INDEX"), mcp(j, "PINKY")))
        for axis in (along, across):
            assert _angle(axis(hand), axis(rebuilt)) < 1e-4
        # Each digit's first joint where the chain puts it in the hand's palm
        # frame, as the chain's own hand would be posed with that palm.
        assert _same(hand_lengths_from_markers(rebuilt[None] + hand[0], side), lengths)


@pytest.mark.parametrize("side, prefix", [("right", "R"), ("left", "L")])
@pytest.mark.parametrize("finger", DIGITS[1:])
def test_a_thumb_that_touches_a_finger_still_does_at_the_chains_proportions(model, side, prefix, finger):
    # The estimator has the tips of a thumb and a finger that touch about 2 cm apart.
    lengths = _lengths(model, side, prefix)
    checked = 0
    for hand in _seen(_another_hand(model), side, prefix, postures=40):
        size = sum(lengths["MIDDLE"][1]) / np.linalg.norm(_bones(hand)[2], axis=1).sum()
        tip = 4 + 4 * DIGITS.index(finger)
        others = [4 + 4 * k for k in range(1, 5) if 4 + 4 * k != tip]
        away = hand[tip] - hand[others].mean(axis=0)
        apart = 0.02 * away / np.linalg.norm(away)
        if np.linalg.norm(hand[tip] + apart - hand[others], axis=1).min() < 0.06 / size:
            continue                                   # another finger is near: shared between them
        hand[2:5] = hand[1] + np.arange(1, 4)[:, None] / 3 * (hand[tip] + apart - hand[1])
        rebuilt = retarget(hand, lengths, side)
        assert np.allclose(rebuilt[4] - rebuilt[tip], size * apart, atol=1e-9)
        checked += 1
    assert checked >= 3


@pytest.mark.parametrize("finger", range(4))
def test_a_finger_and_the_thumb_reach_each_other_from_their_base(finger):
    hand = np.zeros((21, 3))
    for digit in range(5):                        # five straight digits, 3 cm apart
        hand[1 + 4 * digit:5 + 4 * digit] = [[0.03 * digit, y, 0] for y in (0.08, 0.12, 0.145, 0.165)]
    hand[1:5, 2] = 0.03
    tip, moved = 8 + 4 * finger, [2, 3, 4] + list(range(6 + 4 * finger, 9 + 4 * finger))
    apart = lambda h: np.linalg.norm(h[tip] - h[4])
    met, halfway = close(hand, finger, 1.0, 0.008), close(hand, finger, 0.5, 0.008)
    np.testing.assert_array_equal(np.delete(met, moved, 0), np.delete(hand, moved, 0))
    assert apart(met) < apart(halfway) < apart(hand)
    if finger == 0:
        assert apart(met) == pytest.approx(0.008, abs=0.004)
    for digit in (0, 1 + finger):                 # turned as one: still straight, as long
        links = np.diff(met[1 + 4 * digit:5 + 4 * digit], axis=0)
        np.testing.assert_allclose(np.linalg.norm(links, axis=1), [0.04, 0.025, 0.02])
        np.testing.assert_allclose(np.cross(links[0], links[1:]), 0, atol=1e-12)


def test_the_hands_are_drawn_and_the_rest_of_the_body_as_it_was(robot, body):
    model, visual_model = with_hands(body, 1.75, 70, "m")
    before = {g.name: g for g in robot.visual_model.geometryObjects}
    after = {g.name: g for g in visual_model.geometryObjects}
    joint = lambda model, g: model.names[g.parentJoint]
    # Each hand was one mesh; it is a palm and the bones of the fingers, each on its joint.
    flat = {name for name, g in before.items() if joint(body, g).endswith("wrist_X")}
    assert len(flat) == 2
    for name in before.keys() - flat:
        assert joint(model, after[name]) == joint(body, before[name])
        assert after[name].placement.isApprox(before[name].placement)
        assert np.allclose(after[name].meshScale, before[name].meshScale)
    hands = [joint(model, after[name]) for name in after.keys() - (before.keys() - flat)]
    for side in ("right", "left"):
        moving = [name for name in HAND_JOINTS if name.startswith(side) and name.split("_")[2:] not in
                  (["cmc", "Z"], ["mcp", "Z"])] + [f"{side}_thumb_mcp_Z", f"{side}_wrist_X"]
        assert sorted(name for name in hands if name.startswith(side)) == sorted(moving)
