"""The fingers' chains under the body model's hands.

The chain's frames are the body hand's: X palmar, Y proximal, Z = X x Y (the
person's right: radial on the right hand, ulnar on the left).
"""
import example_robot_data as robex
import numpy as np
import pinocchio as pin
import pytest

from rtcosmik.hands.stream import HAND_MARKERS
from rtcosmik.human_model.hand_chain import (HAND_JOINTS, add_hand_chains, chain_lengths,
                                             default_hand_lengths, hand_length, hand_lengths_from_markers,
                                             hand_visuals, joint_indices, retarget, scale_hand_chains,
                                             with_hands)

HAND_LENGTH, HAND_BREADTH = 0.19, 0.086


@pytest.fixture(scope="module")
def body():
    return robex.human.HumanLoader(height=1.75, weight=70, gender="m").robot.model


@pytest.fixture(scope="module")
def model(body):
    return add_hand_chains(body, default_hand_lengths(HAND_LENGTH, HAND_BREADTH))


def _frames(model, q):
    data = model.createData()
    pin.framesForwardKinematics(model, data, q)
    return data


def test_the_body_keeps_its_joints_and_frames_and_the_hands_come_after_them(body, model):
    assert model.nq == body.nq + 40 and len(HAND_JOINTS) == 40
    assert list(model.names) == list(body.names) + list(HAND_JOINTS)
    rng = np.random.default_rng(0)
    q = pin.neutral(body)
    q[7:] = rng.uniform(body.lowerPositionLimit[7:], body.upperPositionLimit[7:])
    q[:3] = (0.3, -0.2, 0.9)
    before, after = _frames(body, q), _frames(model, np.r_[q, np.zeros(40)])
    for i, frame in enumerate(body.frames):
        assert model.frames[i].name == frame.name
        assert np.allclose(after.oMf[i].homogeneous, before.oMf[i].homogeneous)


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
    assert abs(np.dot(np.cross(at("INDEX1"), at("PINKY1")), (0, 0, 1))) < 1e-9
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
    frame = _hand_frame(model, data, side, f"{side}_thumb_cmc_flexion").rotation
    along, pad = -frame[:, 1], frame[:, 0]
    assert np.degrees(np.arcsin(along[0])) == pytest.approx(48)  # out of the palm, palmar
    assert np.degrees(np.arctan2(radial * along[2], -along[1])) == pytest.approx(38)  # radial
    unturned = np.array([1.0, 0, 0]) - along[0] * along
    assert _angle(pad, unturned) == pytest.approx(80)
    assert -radial * pad[2] > -radial * unturned[2]  # turned towards the fingers: ulnar


FINGERS_ONLY = ("index", "middle", "ring", "pinky")
#: Which way each joint's positive angle moves its digit's tip, in the hand
#: frame: palmar (X), or ulnar (-Z on the right hand, +Z on the left).
TOWARDS = {**{f"{f}_{j}": "palmar" for f in FINGERS_ONLY for j in ("mcp_flexion", "pip_flexion", "dip_flexion")},
           **{f"{f}_mcp_abduction": "ulnar" for f in FINGERS_ONLY},
           # The thumb's pad faces the fingers: it flexes across the palm, and
           # abducts away from it.
           "thumb_cmc_flexion": "ulnar", "thumb_mcp_flexion": "ulnar", "thumb_ip_flexion": "ulnar",
           "thumb_cmc_abduction": "palmar"}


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
LIMITS = {**{f"{f}_mcp_flexion": (-40, 95) for f in FINGERS_ONLY},
          **{f"{f}_mcp_abduction": (-25, 25) for f in FINGERS_ONLY},
          **{f"{f}_pip_flexion": (-5, 115) for f in FINGERS_ONLY},
          **{f"{f}_dip_flexion": (-25, 90) for f in FINGERS_ONLY},
          "thumb_cmc_flexion": (-45, 50), "thumb_cmc_abduction": (-58, 22),
          "thumb_mcp_flexion": (-15, 60), "thumb_ip_flexion": (-25, 90)}


@pytest.mark.parametrize("side", ["right", "left"])
def test_each_joint_has_its_clinical_limits(model, side):
    for joint, (lower, upper) in LIMITS.items():
        i = model.idx_qs[model.getJointId(f"{side}_{joint}")]
        assert np.degrees([model.lowerPositionLimit[i], model.upperPositionLimit[i]]) == pytest.approx([lower, upper]), joint


@pytest.mark.parametrize("side, prefix", [("right", "R"), ("left", "L")])
def test_the_thumb_abducts_from_the_palm_to_70_degrees_out_of_it(model, side, prefix):
    q, out = pin.neutral(model), []
    i = model.idx_qs[model.getJointId(f"{side}_thumb_cmc_abduction")]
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


@pytest.mark.parametrize("side, prefix", [("right", "R"), ("left", "L")])
def test_the_chains_have_the_lengths_they_are_given_and_can_be_given_others(body, side, prefix):
    default = default_hand_lengths(HAND_LENGTH, HAND_BREADTH)
    model = add_hand_chains(body, default)
    for given in (default, OTHER):
        scale_hand_chains(model, given)
        for digit, (base, bones) in _lengths(model, side, prefix).items():
            assert np.allclose(base, given[digit][0]) and np.allclose(bones, given[digit][1]), digit


def test_the_default_hand_is_the_ct_studys():
    """The CT study (Applied Sciences 2021, 11(13), 5857), Tables 2 and 3: the
    links in hand lengths, the joints' places from the wrist in hand lengths
    (along the hand) and breadths (across it)."""
    length, breadth = HAND_LENGTH, HAND_BREADTH
    hand = default_hand_lengths(length, breadth)
    assert np.allclose(hand["INDEX"][1], np.multiply((0.231, 0.128, 0.109), length))
    assert np.allclose(hand["THUMB"][1], np.multiply((0.233, 0.179, 0.137), length))
    assert np.linalg.norm(hand["MIDDLE"][0]) == pytest.approx(0.458 * length)
    across = np.linalg.norm(hand["PINKY"][0] - hand["INDEX"][0])
    assert across == pytest.approx(np.linalg.norm([(0.403 + 0.264) * breadth, (0.461 - 0.380) * length, 0.054 * length]))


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
def test_a_hands_lengths_come_back_from_its_markers_in_any_posture(body, side, prefix):
    given = default_hand_lengths(0.17, 0.08)
    seen = _seen(add_hand_chains(body, given), side, prefix)
    assert _same(hand_lengths_from_markers(seen, side), given)


@pytest.mark.parametrize("side, prefix", [("right", "R"), ("left", "L")])
def test_frames_with_a_missing_joint_are_left_out_and_a_few_stretched_ones_do_not_count(body, side, prefix):
    given = default_hand_lengths(0.17, 0.08)
    seen = _seen(add_hand_chains(body, given), side, prefix, postures=13)
    seen[:3] = seen[:3, :1] + 1.3 * (seen[:3] - seen[:3, :1])  # stretched about the wrist
    missing = seen[:2].copy()
    missing[:, 7] = np.nan
    assert _same(hand_lengths_from_markers(np.concatenate([seen, missing]), side), given)


def test_no_complete_frame_gives_no_lengths():
    seen = np.full((3, 21, 3), np.nan)
    with pytest.raises(ValueError):
        hand_lengths_from_markers(seen, "right")


def _depth_first(model):
    """``model`` rebuilt in the order a URDF loads in, depth first: each hand's
    joints right after its wrist, the body's other joints after them."""
    copy, ids = pin.Model(), {0: 0}

    def add(parent):
        for child in (j for j in range(1, model.njoints) if model.parents[j] == parent):
            span = slice(model.idx_qs[child], model.idx_qs[child] + model.nqs[child])
            spin = slice(model.idx_vs[child], model.idx_vs[child] + model.nvs[child])
            ids[child] = copy.addJoint(ids[parent], model.joints[child], model.jointPlacements[child],
                                       model.names[child], model.effortLimit[spin],
                                       model.velocityLimit[spin], model.lowerPositionLimit[span],
                                       model.upperPositionLimit[span])
            add(child)
    add(0)
    return copy


def test_joints_are_found_by_name_in_any_order(model):
    # A model with hands from a URDF orders its joints otherwise: the same
    # values, placed by name, pose it the same.
    other = _depth_first(model)
    assert other.idx_qs[other.getJointId(HAND_JOINTS[0])] == other.idx_qs[other.getJointId("right_wrist_X")] + 1
    names = list(model.names)[1:]
    q = pin.neutral(model)
    q[7:] = np.random.default_rng(3).uniform(model.lowerPositionLimit[7:], model.upperPositionLimit[7:])
    moved = pin.neutral(other)
    moved[joint_indices(other, names)[0]] = q[joint_indices(model, names)[0]]
    data, other_data = model.createData(), other.createData()
    pin.forwardKinematics(model, data, q)
    pin.forwardKinematics(other, other_data, moved)
    for name in names:
        assert np.allclose(data.oMi[model.getJointId(name)].homogeneous,
                           other_data.oMi[other.getJointId(name)].homogeneous, atol=1e-12)
    iq, iv = joint_indices(model, HAND_JOINTS)
    assert len(iq) == len(iv) == len(HAND_JOINTS)
    with pytest.raises(ValueError, match="right_wrist_W"):
        joint_indices(model, ["right_wrist_W"])


@pytest.mark.parametrize("height, gender", [(1.60, "f"), (1.75, "m"), (1.95, "m")])
def test_a_persons_hand_is_as_long_as_their_models(body, height, gender):
    base, bones = chain_lengths(with_hands(body, height, gender), "right")["MIDDLE"]
    assert hand_length(height, gender) == pytest.approx(np.linalg.norm(base) + sum(bones))


def test_a_chains_lengths_are_read_from_the_model_whatever_built_it(body):
    # The model is the one source of the hand's lengths: built from the
    # person's height, given others, or loaded with its joints in another order.
    model = with_hands(body, 1.75, "m")
    length = 0.1014 * 1.75
    for side in ("right", "left"):
        assert _same(chain_lengths(model, side), default_hand_lengths(length, 0.47 * length))
    other = scale_hand_chains(pin.Model(model), OTHER)
    reordered = _depth_first(other)
    for name in HAND_MARKERS:
        frame = other.frames[other.getFrameId(name)]
        reordered.addFrame(pin.Frame(name, reordered.getJointId(other.names[frame.parentJoint]), 0,
                                     frame.placement, pin.FrameType.OP_FRAME))
    # OTHER is not in its own palm's frame, where the lengths come back: its
    # links and the distances between its digits' first joints do.
    distances = lambda lengths: [np.linalg.norm(np.subtract(lengths[a][0], lengths[b][0]))
                                 for a in DIGITS for b in DIGITS] + [np.linalg.norm(lengths[d][0]) for d in DIGITS]
    for side in ("right", "left"):
        for read in (chain_lengths(other, side), chain_lengths(reordered, side)):
            assert all(np.allclose(read[d][1], OTHER[d][1]) for d in DIGITS)
            assert np.allclose(distances(read), distances(OTHER))
        assert _same(chain_lengths(reordered, side), chain_lengths(other, side))


def _bones(hand):
    """Each digit's links, (5, 3, 3), wrist to tip."""
    return np.array([np.diff(hand[[0] + [1 + 4 * k + j for j in range(4)]], axis=0)[1:] for k in range(5)])


@pytest.mark.parametrize("side, prefix", [("right", "R"), ("left", "L")])
def test_a_hand_already_the_chains_comes_back_as_it_is(body, side, prefix):
    model = add_hand_chains(body, default_hand_lengths(0.17, 0.08))
    for hand in _seen(model, side, prefix, postures=5):
        assert np.allclose(retarget(hand, chain_lengths(model, side), side), hand - hand[0])


@pytest.mark.parametrize("side, prefix", [("right", "R"), ("left", "L")])
def test_a_hand_drawn_small_comes_back_at_the_chains_size(body, side, prefix):
    # The estimator draws a hand about 0.7 of a real one's size.
    model = add_hand_chains(body, default_hand_lengths(0.17, 0.08))
    for hand in _seen(model, side, prefix, postures=5):
        small = hand[0] + 0.7 * (hand - hand[0])
        assert np.allclose(retarget(small, chain_lengths(model, side), side), hand - hand[0])


@pytest.mark.parametrize("side, prefix", [("right", "R"), ("left", "L")])
def test_another_hand_keeps_its_palm_and_its_links_directions_at_the_chains_lengths(body, side, prefix):
    lengths = default_hand_lengths(0.17, 0.08)
    for hand in _seen(add_hand_chains(body, OTHER), side, prefix, postures=5):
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


@pytest.fixture(scope="module")
def drawn(model):
    """The body's visual model, and the one :func:`hand_visuals` makes of it."""
    visual_model = robex.human.HumanLoader(height=1.75, weight=70, gender="m").robot.visual_model
    return visual_model, hand_visuals(model, visual_model)


def _on_hands(model, visual_model):
    return [g for g in visual_model.geometryObjects if model.names[g.parentJoint].endswith("wrist_X")]


def test_the_hands_drawn_are_the_chains_and_the_rest_of_the_body_as_it_was(model, drawn):
    body, hands = drawn
    hand_meshes = [g.name for g in _on_hands(model, body)]
    kept = [g for g in body.geometryObjects if g.name not in hand_meshes]
    assert len(kept) == len(body.geometryObjects) - 2         # each hand was one mesh
    names = [g.name for g in hands.geometryObjects]
    for geometry in kept:
        same = hands.geometryObjects[names.index(geometry.name)]
        assert (same.parentJoint, same.parentFrame) == (geometry.parentJoint, geometry.parentFrame)
        assert same.placement.isApprox(geometry.placement)
        assert np.array_equal(same.geometry.vertices(), geometry.geometry.vertices())
    assert len(names) == len(set(names)) == len(kept) + 2 * 21  # a hand's 15 phalanges and its palm's 6 links
    colours = {model.names[g.parentJoint]: g.meshColor for g in _on_hands(model, body)}
    for geometry in hands.geometryObjects[len(kept):]:
        side = "right" if geometry.name.startswith("R") else "left"
        assert np.allclose(geometry.meshColor, colours[f"{side}_wrist_X"])


def _links(prefix):
    """A hand's links, the pairs of its markers each capsule spans."""
    links = [("HAND_WRIST", f"{digit}1") for digit in DIGITS] + [("INDEX1", "PINKY1")]
    links += [(f"{digit}{k}", f"{digit}{k + 1}") for digit in DIGITS for k in (1, 2, 3)]
    return [(prefix + start, prefix + end) for start, end in links]


def _from_segment(points, start, end):
    """Each point's distance to the segment start-end, and the direction from its nearest point."""
    axis = end - start
    along = np.clip((points - start) @ axis / (axis @ axis), 0, 1)
    away = points - (start + along[:, None] * axis)
    return np.linalg.norm(away, axis=1), away


@pytest.mark.parametrize("prefix", ["R", "L"])
def test_a_capsule_spans_each_link_of_the_hand_in_any_posture(model, drawn, prefix):
    _, hands = drawn
    rng = np.random.default_rng(2)
    for _ in range(5):
        q = pin.neutral(model)
        q[:3] = rng.uniform(-1, 1, 3)
        q[3:7] = pin.Quaternion(*rng.normal(size=4)).normalized().coeffs()
        q[7:] = rng.uniform(model.lowerPositionLimit[7:], model.upperPositionLimit[7:])
        data, placements = _frames(model, q), pin.GeometryData(hands)
        pin.updateGeometryPlacements(model, data, hands, placements)
        at = lambda name: data.oMf[model.getFrameId(name)].translation
        meshes = [((placements.oMg[i].rotation @ np.asarray(g.geometry.vertices()).T).T
                   + placements.oMg[i].translation, g.geometry)
                  for i, g in enumerate(hands.geometryObjects) if g.name.startswith(prefix)]
        radii = []
        for start, end in _links(prefix):
            spanning = []
            for vertices, shape in meshes:
                distance, away = _from_segment(vertices, at(start), at(end))
                if np.ptp(distance) < 1e-6:     # its every vertex as far from the link
                    spanning.append((vertices, shape, distance[0], away))
            assert len(spanning) == 1, (start, end)
            vertices, shape, radius, away = spanning[0]
            radii.append(radius)
            # It is drawn from its outside: its triangles face away from the link.
            triangles = np.array([[shape.tri_indices(i)[k] for k in range(3)] for i in range(shape.num_tris)])
            corners = vertices[triangles]
            normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            assert (np.sum(normals * away[triangles].mean(axis=1), axis=1) > 0).all()
        assert 0.004 < min(radii) and np.allclose(radii, radii[0])
