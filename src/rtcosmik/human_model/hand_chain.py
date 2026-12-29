"""Each hand's fingers, as a kinematic chain under the body model's hand.

The chain is example-robot-data's human model with hands: twenty degrees of
freedom a hand, right after its wrist in ``q``. A joint's axis is in its name, Z
for flexion and X for abduction: the thumb's carpometacarpal (CMC) flexion and
abduction, its metacarpophalangeal (MCP) and interphalangeal (IP) flexion; each
finger's MCP flexion and abduction, its proximal and distal interphalangeal
(PIP, DIP) flexion. The palm is rigid, in the body's hand segment
(``*_wrist_X``), whose frame the chain's frames follow: X palmar, Y proximal,
Z = X x Y (the person's right: radial on the right hand, ulnar on the left).
A marker frame sits at each of the hand estimator's joints
(:data:`~rtcosmik.hands.stream.HAND_MARKERS`).
"""
import numpy as np
import pinocchio as pin

from rtcosmik.hands.stream import FINGERS, HAND_MARKERS

SIDES = (("right", "R"), ("left", "L"))
#: Each digit's joints, from the palm.
DIGIT_JOINTS = {"THUMB": ("cmc_Z", "cmc_X", "mcp_Z", "ip_Z")}
DIGIT_JOINTS.update({finger: ("mcp_Z", "mcp_X", "pip_Z", "dip_Z")
                     for finger in FINGERS[1:]})
#: The hands' joints, the right hand's then the left's: the order of the finger
#: angles wherever they are apart from ``q``.
HAND_JOINTS = tuple(f"{side}_{finger.lower()}_{joint}" for side, _ in SIDES
                    for finger in FINGERS for joint in DIGIT_JOINTS[finger])
_MOTIONS = {"Z": "Flexion_Extension", "X": "Abduction_Adduction"}
#: Their columns in joint_angles.csv, named as the body's (COMFI's), in radians.
FINGER_ANGLES = tuple(f"{side.capitalize()}_{finger.capitalize()}_{joint.upper()}_{_MOTIONS[motion]}[rad]"
                      for side, finger, joint, motion in (name.split("_") for name in HAND_JOINTS))

#: The hands' proportions, those the hand estimator (FAH) sees: each digit's first joint
#: in the right hand's frame, from the wrist, and its three links, in hand lengths
#: (:func:`hand_length`). FAH's joints are not a bone's ends: its knuckles are 16 mm
#: farther from the wrist, and its fingers shorter, than example-robot-data's, from a CT
#: study; at those, the model's fingertips stood 11 mm from where they are seen, and at
#: these 7. They are a lab recording's, within 4 mm of the eight people's of OakInk2, all
#: alike. The index and little fingers' x / y are equal: the palm's plane holds Z.
HAND_SHAPE = {
    "THUMB": ((0.111, -0.135, 0.151), (0.182, 0.162, 0.202)),
    "INDEX": ((0.035, -0.518, 0.137), (0.181, 0.127, 0.140)),
    "MIDDLE": ((0.0, -0.557, 0.0), (0.172, 0.130, 0.141)),
    "RING": ((0.002, -0.485, -0.139), (0.154, 0.133, 0.136)),
    "PINKY": ((0.028, -0.4144, -0.243), (0.105, 0.102, 0.108)),
}

#: The left hand is the right one's mirror image across its frame's XY plane.
_MIRROR = np.diag([1.0, 1.0, -1.0])


#: Each digit's joints among the estimator's 21 a hand (the wrist first).
_DIGIT_MARKERS = {digit: [1 + 4 * k + j for j in range(4)] for k, digit in enumerate(FINGERS)}


def hand_lengths_from_markers(hands, side):
    """The lengths of the ``side`` hand seen in ``hands``: (n, 21, 3), its joints
    in the estimator's order, frame by frame, in any frame (a camera's, the world).

    ``{digit: (base, bones)}``: ``base`` the (3,) position of the digit's first
    joint in the right hand's frame (:func:`_palm_frame`), a left hand mirrored
    to a right one, ``bones`` the lengths of its three links; their medians over
    the frames that have all the hand's joints. Raises ValueError when none does.
    """
    if side not in ("right", "left"):
        raise ValueError(f"side {side!r}: 'right' or 'left'")
    hands = np.asarray(hands, dtype=float)
    hands = hands[np.isfinite(hands).all(axis=(1, 2))]
    if not len(hands):
        raise ValueError("no frame has all of the hand's joints")
    if side == "left":
        hands = hands @ _MIRROR  # a left hand's mirror image is a right hand
    first = {digit: [] for digit in FINGERS}
    for joints in hands - hands[:, :1]:
        frame = _palm_frame(*(joints[_DIGIT_MARKERS[digit][0]] for digit in ("INDEX", "MIDDLE", "PINKY")))
        for digit in FINGERS:
            first[digit].append(frame.T @ joints[_DIGIT_MARKERS[digit][0]])
    links = {digit: np.linalg.norm(np.diff(hands[:, _DIGIT_MARKERS[digit]], axis=1), axis=2)
             for digit in FINGERS}
    return {digit: (np.median(first[digit], axis=0), tuple(np.median(links[digit], axis=0)))
            for digit in FINGERS}


def chain_lengths(model, side):
    """The lengths (:func:`hand_lengths_from_markers`) of ``model``'s ``side``
    hand chain, read from its marker frames by name."""
    prefix = "R" if side == "right" else "L"
    data = model.createData()
    pin.framesForwardKinematics(model, data, pin.neutral(model))
    joints = [data.oMf[model.getFrameId(name)].translation for name in HAND_MARKERS if name[0] == prefix]
    return hand_lengths_from_markers([joints], side)


#: The thumb goes where it was seen from a fingertip: fully nearer than this, not at
#: all farther than that (m). Tips that touch are 1.5 to 2.5 cm apart for the estimator.
TOUCH = (0.025, 0.05)


def touching(thumb, tips):
    """How much the ``thumb``'s tip (3,) is at each of the fingers' ``tips`` (n, 3):
    1 nearer than :data:`TOUCH`'s first distance, 0 from its second on, NaN unseen."""
    return np.clip((TOUCH[1] - np.linalg.norm(tips - thumb, axis=1)) / (TOUCH[1] - TOUCH[0]), 0.0, 1.0)


def retarget(joints, lengths, side):
    """The estimator's ``side`` hand ``joints`` (21, 3) rebuilt with the chain's
    ``lengths`` (:func:`chain_lengths`), from its wrist (row 0 at the origin).

    The palm keeps the hand's orientation (:func:`_palm_frame`), each digit's
    first joint where ``lengths`` puts it in that frame, each next joint along
    the hand's own link at the chain's length: the estimator's directions, the
    person's size. Other proportions move the fingertips from each other, so a thumb
    that touches a finger would miss it, by 7 mm (a lab recording): near a fingertip
    (:data:`TOUCH`) the thumb is bent to where the
    estimator has it from there.
    """
    mirror = _MIRROR if side == "left" else np.eye(3)
    joints = np.asarray(joints, dtype=float)
    hand = (joints - joints[0]) @ mirror  # a left hand's mirror image is a right hand
    frame = _palm_frame(*(hand[_DIGIT_MARKERS[digit][0]] for digit in ("INDEX", "MIDDLE", "PINKY")))
    rebuilt = np.zeros_like(hand)
    for digit in FINGERS:
        markers = _DIGIT_MARKERS[digit]
        base, bones = lengths[digit]
        rebuilt[markers[0]] = frame @ np.asarray(base, dtype=float)
        for k, length in enumerate(bones):
            link = hand[markers[k + 1]] - hand[markers[k]]
            rebuilt[markers[k + 1]] = rebuilt[markers[k]] + length * link / np.linalg.norm(link)
    middle = _DIGIT_MARKERS["MIDDLE"]
    size = sum(lengths["MIDDLE"][1]) / np.linalg.norm(np.diff(hand[middle], axis=0), axis=1).sum()
    tips, thumb = [_DIGIT_MARKERS[digit][-1] for digit in FINGERS[1:]], _DIGIT_MARKERS["THUMB"]
    seen = size * (hand[thumb[-1]] - hand[tips])
    near = touching(np.zeros(3), seen)
    if near.any():
        missed = near ** 2 @ (rebuilt[tips] + seen - rebuilt[thumb[-1]]) / near.sum()
        rebuilt[thumb[1:]] += np.arange(1, 4)[:, None] / 3 * missed
    return rebuilt @ mirror


def close(hand, finger, share, gap):
    """``hand`` (21, 3) with the thumb and ``finger`` (0 for the index to 3 for the little
    one) each turned as a whole about its first joint, ``share`` (0 to 1) of the way to
    where their tips are ``gap`` apart, each going half: a finger reaches the thumb from
    its knuckle, not by its last joint."""
    hand = np.array(hand, dtype=float)
    thumb, digit = _DIGIT_MARKERS["THUMB"], _DIGIT_MARKERS[FINGERS[1 + finger]]
    apart = hand[digit[-1]] - hand[thumb[-1]]
    move = share / 2 * (1 - gap / max(np.linalg.norm(apart), 1e-6)) * apart
    for markers, by in ((thumb, move), (digit, -move)):
        base, links = hand[markers[0]], hand[markers[1:]] - hand[markers[0]]
        turn = pin.Quaternion.FromTwoVectors(links[-1], links[-1] + by).matrix()
        hand[markers[1:]] = base + links @ turn.T
    return hand


def _palm_frame(index, middle, pinky):
    """A right hand's frame, from its index, middle and little fingers' MCPs
    (from the wrist): Y from the middle finger's MCP to the wrist, X from the
    palm plane (the wrist and the index and little fingers' MCPs), palmar."""
    proximal = -middle / np.linalg.norm(middle)
    normal = np.cross(index, pinky)
    palmar = normal - normal @ proximal * proximal
    palmar /= np.linalg.norm(palmar)
    return np.column_stack([palmar, proximal, np.cross(palmar, proximal)])


def with_hands(model, height, weight, gender):
    """The calibrated body ``model`` with its hands, and its meshes:
    ``(model, visual_model)``.

    example-robot-data's model of that person with hands, sized from their
    height, with the estimator's proportions (:data:`HAND_SHAPE`), given the body's
    joint placements, limits and marker frames, and a marker frame at each of the
    hand estimator's joints. The one place a body
    gets its hands, for the solver and the generated solvers alike.
    """
    import example_robot_data as robex

    human = robex.human.HumanLoader(height=height, weight=weight, gender=gender, hands=True).robot
    full, joints = human.model, list(model.names)[1:]
    for name in joints:
        full.jointPlacements[full.getJointId(name)] = model.jointPlacements[model.getJointId(name)]
    here, there = joint_indices(model, joints)[0], joint_indices(full, joints)[0]
    full.lowerPositionLimit[there] = model.lowerPositionLimit[here]
    full.upperPositionLimit[there] = model.upperPositionLimit[here]
    for frame in model.frames:
        if frame.type == pin.FrameType.OP_FRAME:
            _add_marker(full, frame.name, full.getJointId(model.names[frame.parentJoint]), frame.placement)
    _shape_hands(full, human.visual_model, hand_length(height, gender))
    for side, prefix in SIDES:
        _add_marker(full, f"{prefix}HAND_WRIST", full.getJointId(f"{side}_wrist_X"))
        for digit in FINGERS:
            # The estimator's joints 1-3 at the digit's joint centres (the
            # abduction shares the flexion's), 4 at its tip.
            flexion, _, *others = (full.getJointId(f"{side}_{digit.lower()}_{joint}")
                                   for joint in DIGIT_JOINTS[digit])
            for k, joint in enumerate((flexion, *others), start=1):
                _add_marker(full, f"{prefix}{digit}{k}", joint)
            tip = full.frames[full.getFrameId(f"{side}_{digit.lower()}_tip")]
            _add_marker(full, f"{prefix}{digit}4", tip.parentJoint, tip.placement)
    return full, human.visual_model


def _shape_hands(model, visual_model, size):
    """Give ``model``'s hands :data:`HAND_SHAPE` at ``size`` (m), and their meshes with them."""
    wrists = [model.getJointId(f"{side}_wrist_X") for side, _ in SIDES]
    palm = np.linalg.norm(model.jointPlacements[model.getJointId("right_middle_mcp_Z")].translation)
    stretch = {wrist: size * np.linalg.norm(HAND_SHAPE["MIDDLE"][0]) / palm for wrist in wrists}
    for wrist, (side, _) in zip(wrists, SIDES):
        for digit, (base, bones) in HAND_SHAPE.items():
            first, abduction, second, third = (model.getJointId(f"{side}_{digit.lower()}_{joint}")
                                               for joint in DIGIT_JOINTS[digit])
            base = size * np.array(base)
            model.jointPlacements[first].translation = _MIRROR @ base if side == "left" else base
            tip = model.getFrameId(f"{side}_{digit.lower()}_tip")
            placement = model.frames[tip].placement
            stretch[third] = size * bones[2] / np.linalg.norm(placement.translation)
            model.frames[tip].placement = pin.SE3(placement.rotation, stretch[third] * placement.translation)
            for joint, link, bone in ((second, abduction, bones[0]), (third, second, bones[1])):
                along = model.jointPlacements[joint].translation
                stretch[link] = size * bone / np.linalg.norm(along)
                model.jointPlacements[joint].translation = stretch[link] * along
    for geometry in visual_model.geometryObjects:
        if geometry.parentJoint in stretch:
            # A bone gets longer, along Y; the palm as wide too, its thickness kept.
            wide = stretch[geometry.parentJoint] if geometry.parentJoint in wrists else 1.0
            geometry.meshScale = geometry.meshScale * np.array([1.0, stretch[geometry.parentJoint], wide])
            # The mesh was loaded already scaled, which the viewer draws; RViz reads the scale.
            geometry.geometry = pin.hppfcl.MeshLoader().load(geometry.meshPath, geometry.meshScale)


def hand_length(height, gender):
    """How long (m) that person's hand is in :func:`with_hands`, from the wrist
    to the middle finger's tip, joint after joint."""
    import example_robot_data as robex

    placements = robex.human.HumanLoader.get_dict_finger_placements(height, gender)
    return float(sum(np.linalg.norm(xyz) for name, xyz in placements.items()
                     if name.startswith("right_middle_")))


def joint_indices(model, names):
    """Where the joints ``names`` sit in ``model``'s configuration and velocity:
    ``(iq, iv)``, index arrays in the order of ``names``.

    By name, because the hands move the body's joints in ``q``: each hand's
    come right after its wrist.

    Raises:
        ValueError: ``model`` has no joint of one of ``names``; the error names it.
    """
    unknown = [name for name in names if not model.existJointName(name)]
    if unknown:
        raise ValueError(f"the model has no joint {', '.join(unknown)}")
    joints = [model.joints[model.getJointId(name)] for name in names]
    return (np.concatenate([np.arange(j.idx_q, j.idx_q + j.nq) for j in joints]),
            np.concatenate([np.arange(j.idx_v, j.idx_v + j.nv) for j in joints]))


def _add_marker(model, name, joint, placement=pin.SE3.Identity()):
    """A marker frame ``name`` at ``placement`` in ``joint``'s frame, by default its centre."""
    model.addFrame(pin.Frame(name, joint, model.getFrameId(model.names[joint]),
                             placement, pin.FrameType.OP_FRAME), False)
