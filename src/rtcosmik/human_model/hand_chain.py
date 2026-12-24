"""Each hand's fingers, as a kinematic chain under the body model's hand.

Twenty degrees of freedom a hand, after the body's, so a body configuration
keeps its place at the start of ``q``: the thumb's carpometacarpal (CMC) flexion
and abduction, its metacarpophalangeal (MCP) and interphalangeal (IP) flexion;
each finger's MCP flexion and abduction, its proximal and distal interphalangeal
(PIP, DIP) flexion. The palm is rigid, in the body's hand segment
(``*_wrist_X``), whose frame the chain's frames follow: X palmar, Y proximal,
Z = X x Y (the person's right: radial on the right hand, ulnar on the left).
A marker frame sits at each of the hand estimator's joints
(:data:`~rtcosmik.hands.stream.HAND_MARKERS`).
"""
import hppfcl
import numpy as np
import pinocchio as pin

from rtcosmik.hands.stream import FINGERS, HAND_MARKERS

SIDES = (("right", "R"), ("left", "L"))
#: Each digit's joints, from the palm.
DIGIT_JOINTS = {"THUMB": ("cmc_flexion", "cmc_abduction", "mcp_flexion", "ip_flexion")}
DIGIT_JOINTS.update({finger: ("mcp_flexion", "mcp_abduction", "pip_flexion", "dip_flexion")
                     for finger in FINGERS[1:]})
#: The hands' joints in ``q``, the right hand's then the left's.
HAND_JOINTS = tuple(f"{side}_{finger.lower()}_{joint}" for side, _ in SIDES
                    for finger in FINGERS for joint in DIGIT_JOINTS[finger])
_MOTIONS = {"flexion": "Flexion_Extension", "abduction": "Abduction_Adduction"}
#: Their columns in joint_angles.csv, named as the body's (COMFI's), in radians.
FINGER_ANGLES = tuple(f"{side.capitalize()}_{finger.capitalize()}_{joint.upper()}_{_MOTIONS[motion]}[rad]"
                      for side, finger, joint, motion in (name.split("_") for name in HAND_JOINTS))

#: Each joint's clinical range, in degrees. The thumb's CMC abduction, -10 to 70
#: from the palm's plane, is given from its zero (:data:`THUMB_NEUTRAL_DEG`), where
#: the metacarpal is already 48 deg out of that plane.
LIMITS_DEG = {"THUMB": ((-45, 50), (-58, 22), (-15, 60), (-25, 90)),
              **{finger: ((-40, 95), (-25, 25), (-5, 115), (-25, 90)) for finger in FINGERS[1:]}}

#: "A linkage representation of the human hand skeletal system
#: using CT hand scan images", Applied Sciences 2021, 11(13), 5857 (15 male hands).
#: Table 3: each digit's first joint (the thumb's CMC, a finger's MCP) from the
#: wrist joint centre, x along the distal wrist crease (ulnar) and z dorsal in
#: hand breadths (the ring and little fingers' z in hand lengths), y towards the
#: middle finger's MCP in hand lengths. Table 2: the three links after it, in
#: hand lengths (the thumb's metacarpal, proximal and distal phalanges; a
#: finger's proximal, middle and distal phalanges).
DIGIT_BASES = {"THUMB": ((-0.261, "HB"), (0.110, "HL"), (-0.225, "HB")),
               "INDEX": ((-0.264, "HB"), (0.461, "HL"), (0.0, "HL")),
               "MIDDLE": ((0.0, "HB"), (0.458, "HL"), (0.0, "HL")),
               "RING": ((0.208, "HB"), (0.421, "HL"), (-0.028, "HL")),
               "PINKY": ((0.403, "HB"), (0.380, "HL"), (-0.054, "HL"))}
DIGIT_BONES = {"THUMB": (0.233, 0.179, 0.137), "INDEX": (0.231, 0.128, 0.109),
               "MIDDLE": (0.258, 0.151, 0.116), "RING": (0.241, 0.145, 0.118),
               "PINKY": (0.192, 0.100, 0.105)}


#: The thumb's CMC at q = 0, from the third metacarpal: Buchholz & Armstrong
#: 1992 (J Biomech 25(2), p. 150) after Cooney et al. 1981, the trapezium's axes
#: "flexed 48 deg, abducted 38 deg and pronated (rotated medially) 80 deg", in
#: that model's frame (x distal, y dorsal, z ulnar on the right hand) and order,
#: [D] = Ry(abduction) Rz(flexion) Rx(axial rotation). The paper leaves the
#: signs to anatomy: abducted radially, flexed palmarly (a negative angle there),
#: pronated, the pad turned towards the fingers.
THUMB_NEUTRAL_DEG = {"abduction": 38.0, "flexion": -48.0, "rotation": -80.0}
#: That model's axes (x distal, y dorsal, z ulnar) in the right hand's frame.
_BUCHHOLZ = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
#: The left hand is the right one's mirror image across its frame's XY plane.
_MIRROR = np.diag([1.0, 1.0, -1.0])


def default_hand_lengths(hand_length, hand_breadth):
    """A hand of this length and breadth (m), as the CT study's regressions give it.

    ``{digit: (base, bones)}``: ``base`` the (3,) position of the digit's first
    joint in the right hand's frame, ``bones`` the lengths of its three links.
    That frame's Y runs along the third metacarpal, its X from the palm plane
    (the wrist and the index and little fingers' MCPs): the study's frame,
    turned about the third metacarpal by about ten degrees.
    """
    size = {"HL": hand_length, "HB": hand_breadth}
    bases = {}
    for digit in FINGERS:
        ulnar, distal, dorsal = (k * size[unit] for k, unit in DIGIT_BASES[digit])
        bases[digit] = np.array([-dorsal, -distal, -ulnar])
    frame = _palm_frame(bases["INDEX"], bases["MIDDLE"], bases["PINKY"])
    return {digit: (frame.T @ bases[digit], tuple(k * hand_length for k in DIGIT_BONES[digit]))
            for digit in FINGERS}


#: Each digit's joints among the estimator's 21 a hand (the wrist first).
_DIGIT_MARKERS = {digit: [1 + 4 * k + j for j in range(4)] for k, digit in enumerate(FINGERS)}


def hand_lengths_from_markers(hands, side):
    """The lengths (:func:`scale_hand_chains`) of the ``side`` hand seen in
    ``hands``: (n, 21, 3), its joints in the estimator's order, frame by frame,
    in any frame (a camera's, the world).

    As :func:`default_hand_lengths` gives them, a left hand mirrored to a right
    one: each link's length and each digit's first joint in the hand's frame,
    their medians over the frames that have all the hand's joints. Raises
    ValueError when none does.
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
    """The lengths (:func:`default_hand_lengths`) of ``model``'s ``side`` hand
    chain, read from its marker frames by name, whatever built the model."""
    prefix = "R" if side == "right" else "L"
    data = model.createData()
    pin.framesForwardKinematics(model, data, pin.neutral(model))
    joints = [data.oMf[model.getFrameId(name)].translation for name in HAND_MARKERS if name[0] == prefix]
    return hand_lengths_from_markers([joints], side)


def retarget(joints, lengths, side):
    """The estimator's ``side`` hand ``joints`` (21, 3) rebuilt with the chain's
    ``lengths`` (:func:`chain_lengths`), from its wrist (row 0 at the origin).

    The palm keeps the hand's orientation (:func:`_palm_frame`), each digit's
    first joint where ``lengths`` puts it in that frame, each next joint along
    the hand's own link at the chain's length: the estimator's directions, the
    person's size.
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
    return rebuilt @ mirror


def _palm_frame(index, middle, pinky):
    """A right hand's frame, from its index, middle and little fingers' MCPs
    (from the wrist): Y from the middle finger's MCP to the wrist, X from the
    palm plane (the wrist and the index and little fingers' MCPs), palmar."""
    proximal = -middle / np.linalg.norm(middle)
    normal = np.cross(index, pinky)
    palmar = normal - normal @ proximal * proximal
    palmar /= np.linalg.norm(palmar)
    return np.column_stack([palmar, proximal, np.cross(palmar, proximal)])


def _thumb_neutral():
    """The right thumb's CMC frame at q = 0 in the right hand's frame."""
    rotation = pin.utils.rotate
    angles = {name: np.radians(value) for name, value in THUMB_NEUTRAL_DEG.items()}
    buchholz = (rotation("y", angles["abduction"]) @ rotation("z", angles["flexion"])
                @ rotation("x", angles["rotation"]))
    return _BUCHHOLZ @ buchholz @ _BUCHHOLZ.T


#: The hand's length per height (m/m) of example-robot-data's human model, its
#: hand segment's, by gender.
HAND_LENGTH_PER_HEIGHT = {"f": 0.0989, "m": 0.1014}
#: The hand's breadth per length at which the CT study's two tables agree: its
#: index MCP (Table 3: -0.264 breadths, 0.461 lengths) is then the 0.476
#: lengths from the wrist of Table 2.
BREADTH_PER_LENGTH = 0.47


def with_hands(model, height, gender):
    """A copy of the body ``model`` with both hands' chains, sized for a person
    of this ``height`` (m) and ``gender`` (``"f"``, otherwise male) until their
    own hands size them (:func:`scale_hand_chains`).

    The one place a model gets its hands, for the solver and the generated OCP
    alike; a body model that comes with them would only need its hand markers.
    """
    return add_hand_chains(model, _hand_lengths(height, gender))


def hand_length(height, gender):
    """How long (m) that person's hand is in :func:`with_hands`, from the wrist
    to the middle finger's tip, joint after joint."""
    base, bones = _hand_lengths(height, gender)["MIDDLE"]
    return float(np.linalg.norm(base) + sum(bones))


def _hand_lengths(height, gender):
    length = HAND_LENGTH_PER_HEIGHT["f" if gender == "f" else "m"] * height
    return default_hand_lengths(length, BREADTH_PER_LENGTH * length)


def add_hand_chains(model, lengths):
    """A copy of the body ``model`` with both hands' chains, sized by ``lengths``
    (:func:`default_hand_lengths`; :func:`scale_hand_chains` resizes them)."""
    model = pin.Model(model)
    for side, prefix in SIDES:
        hand = model.getJointId(f"{side}_wrist_X")
        # The effort and speed bounds of the body's wrist, which the hand's
        # joints share.
        wrist = slice(model.idx_vs[hand], model.idx_vs[hand] + 1)
        effort, velocity = model.effortLimit[wrist].copy(), model.velocityLimit[wrist].copy()
        _add_marker(model, f"{prefix}HAND_WRIST", hand)
        for digit in FINGERS:
            # A finger abducts ulnarly, towards its frame's -Z on the right hand
            # and +Z on the left; the thumb, turned about its axis, palmarly,
            # towards its +Z on the right hand.
            abduction = (1.0 if side == "right" else -1.0) * (-1.0 if digit == "THUMB" else 1.0)
            # The estimator's joints 1-3 at the digit's joint centres (the
            # abduction shares the flexion's), 4 at its tip.
            markers = (1, None, 2, 3)
            parent = hand
            for joint, marker, limits in zip(DIGIT_JOINTS[digit], markers, LIMITS_DEG[digit]):
                axis = (pin.JointModelRevoluteUnaligned(abduction * np.array([1.0, 0.0, 0.0]))
                        if joint.endswith("abduction") else pin.JointModelRZ())
                lower, upper = np.radians(limits)
                parent = model.addJoint(parent, axis, pin.SE3.Identity(), f"{side}_{digit.lower()}_{joint}",
                                        effort, velocity, np.array([lower]), np.array([upper]))
                model.addJointFrame(parent)
                if marker:
                    _add_marker(model, f"{prefix}{digit}{marker}", parent)
            _add_marker(model, f"{prefix}{digit}4", parent)
    return scale_hand_chains(model, lengths)


def scale_hand_chains(model, lengths):
    """Size the hand chains of ``model`` (:func:`add_hand_chains`) by
    ``lengths``, in place. Returns ``model``."""
    for side, prefix in SIDES:
        mirror = _MIRROR if side == "left" else np.eye(3)
        for digit in FINGERS:
            base, bones = lengths[digit]
            first = mirror @ _thumb_neutral() @ mirror if digit == "THUMB" else np.eye(3)
            placements = (pin.SE3(first, mirror @ np.asarray(base, dtype=float)), pin.SE3.Identity(),
                          _along(bones[0]), _along(bones[1]))
            for joint, placement in zip(DIGIT_JOINTS[digit], placements):
                model.jointPlacements[model.getJointId(f"{side}_{digit.lower()}_{joint}")] = placement
            model.frames[model.getFrameId(f"{prefix}{digit}4")].placement = _along(bones[2])
    return model


def joint_indices(model, names):
    """Where the joints ``names`` sit in ``model``'s configuration and velocity:
    ``(iq, iv)``, index arrays in the order of ``names``.

    By name, so that a model ordering its joints otherwise reads the same:
    :func:`add_hand_chains` appends the hands' joints after the body's, a model
    with hands loaded from a URDF puts each hand's right after its wrist.

    Raises:
        ValueError: ``model`` has no joint of one of ``names``; the error names it.
    """
    unknown = [name for name in names if not model.existJointName(name)]
    if unknown:
        raise ValueError(f"the model has no joint {', '.join(unknown)}")
    joints = [model.joints[model.getJointId(name)] for name in names]
    return (np.concatenate([np.arange(j.idx_q, j.idx_q + j.nq) for j in joints]),
            np.concatenate([np.arange(j.idx_v, j.idx_v + j.nv) for j in joints]))


#: The capsules of :func:`hand_links`: their radius, a fraction of the
#: wrist's distance to the middle finger's base.
CAPSULE_PER_PALM = 0.08


def hand_links(model):
    """The links of the hands' chains of ``model`` (:func:`add_hand_chains`), as
    the capsules that draw them: ``[(name, joint, start, end, radius)]``, a
    capsule between two of its markers, whose names make its own, in the frame
    of the joint (an index) it moves with. A phalanx moves with its joint; the
    palm, from the wrist to each digit's base and across the knuckles, with the
    wrist.
    """
    data = model.createData()
    pin.framesForwardKinematics(model, data, pin.neutral(model))
    at = lambda name: data.oMf[model.getFrameId(name)].translation
    capsules = []
    for side, prefix in SIDES:
        wrist = model.getJointId(f"{side}_wrist_X")
        links = [("HAND_WRIST", f"{digit}1", wrist) for digit in FINGERS] + [("INDEX1", "PINKY1", wrist)]
        for digit in FINGERS:
            # Link k, from the digit's marker k to k + 1, moves with its joint k
            # (:func:`add_hand_chains` puts a marker at its joint's centre).
            joints = [model.getJointId(f"{side}_{digit.lower()}_{joint}") for joint in DIGIT_JOINTS[digit]]
            links += [(f"{digit}{k}", f"{digit}{k + 1}", joints[k]) for k in (1, 2, 3)]
        radius = CAPSULE_PER_PALM * np.linalg.norm(at(f"{prefix}MIDDLE1") - at(f"{prefix}HAND_WRIST"))
        for start, end, joint in links:
            start, end, inverse = prefix + start, prefix + end, data.oMi[joint].inverse()
            capsules.append((f"{start}_{end}", joint, inverse * at(start), inverse * at(end), radius))
    return capsules


def hand_visuals(model, visual_model):
    """A copy of the body's ``visual_model`` for ``model``, the body with its
    hands' chains (:func:`add_hand_chains`, which keeps the body's joints and
    frames where they were), each hand's mesh, a hand whose fingers do not
    bend, replaced by the chain's links (:func:`hand_links`), in the mesh's
    colour. A model that comes with hand meshes keeps its own.
    """
    wrists = {f"{side}_wrist_X" for side, _ in SIDES}
    visuals, colours = pin.GeometryModel(), {}
    for geometry in visual_model.geometryObjects:
        if model.names[geometry.parentJoint] in wrists:
            colours[geometry.parentJoint] = geometry.meshColor
        else:
            visuals.addGeometryObject(geometry)
    sides = {prefix: colours[model.getJointId(f"{side}_wrist_X")] for side, prefix in SIDES}
    for name, joint, start, end, radius in hand_links(model):
        visuals.addGeometryObject(pin.GeometryObject(
            name, joint, model.getFrameId(model.names[joint]), pin.SE3.Identity(),
            _capsule(start, end, radius), "", np.ones(3), False, sides[name[0]]))
    return visuals


def _capsule(start, end, radius, sides=12, rings=3):
    """A mesh of the capsule of ``radius`` around the segment ``start``-``end``,
    its triangles facing out."""
    axis = end - start
    z = axis / np.linalg.norm(axis)
    x = np.cross(z, (1.0, 0.0, 0.0) if abs(z[0]) < 0.9 else (0.0, 1.0, 0.0))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    # Circles of latitude, from the pole at start to the pole at end: a
    # hemisphere at each end, a cylinder between.
    circles = [(start, t) for t in np.linspace(-np.pi / 2, 0, rings + 1)[1:]]
    circles += [(end, t) for t in np.linspace(0, np.pi / 2, rings + 1)[:-1]]
    around = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    vertices = [start - radius * z]
    for centre, t in circles:
        vertices += [centre + radius * (np.sin(t) * z + np.cos(t) * (np.cos(a) * x + np.sin(a) * y))
                     for a in around]
    vertices.append(end + radius * z)
    at = lambda circle, k: 1 + circle * sides + k % sides
    last = len(vertices) - 1
    triangles = [(0, at(0, k + 1), at(0, k)) for k in range(sides)]
    for circle in range(len(circles) - 1):
        for k in range(sides):
            a, b, c, d = at(circle, k), at(circle, k + 1), at(circle + 1, k), at(circle + 1, k + 1)
            triangles += [(a, b, d), (a, d, c)]
    triangles += [(last, at(len(circles) - 1, k), at(len(circles) - 1, k + 1)) for k in range(sides)]
    mesh = hppfcl.BVHModelOBBRSS()
    mesh.beginModel(len(triangles), len(vertices))
    mesh.addVertices(np.array(vertices))
    mesh.addTriangles(np.array(triangles))
    mesh.endModel()
    return mesh


def _along(length):
    """``length`` distally along a segment, its frame's -Y."""
    return pin.SE3(np.eye(3), np.array([0.0, -length, 0.0]))


def _add_marker(model, name, joint):
    """A marker frame ``name`` at ``joint``'s centre (moved by :func:`scale_hand_chains`)."""
    model.addFrame(pin.Frame(name, joint, model.getFrameId(model.names[joint]),
                             pin.SE3.Identity(), pin.FrameType.OP_FRAME), False)
