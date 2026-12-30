"""The hands of a calibrated person, fitted with the body.

:class:`HandFit` gives the body's model its hands, prepares each frame's hand
markers for the IK and weighs them, and reads the fingers' angles back.
:class:`~rtcosmik.pipeline.solver.HumanSolver` solves: one problem, the body's
joints and the fingers together.
"""
from collections import deque

import numpy as np
import pinocchio as pin

from rtcosmik.hands.stream import HAND_MARKERS
from rtcosmik.hands.touch import NO_TOUCH, THUMB_TIP, TIPS
from rtcosmik.human_model.hand_chain import (HAND_JOINTS, SIDES, chain_lengths, close,
                                             joint_indices, retarget, touching, with_hands)
from rtcosmik.ik.ocp_model import TOUCH_GAP

#: How long a hand seen again takes to weigh fully in the IK (s): its markers
#: weigh k / round(HAND_RAMP_SECONDS * fs) at the k-th camera frame since a frame
#: that did not see it, so a hand back from a dropout eases the fingers to where
#: the hand estimator now puts them. A hand seen at calibration weighs 1. A hand
#: lost keeps its last shape and loses its weight by the same steps, for one in
#: plain view is often lost for a few frames: dropped at once, it left the palm to
#: the body's landmarks, 25 deg away (median, a lab recording), and came back.
HAND_RAMP_SECONDS = 0.4

#: What the body's three hand landmarks (THU, MID, PIN) weigh in the IK while the
#: hand's own 21 joints weigh fully. They sit on the fingers, on a hand the model
#: keeps flat, and bend it 24 deg from the motion capture's; without them the
#: wrist's deviation and the elbow's flexion are worse. A compromise: 0.25 is
#: 0.2 deg better on COMFI (the 36 joints' mean), whose hands are small, and
#: 5 deg worse on the palm's orientation where they are close (OakInk2).
BODY_HAND_WEIGHT = 0.1

#: What the tips of a thumb and a finger that touch weigh more in the MHE (1 + this,
#: by :func:`~rtcosmik.human_model.hand_chain.touching`): alike, the hand's 21 joints
#: spread the error over the hand, and the tips miss each other.
TOUCH_WEIGHT = 12.0

#: What bringing together the tips of a thumb and a finger seen to touch
#: (:mod:`rtcosmik.hands.touch`) weighs in the MHE, next to a marker's 1. Without it
#: they stay 14 mm apart (a lab recording), though the markers have them meet
#: (:func:`~rtcosmik.human_model.hand_chain.close`).
MEET_WEIGHT = 60.0


class HandFit:
    """The hands' share of the IK of one calibrated body.

    A hand's markers count in the frames that had all 21 of its joints (the MHE:
    at those nodes of its horizon), weighed in over :data:`HAND_RAMP_SECONDS` once
    seen again and out once lost. Each hand is rebuilt at the model's lengths, with
    its own palm and links' directions, from the wrist it was seen at. The body's wrist
    landmarks place the wrist of a hand that is not: they weigh in the
    fit what the hand does not, since the forearm, which the wrist cannot turn about
    its axis, rolls with the hand. The body's three hand landmarks weigh down to
    :data:`BODY_HAND_WEIGHT`.

    :meth:`enter` moves the horizon onto :attr:`model`, at the calibration and
    after a gap. Then, each frame, the sample-by-sample IK takes :meth:`sample`;
    the MHE takes :meth:`append`, :meth:`weigh`, and :meth:`hold_unseen` once
    solved. :meth:`split` reads the solution.

    Args:
        body: the calibrated body's model.
        height, weight, gender: the person's.
        nodes: the horizon's length.
        fs: the frame rate (Hz).

    Attributes:
        model: the body's model with the hands' chains, the one the IK runs on.
        visual_model: its meshes.
        fingers: the latest finger angles
            (:data:`~rtcosmik.human_model.hand_chain.HAND_JOINTS`' order; a hand
            not seen keeps its last).
        rows: the hand markers' rows in the MHE's measurements (:meth:`bind`).
    """

    def __init__(self, body, height, weight, gender, nodes, fs):
        self.model, self.visual_model = with_hands(body, height, weight, gender)
        self.fingers = None
        self.rows = None
        self._nodes = nodes
        self._body_iq, self._body_iv = joint_indices(self.model, list(body.names)[1:])
        self._finger_iq, self._finger_iv = joint_indices(self.model, HAND_JOINTS)
        self._sides = [[name for name in HAND_MARKERS if name[0] == side] for side in "RL"]
        self._wrist_pairs = [(f"{prefix}WRI", f"{prefix}MWRI") for _, prefix in SIDES]
        self._body_hands = [(f"{prefix}THU", f"{prefix}MID", f"{prefix}PIN") for _, prefix in SIDES]
        self._lengths = [chain_lengths(self.model, side) for side, _ in SIDES]
        self._data = self.model.createData()
        self._ramp_frames = max(1, round(HAND_RAMP_SECONDS * fs))
        # The steps each hand's weight is at, and its last shape (_rebuilt).
        self._since = np.full(2, np.inf)
        self._shapes = [None, None]

    # -- the horizon and the solution --------------------------------------

    def enter(self, body_x, body_u, frame, fingers):
        """The body's horizon ``body_x``, ``body_u`` moved onto :attr:`model`: the
        body's state at the body's joints, the fingers at ``fingers`` and still,
        every node's markers ``frame``'s. Returns the states, the controls and the
        window of frames."""
        model, nodes = self.model, self._nodes
        # The first-frame fit leaves CasADi matrices.
        body_x, body_u = np.array(body_x, dtype=float), np.array(body_u, dtype=float)
        body_nq = len(self._body_iq)
        x = np.zeros((model.nq + model.nv, nodes))
        x[self._body_iq] = body_x[:body_nq]
        x[model.nq + self._body_iv] = body_x[body_nq:]
        x[self._finger_iq] = np.asarray(fingers, dtype=float)[:, None]
        u = np.zeros((model.nv, nodes))
        u[self._body_iv] = body_u
        self._shapes = [None, None]               # a hand of before a gap is not let go of after it
        window = deque([self._rebuilt(frame, x[:model.nq, -1])] * nodes, maxlen=nodes)
        self._since[~np.array(self._seen(window[-1]))] = 0
        self._ramps = deque([self._weights()] * nodes, maxlen=nodes)
        self._touches = deque([(NO_TOUCH, NO_TOUCH)] * nodes, maxlen=nodes)
        self._node_weights = None
        self.fingers = np.array(fingers, dtype=float)
        return x, u, window

    def split(self, state):
        """The body's configuration in ``state``, a configuration of :attr:`model`;
        the fingers' angles go to :attr:`fingers`."""
        self.fingers = state[self._finger_iq]
        return state[self._body_iq]

    # -- the sample-by-sample IK -------------------------------------------

    def start(self, q, frame):
        """What this IK starts from: the body's configuration ``q`` with the
        fingers at :attr:`fingers`, in :attr:`model`, and ``frame`` with its hands."""
        full = pin.neutral(self.model)
        full[self._body_iq] = q
        full[self._finger_iq] = self.fingers
        return full, self._rebuilt(frame, full)

    def sample(self, frame, posture, tracked, advance=1):
        """The next ``frame`` with its hands, and the markers to fit in it: the
        body's ``tracked`` ones and those of the hands it saw. ``posture``: the
        previous configuration of :attr:`model`; ``advance``: the camera frames since
        the previous call."""
        weights = self._ramp(frame, advance)
        frame = self._rebuilt(frame, posture)
        frame = self._eased(frame, posture, weights)
        # No weights here: a hand's wrist landmarks count until it weighs fully.
        left_out = {name for pair, weight in zip(self._wrist_pairs, weights)
                    if weight == 1 for name in pair}
        return frame, [name for name in tracked if name not in left_out] + [
            name for names, seen in zip(self._sides, self._seen(frame)) if seen for name in names]

    # -- the MHE -----------------------------------------------------------

    def bind(self, markers):
        """Find the hands' markers, and the body's landmarks of the hands, among the
        MHE's ``markers``."""
        self._hand_columns, self._wrist_columns, self._body_hand_columns = (
            [[markers.index(name) for name in names] for names in sides]
            for sides in (self._sides, self._wrist_pairs, self._body_hands))
        self.rows = np.concatenate([3 * markers.index(name) + np.arange(3) for name in HAND_MARKERS])

    def append(self, frame, posture, advance=1, touches=None):
        """The next ``frame`` with its hands, for the horizon's newest node.
        ``posture``: the previous configuration of :attr:`model`; ``advance``: the
        camera frames since the previous call; ``touches``: the finger each thumb
        touches in it (``Hands.touches``), None for none: both are turned to meet
        (:func:`~rtcosmik.human_model.hand_chain.close`), or the solver would close the
        gap by the last joints alone, bent 44 deg."""
        self._ramps.append(self._ramp(frame, advance))
        self._touches.append(touches or (NO_TOUCH, NO_TOUCH))
        frame = self._rebuilt(frame, posture)
        for names, (finger, weight) in zip(self._sides, self._touches[-1]):
            if weight and np.isfinite(frame[names[0]]).all():
                frame.update(zip(names, close([frame[name] for name in names], finger, weight, TOUCH_GAP)))
        return frame

    def weigh(self, ik, window):
        """Weigh in ``ik``, the MHE's solver, each hand's markers at each node of
        ``window``, the horizon's frames, as its frame did
        (:meth:`_ramp`): 0 where it saw none and none was being let go of; the
        body's two wrist landmarks of its side weigh the rest, up to 1, and its
        three hand landmarks :meth:`_body_hand_weight`. Returns which hands each
        node has, (N, 2). The tips of a thumb and a finger that touch weigh more
        (:data:`TOUCH_WEIGHT`); those of a touch seen in the worn camera's image are
        brought together (:data:`MEET_WEIGHT`)."""
        seen = np.array([self._seen(frame) for frame in window])
        ramps = np.array(self._ramps)
        weights = np.ones((len(window), len(ik.markers)))
        meet = np.zeros((len(window), len(ik.touch_pairs)))
        for side, (columns, wrist, landmarks) in enumerate(zip(self._hand_columns, self._wrist_columns,
                                                               self._body_hand_columns)):
            ramp = ramps[:, side:side + 1]
            weights[:, columns] = ramp
            for node in np.flatnonzero(seen[:, side]):
                thumb, *tips = [window[node][name] for name in self._sides[side][4::4]]
                near = touching(thumb, np.array(tips))
                weights[node, columns[4::4]] *= 1 + TOUCH_WEIGHT * np.r_[near.max(), near]
            for node, touches in enumerate(self._touches):
                finger, weight = touches[side]
                if weight:
                    pair = columns[THUMB_TIP], columns[TIPS[finger]]
                    meet[node, ik.touch_pairs.index(pair)] = weight * MEET_WEIGHT * ramp[node, 0]
            weights[:, wrist] = 1 - ramp
            weights[:, landmarks] = self._body_hand_weight(ramp)
        every = np.hstack([weights, meet])
        if self._node_weights is None or not np.array_equal(every, self._node_weights):
            ik.set_node_marker_weights(weights)
            ik.set_node_touches(meet)
            self._node_weights = every
        return seen

    def hold_unseen(self, x, u, seen):
        """Keep, still, in the horizon's states ``x`` and controls ``u``, the fingers
        of a hand that no node has (``seen``: (N, 2)) where they were: nothing measures them, and fatrop's
        barrier would draw them towards the middle of their range."""
        per_hand = len(HAND_JOINTS) // 2
        for side in np.flatnonzero(~seen.any(axis=0)):
            hand = slice(side * per_hand, (side + 1) * per_hand)
            x[self._finger_iq[hand]] = self.fingers[hand, None]
            x[self.model.nq + self._finger_iv[hand]] = 0.0
            u[self._finger_iv[hand]] = 0.0

    # -- a frame's hands ---------------------------------------------------

    def _ramp(self, frame, advance):
        """Count ``frame`` as given to the solver, ``advance`` camera frames after
        the previous one: as many steps up for a hand it saw, down for a hand it
        did not; returns the hands' weights then
        (:meth:`_weights`)."""
        seen = self._seen(self._with_markers(frame))
        for side, shape in enumerate(self._shapes):
            if seen[side]:
                self._since[side] += advance
            elif shape is None:                   # none to let go of
                self._since[side] = 0
            else:
                self._since[side] = max(min(self._since[side], self._ramp_frames) - advance, 0)
        return self._weights()

    def _weights(self):
        """Each hand's weight, the right hand's then the left's: its steps
        (:meth:`_ramp`) over round(:data:`HAND_RAMP_SECONDS` x fs), up to 1."""
        return np.minimum(1.0, self._since / self._ramp_frames)

    def _seen(self, frame):
        """Whether ``frame`` had all of each hand's joints, the right hand's then the left's."""
        return [all(np.isfinite(frame[name]).all() for name in names) for names in self._sides]

    @staticmethod
    def _with_markers(frame):
        """``frame`` with every hand marker, NaN for those it lacks."""
        return {**frame, **{name: np.asarray(frame.get(name, np.full(3, np.nan)), dtype=float)
                            for name in HAND_MARKERS}}

    def _rebuilt(self, frame, posture):
        """``frame`` with every hand marker, NaN for those it lacks, and each hand
        it saw rebuilt at the chain's lengths (:func:`retarget`), its wrist where
        it saw it, or one lost that still weighs something as it was last seen, its
        wrist at the model's: the frame's two wrist landmarks' midpoint plus the
        model's offset from them to its hand's wrist marker in ``posture``, a
        configuration of :attr:`model` (the previous one)."""
        frame = self._with_markers(frame)
        model, data = self.model, self._data
        pin.framesForwardKinematics(model, data, np.asarray(posture, dtype=float).flatten())
        at = lambda name: data.oMf[model.getFrameId(name)].translation
        weights = self._weights()
        for i, ((side, _), names, landmarks, lengths) in enumerate(zip(
                SIDES, self._sides, self._wrist_pairs, self._lengths)):
            joints = np.array([frame[name] for name in names])
            if np.isfinite(joints).all():
                self._shapes[i] = retarget(joints, lengths, side)
                wrist = joints[0]
            elif self._shapes[i] is None or weights[i] == 0:
                continue
            else:
                wrist = (np.mean([frame[name] for name in landmarks], axis=0)
                         + at(names[0]) - np.mean([at(name) for name in landmarks], axis=0))
            frame.update(zip(names, wrist + self._shapes[i]))
        return frame

    def _eased(self, frame, posture, weights):
        """``frame`` with each hand's markers its weight (``weights``) of the way
        from where :attr:`model` in ``posture`` has them to where ``frame``
        has them: the sample-by-sample IK fits a frame all the way, and only a
        hand's markers move its fingers, so a weight in its cost would not slow
        them. The body's landmarks of that hand likewise, for their weight
        (:meth:`_body_hand_weight`), which this IK has no other place for."""
        model, data = self.model, self._data
        pin.framesForwardKinematics(model, data, np.asarray(posture, dtype=float).flatten())
        frame = dict(frame)
        for joints, landmarks, weight in zip(self._sides, self._body_hands, weights):
            for names, share in ((joints, weight), (landmarks, self._body_hand_weight(weight))):
                if 0 < share < 1:
                    for name in names:
                        at = data.oMf[model.getFrameId(name)].translation
                        frame[name] = at + share * (frame[name] - at)
        return frame

    @staticmethod
    def _body_hand_weight(weight):
        """What the body's three hand landmarks weigh next to a hand weighing
        ``weight``: from 1 down to :data:`BODY_HAND_WEIGHT`."""
        return 1 - (1 - BODY_HAND_WEIGHT) * weight
