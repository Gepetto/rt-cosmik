"""The human model, its calibration, and the per-frame IK, in one place.

Every entry point that turns markers into joint angles needs the same sequence:
build the model for the subject, scale and register it against the first frame,
solve once to calibrate, then solve every frame after that. That sequence used
to be copy-pasted into the offline script, the online pipeline process and the
ROS bridge, so a change to the IK API broke whichever copies were not updated
together. :class:`HumanSolver` owns it once; callers keep only what is genuinely
theirs -- reading frames, drawing, publishing, saving.
"""

import logging
from collections import deque

import numpy as np
import pinocchio as pin
import example_robot_data as robex

from rtcosmik.hands.stream import HAND_MARKERS
from rtcosmik.human_model.hand_chain import (HAND_JOINTS, SIDES, chain_lengths, hand_visuals,
                                             joint_indices, retarget, with_hands)
from rtcosmik.human_model.model_utils import (
    scale_human_model, mks_registration, recalibrate_marker_frames_in_joint_space,
    apply_joint_locks, unobserved_joints)
from rtcosmik.ik.ik import RT_IK, RT_SWIKA_FATROP, RT_SWIKA_ACADOS
from rtcosmik.ik import ocp_model
from rtcosmik.ik.shoulder_branch import BranchReseed, HOLD_SECONDS

LOGGER = logging.getLogger(__name__)

#: Solves of a trial's first frame, each anchored on the last: the anchor's pull
#: on the weakly observed DoF halves at each.
START_PASSES = 5

#: How long a hand seen again takes to weigh fully in the IK (s): its markers
#: weigh k / round(HAND_RAMP_SECONDS * fs) in the k-th frame seen since a frame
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


class HumanSolver:
    """Calibrate a human model to a subject, then solve its pose each frame.

    Typical use::

        solver = HumanSolver(settings)
        for markers in stream:                 # markers: name -> (3,) position
            q = solver.solve(markers)          # calibrates on the first call

    ``solve`` calibrates on the first frame and tracks on every one after, so a
    caller does not have to carry a ``first_sample`` flag. The model, its data
    and the visual/collision models are exposed for callers that draw or export
    them; they only exist once the first frame has been seen. After a gap in
    the tracking, :meth:`start_trial` restarts it on a frame without
    recalibrating.

    Args:
        settings: the RT-COSMIK settings object.
        gender: subject gender, defaulting to ``settings.human_gender``.
        height: subject height in metres, defaulting to ``settings.human_height``.
        weight: subject weight in kg, defaulting to ``settings.human_weight``
            when that exists.
        logger: optional logger.
        hands: fit the hands' joints too, whatever the IK: each frame's markers
            may then hold the hand markers
            (:data:`~rtcosmik.hands.stream.HAND_MARKERS`), NaN or absent for a
            hand not seen; a hand's markers count in the frames that had all 21
            of its joints (the MHE: at those nodes of its horizon), weighed in
            over :data:`HAND_RAMP_SECONDS` once seen again and out once lost, each hand
            rebuilt at the model's lengths, with its own palm and links'
            directions, at the model's wrist where the body's wrist landmarks
            put it (:meth:`_hand_frame`). Those landmarks then only place the
            wrist: they weigh in the fit what the hand does not, since the
            forearm, which the wrist cannot turn about its axis, rolls with the
            hand. The body's three hand landmarks weigh down to
            :data:`BODY_HAND_WEIGHT`. The IK then
            runs on the body model with the hands' chains (:attr:`hand_model`);
            the configuration returned stays the body's (:attr:`model`), the
            fingers' angles go to :attr:`fingers`. The body is calibrated as
            without hands.
    """

    def __init__(self, settings, gender=None, height=None, weight=None, logger=None,
                 hands=False):
        self.settings = settings
        self.gender = gender if gender is not None else settings.human_gender
        self.height = height if height is not None else settings.human_height
        if weight is not None:
            self.weight = weight
        else:
            self.weight = getattr(settings, "human_weight", None)
        self.logger = logger or LOGGER

        self.model = None
        self.data = None
        self.visual_model = None
        self.collision_model = None
        self.calibrated = False
        self.hands = hands
        # With hands, once calibrated: the model the IK runs on, its meshes
        # (hand_visuals), and the latest finger angles (HAND_JOINTS' order; a
        # hand not seen keeps its last).
        self.hand_model = None
        self.hand_visual_model = None
        self.fingers = None

        self._ik = None
        self._reseed = None
        self._x = None
        self._u = None
        self._window = None
        # The first-frame fit's solver, posture and markers, to start a trial.
        self._seed_ik = None
        self._seed_q = None
        self._seed_markers = None
        # For fit_residual: its own data, so callers' self.data is left alone.
        self._fit_data = None
        self._tracked_frames = None

    # -- properties -------------------------------------------------------

    @property
    def joint_names(self):
        """Model joint names, or an empty list before calibration."""
        return list(self.model.names) if self.model is not None else []

    # -- public API -------------------------------------------------------

    def solve(self, mks_dict):
        """Return the configuration ``q`` that best matches this frame's markers.

        Calibrates the model on the first call, tracks on every later one.
        """
        if not self.calibrated:
            return self.calibrate(mks_dict)
        return self.step(mks_dict)

    def calibrate(self, mks_dict):
        """Build and calibrate the model against one frame, returning its ``q``.

        Both IK types start from the same first-frame fit
        (:meth:`_fit_first_frame`), so they differ only in how later frames are
        tracked. With ``settings.shoulder_reseed``, every later frame then moves
        a shoulder pinned on a joint limit to its other angle triple
        (:class:`~rtcosmik.ik.shoulder_branch.BranchReseed`).
        """
        ik_type = self.settings.ik_type
        if ik_type not in ("sbs", "mhe"):
            raise ValueError(
                "Invalid ik type, should be sbs (sample by sample) or mhe "
                "(moving horizon estimation)")
        self.hand_model = self.hand_visual_model = None     # the body is calibrated without hands
        human = robex.human.HumanLoader(
            height=self.height, weight=self.weight, gender=self.gender).robot
        self.model = human.model
        self.collision_model = human.collision_model
        self.visual_model = human.visual_model

        # Before the scaling and the fit. The moving-horizon solvers take the
        # limits from this model at calibration, so a lock regenerates nothing.
        locked = self.settings.locked_joints
        if locked:
            apply_joint_locks(self.model, locked)
            self.logger.info(f"[MODEL] locked {len(locked)} DoF: {', '.join(locked)}")

        self.model = scale_human_model(
            self.model, mks_dict, gender=self.gender, subject_height=self.height)
        self.model = mks_registration(
            self.model, mks_dict, gender=self.gender, subject_height=self.height)
        unobserved = unobserved_joints(self.model, self.settings.keys_to_track_list, locked)
        if unobserved:
            self.logger.warning(
                "[MODEL] no tracked marker on the segment of these joints or further "
                "down the chain, so the marker cost does not move them: "
                f"{', '.join(unobserved)}. Lock them (settings.locked_joints) or "
                "track a marker beyond them; see docs/inverse-kinematics.md, "
                "\"Tracking fewer landmarks\".")

        q = self._fit_first_frame(mks_dict)
        if self.hands:
            self._add_hands()
            self._enter_hands(mks_dict, np.zeros(len(HAND_JOINTS)))
        if ik_type == "sbs":
            self._init_sbs(q, mks_dict)
        else:
            self._ik = self._build_mhe_solver()
        self._reseed = self._branch_reseed()

        self.data = self.model.createData()
        self._fit_data = self.model.createData()
        self._tracked_frames = [self.model.getFrameId(marker)
                                for marker in self.settings.keys_to_track_list]
        self.calibrated = True
        self.logger.info("[INFO] Model calibration finished, ready to process...")
        return q

    def start_trial(self, mks_dict):
        """Restart the tracking on a trial's first frame, keeping the calibration.

        For the calibrated subject after a gap in the tracking, or in a new
        recording: the scaled model, its marker frames, the joint locks and the
        tracking solver are kept. The calibration posture is moved onto this
        frame's markers, then the horizon is filled with this frame and settled
        over ``START_PASSES`` solves of the first-frame fit, so the trial need
        not start in the calibration posture. The next frames are tracked from
        there. Another subject needs :meth:`calibrate`.

        Returns:
            np.ndarray: the frame's configuration ``q``.
        """
        if not self.calibrated:
            raise RuntimeError("HumanSolver.start_trial called before calibrate")
        settings = self.settings
        markers = self._seed_ik.markers
        centre = lambda frame: np.mean([frame[marker] for marker in markers], axis=0)
        self._x = np.zeros((self.model.nq + self.model.nv, settings.N))
        self._x[:self.model.nq] = self._seed_q[:, None]
        self._x[:3] += (centre(mks_dict) - centre(self._seed_markers))[:, None]
        self._u = np.zeros((self.model.nv, settings.N))
        self._window = deque([mks_dict] * settings.N, maxlen=settings.N)
        measurements = np.array(
            [np.hstack([mks_dict[marker] for marker in markers])] * settings.N).T
        # The fit ran before the marker frames were recalibrated.
        self._seed_ik.set_model_params(self.model)
        for _ in range(START_PASSES):
            x, u = self._seed_ik.solve(self._x, self._u, measurements, self._x[:, -1],
                                       settings.cost_weights, settings.dt)
            self._x, self._u = self._solved(x, u)
        if self.hand_model is not None:           # the fingers as the gap left them
            self._enter_hands(mks_dict, self.fingers)
        # A shoulder held before the gap is not held after it.
        self._reseed = self._branch_reseed()
        if self._reseed is not None:
            self._reseed(self._x, self._u)
        q = self._newest()
        if settings.ik_type == "sbs":
            self._init_sbs(q, mks_dict)
        return q

    def fit_residual(self, q, mks_dict):
        """How far the model in posture ``q`` is from this frame's tracked markers.

        Returns:
            float: the root mean square, over ``settings.keys_to_track_list``, of
            the distance in metres between each marker of the model and its
            measurement in ``mks_dict``.
        """
        if not self.calibrated:
            raise RuntimeError("HumanSolver.fit_residual called before calibrate")
        pin.framesForwardKinematics(self.model, self._fit_data, np.asarray(q, dtype=float))
        model = np.array([self._fit_data.oMf[frame].translation
                          for frame in self._tracked_frames])
        measured = np.array([mks_dict[marker] for marker in self.settings.keys_to_track_list])
        return float(np.sqrt(np.mean(np.sum((model - measured) ** 2, axis=1))))

    def step(self, mks_dict):
        """Solve one frame against the calibrated model."""
        if not self.calibrated:
            raise RuntimeError("HumanSolver.step called before calibrate")
        if self.settings.ik_type == "sbs":
            if self.hand_model is not None:       # a hand counts in the frames that saw it
                weights = self._ramp_hands(mks_dict)
                mks_dict = self._hand_frame(mks_dict, self._ik._q0)
                mks_dict = self._eased(mks_dict, self._ik._q0, weights)
                # No weights here: a hand's wrist landmarks count until it weighs fully.
                left_out = {name for pair, weight in zip(self._wrist_pairs, weights)
                            if weight == 1 for name in pair}
                self._ik._keys_to_track_list = [
                    name for name in self.settings.keys_to_track_list if name not in left_out] + [
                    name for names, seen in zip(self._hand_sides, self._seen_hands(mks_dict))
                    if seen for name in names]
            self._ik._dict_m = mks_dict
            q = self._ik.solve_ik_sample_quadprog()
            if self._reseed is not None:
                q = self._reseed.posture(q)
            self._ik._q0 = q
            return self._split(q)
        return self._solve_mhe(mks_dict)

    # -- calibration internals -------------------------------------------

    def _fit_first_frame(self, mks_dict):
        """Fit the posture of the first frame by the MHE, pulled toward the zero
        posture, then move each marker onto its measurement in that posture."""
        settings = self.settings
        self._reseed = None                       # the fit itself is never re-seeded
        self._ik = RT_SWIKA_FATROP(self.model, settings.keys_to_track_list,
                                   settings.N)
        self._x = np.zeros((self.model.nq + self.model.nv, settings.N))
        self._x[6, :] = 1
        self._u = np.zeros((self.model.nv, settings.N))
        self._window = deque(maxlen=settings.N)
        for _ in range(settings.N):
            self._window.append(mks_dict)

        q = self._solve_mhe(mks_dict, append=False)

        self.model = recalibrate_marker_frames_in_joint_space(
            self.model, q, mks_dict, settings.marker_names)
        self._seed_ik, self._seed_q, self._seed_markers = self._ik, np.array(q), mks_dict
        return q

    def _branch_reseed(self):
        """A new shoulder branch re-seed, or None when settings.shoulder_reseed is off."""
        if not self.settings.shoulder_reseed:
            return None
        return BranchReseed(self._state_model, round(HOLD_SECONDS * self.settings.fs))

    @property
    def _state_model(self):
        """The model of the horizon's state: with the hands' chains once they are fitted."""
        return self.model if self.hand_model is None else self.hand_model

    def _add_hands(self):
        """Give the calibrated body its hands (:attr:`hand_model`, drawn by
        :attr:`hand_visual_model`), and find both models' joints and the hands'
        markers in it, by name."""
        self.hand_model = with_hands(self.model, self.height, self.gender)
        self.hand_visual_model = hand_visuals(self.hand_model, self.visual_model)
        self._body_iq, self._body_iv = joint_indices(self.hand_model, list(self.model.names)[1:])
        self._finger_iq, self._finger_iv = joint_indices(self.hand_model, HAND_JOINTS)
        self._hand_sides = [[name for name in HAND_MARKERS if name[0] == side] for side in "RL"]
        self._wrist_pairs = [(f"{prefix}WRI", f"{prefix}MWRI") for _, prefix in SIDES]
        self._body_hands = [(f"{prefix}THU", f"{prefix}MID", f"{prefix}PIN") for _, prefix in SIDES]
        self._hand_lengths = [chain_lengths(self.hand_model, side) for side, _ in SIDES]
        self._hand_data = self.hand_model.createData()
        self._ramp_frames = max(1, round(HAND_RAMP_SECONDS * self.settings.fs))
        # The steps each hand's weight is at, and its last shape (_hand_frame).
        self._hand_since = np.full(2, np.inf)
        self._hand_shapes = [None, None]

    def _ramp_hands(self, frame):
        """Count ``frame`` as given to the solver: a step up for a hand it saw,
        one down for a hand it did not; returns the hands' weights then
        (:meth:`_hand_weights`)."""
        seen = self._seen_hands(self._with_hand_markers(frame))
        for side, shape in enumerate(self._hand_shapes):
            if seen[side]:
                self._hand_since[side] += 1
            elif shape is None:                   # none to let go of
                self._hand_since[side] = 0
            else:
                self._hand_since[side] = max(min(self._hand_since[side], self._ramp_frames) - 1, 0)
        return self._hand_weights()

    def _hand_weights(self):
        """Each hand's weight, the right hand's then the left's: its steps
        (:meth:`_ramp_hands`) over round(:data:`HAND_RAMP_SECONDS` x fs), up to 1."""
        return np.minimum(1.0, self._hand_since / self._ramp_frames)

    def _seen_hands(self, frame):
        """Whether ``frame`` had all of each hand's joints, the right hand's then the left's."""
        return [all(np.isfinite(frame[name]).all() for name in names) for names in self._hand_sides]

    def _split(self, state):
        """The body's configuration in ``state``, a configuration of the IK's
        model; with hands, the fingers' angles go to :attr:`fingers`."""
        if self.hand_model is None:
            return state
        self.fingers = state[self._finger_iq]
        return state[self._body_iq]

    def _full(self, q):
        """The body's configuration ``q`` with the fingers at :attr:`fingers`, in :attr:`hand_model`."""
        full = pin.neutral(self.hand_model)
        full[self._body_iq] = q
        full[self._finger_iq] = self.fingers
        return full

    def _enter_hands(self, frame, fingers):
        """Move the horizon onto :attr:`hand_model`: the body's state at the body's
        joints, the fingers at ``fingers`` and still, every node's markers ``frame``'s."""
        model, nodes = self.hand_model, self.settings.N
        # The first-frame fit leaves CasADi matrices.
        body_x, body_u = np.array(self._x, dtype=float), np.array(self._u, dtype=float)
        self._x = np.zeros((model.nq + model.nv, nodes))
        self._x[self._body_iq] = body_x[:self.model.nq]
        self._x[model.nq + self._body_iv] = body_x[self.model.nq:]
        self._x[self._finger_iq] = np.asarray(fingers, dtype=float)[:, None]
        self._u = np.zeros((model.nv, nodes))
        self._u[self._body_iv] = body_u
        self._hand_shapes = [None, None]          # a hand of before a gap is not let go of after it
        self._window = deque([self._hand_frame(frame, self._x[:model.nq, -1])] * nodes, maxlen=nodes)
        self._hand_since[~np.array(self._seen_hands(self._window[-1]))] = 0
        self._ramps = deque([self._hand_weights()] * nodes, maxlen=nodes)
        self._node_weights = None
        self.fingers = np.array(fingers, dtype=float)

    @staticmethod
    def _with_hand_markers(frame):
        """``frame`` with every hand marker, NaN for those it lacks."""
        return {**frame, **{name: np.asarray(frame.get(name, np.full(3, np.nan)), dtype=float)
                            for name in HAND_MARKERS}}

    def _hand_frame(self, frame, posture):
        """``frame`` with every hand marker, NaN for those it lacks, and each hand
        it saw rebuilt at the chain's lengths (:func:`retarget`), or one lost that
        still weighs something as it was last seen, its wrist at the
        model's: the frame's two wrist landmarks' midpoint plus the model's
        offset from them to its hand's wrist marker in ``posture``, a
        configuration of :attr:`hand_model` (the previous one)."""
        frame = self._with_hand_markers(frame)
        model, data = self.hand_model, self._hand_data
        pin.framesForwardKinematics(model, data, np.asarray(posture, dtype=float).flatten())
        at = lambda name: data.oMf[model.getFrameId(name)].translation
        weights = self._hand_weights()
        for i, ((side, _), names, landmarks, lengths) in enumerate(zip(
                SIDES, self._hand_sides, self._wrist_pairs, self._hand_lengths)):
            joints = np.array([frame[name] for name in names])
            if np.isfinite(joints).all():
                self._hand_shapes[i] = retarget(joints, lengths, side)
            elif self._hand_shapes[i] is None or weights[i] == 0:
                continue
            wrist = (np.mean([frame[name] for name in landmarks], axis=0)
                     + at(names[0]) - np.mean([at(name) for name in landmarks], axis=0))
            frame.update(zip(names, wrist + self._hand_shapes[i]))
        return frame

    def _eased(self, frame, posture, weights):
        """``frame`` with each hand's markers its weight (``weights``) of the way
        from where :attr:`hand_model` in ``posture`` has them to where ``frame``
        has them: the sample-by-sample IK fits a frame all the way, and only a
        hand's markers move its fingers, so a weight in its cost would not slow
        them. The body's landmarks of that hand likewise, for their weight
        (:meth:`_body_hand_weight`), which this IK has no other place for."""
        model, data = self.hand_model, self._hand_data
        pin.framesForwardKinematics(model, data, np.asarray(posture, dtype=float).flatten())
        frame = dict(frame)
        for joints, landmarks, weight in zip(self._hand_sides, self._body_hands, weights):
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

    def _weigh_hands(self):
        """Weigh each hand's markers at each node as its frame did
        (:meth:`_ramp_hands`): 0 where it saw none and none was being let go of; the
        body's two wrist landmarks of its side weigh the rest, up to 1, and its
        three hand landmarks :meth:`_body_hand_weight`. Returns which hands each
        node has, (N, 2)."""
        seen = np.array([self._seen_hands(frame) for frame in self._window])
        ramps = np.array(self._ramps)
        weights = np.ones((len(self._window), len(self._ik.markers)))
        for side, (columns, wrist, landmarks) in enumerate(zip(self._hand_columns, self._wrist_columns,
                                                               self._body_hand_columns)):
            ramp = ramps[:, side:side + 1]
            weights[:, columns] = ramp
            weights[:, wrist] = 1 - ramp
            weights[:, landmarks] = self._body_hand_weight(ramp)
        if self._node_weights is None or not np.array_equal(weights, self._node_weights):
            self._ik.set_node_marker_weights(weights)
            self._node_weights = weights
        return seen

    def _hold_unseen(self, seen):
        """Keep, still, the fingers of a hand that no node of the horizon has
        (``seen``: (N, 2)) where they were: nothing measures them, and fatrop's
        barrier would draw them towards the middle of their range."""
        per_hand = len(HAND_JOINTS) // 2
        for side in np.flatnonzero(~seen.any(axis=0)):
            hand = slice(side * per_hand, (side + 1) * per_hand)
            self._x[self._finger_iq[hand]] = self.fingers[hand, None]
            self._x[self.hand_model.nq + self._finger_iv[hand]] = 0.0
            self._u[self._finger_iv[hand]] = 0.0

    def _init_sbs(self, q, mks_dict):
        keys = list(self.settings.keys_to_track_list)
        if self.hand_model is not None:
            q, keys = self._full(q), keys + list(HAND_MARKERS)
            mks_dict = self._hand_frame(mks_dict, q)
        omega = {key: 1 for key in keys}
        self._ik = RT_IK(self._state_model, mks_dict, q, keys, self.settings.dt, omega)
        self._ik._q0 = q

    def _build_mhe_solver(self):
        """The steady-state MHE solver, on whichever backend is configured.

        Both backends solve the same problem and share a ``solve`` signature, so
        they are interchangeable here.

        The OCP is parameterized by the subject's geometry, so a pre-generated
        artefact (``scripts/python/core/run_ocp_codegen.py``) is reused and the
        subject applied as parameters -- milliseconds instead of the 20-40 s
        regeneration this used to cost every time a new person was calibrated.
        Without a matching artefact it generates one for this subject, which is
        the old behaviour.
        """
        settings = self.settings
        if self.hands and settings.N > 2:
            # Measured with acados: 3.6 ms a frame at 2 nodes, 35 ms at 10.
            self.logger.warning(
                f"[IK] the hands with a {settings.N}-node horizon: the IK takes about ten "
                "times as long at 10 nodes as at 2 (the budget preset). A long horizon "
                "is not advised with hands.")
        directory = ocp_model.backend_dir(settings.mhe_backend, settings, hands=self.hands)
        solver, source = self._resolve_mhe_solver(directory)
        # Built for every estimated marker; the others are weighted out.
        solver.set_tracked_markers(list(settings.keys_to_track_list)
                                   + (list(HAND_MARKERS) if self.hands else []))
        if self.hands:
            self._hand_columns, self._wrist_columns, self._body_hand_columns = (
                [[solver.markers.index(name) for name in names] for names in sides]
                for sides in (self._hand_sides, self._wrist_pairs, self._body_hands))
            self._hand_rows = np.concatenate([3 * solver.markers.index(name) + np.arange(3)
                                              for name in HAND_MARKERS])
        self._log_mhe_configuration(solver, source)
        return solver

    def _resolve_mhe_solver(self, directory):
        """Build the solver and say, in words, where its OCP came from.

        The OCP is built for every estimated marker (``marker_names``), so the
        generated one serves any ``keys_to_track_list``.
        """
        settings = self.settings
        model = self._state_model
        keys = list(settings.marker_names) + (list(HAND_MARKERS) if self.hands else [])
        options = ocp_model.profile_options(settings.mhe_backend,
                                            settings.mhe_profile)

        if settings.mhe_backend == "acados":
            try:
                solver = RT_SWIKA_ACADOS(
                    model, keys, settings.N, settings.dt, build=False,
                    export_dir=directory,
                    acados_source_dir=settings.acados_source_dir,
                    solver_options=options)
                solver.set_model_params(model)
                return solver, f"pre-generated, reused from {directory}"
            except (RuntimeError, FileNotFoundError, OSError) as exc:
                self.logger.warning(
                    f"[WARN] Generating the acados OCP for this subject ({exc}). "
                    "Run scripts/python/core/run_ocp_codegen.py to avoid this.")
            solver = RT_SWIKA_ACADOS(
                model, keys, settings.N, settings.dt,
                export_dir=directory,
                acados_source_dir=settings.acados_source_dir,
                solver_options=options)
            return solver, f"COMPILED FOR THIS SUBJECT into {directory}"

        if settings.ik_code == "c":
            try:
                _, _, _, joint_ids, frame_ids = ocp_model.parameterize(model, keys)
                ocp_model.check_manifest(
                    directory,
                    # dt is a runtime input for fatrop, so it is not part of
                    # the artefact's identity.
                    ocp_model.describe(
                        model, keys, settings.N, None, True,
                        joint_ids, frame_ids,
                        solver_options={**RT_SWIKA_FATROP.DEFAULT_SOLVER_OPTIONS,
                                        **options},
                        node_weights=self.hands, unit_quaternion=True),
                    "fatrop")
                solver = RT_SWIKA_FATROP(
                    model, keys, settings.N, code="c",
                    export_dir=directory, solver_options=options, node_weights=self.hands)
                solver.load_compiled()
                solver.set_model_params(model)
                return solver, f"pre-compiled, {solver.library_path()}"
            except (RuntimeError, FileNotFoundError, OSError) as exc:
                self.logger.warning(
                    f"[WARN] Falling back to the Python fatrop OCP ({exc}). Run "
                    "scripts/python/core/run_ocp_codegen.py --backend fatrop.")

        solver = RT_SWIKA_FATROP(
            model, keys, settings.N, code="python",
            export_dir=directory, solver_options=options, node_weights=self.hands)
        return solver, ("CasADi function built for this subject -- NOT the "
                        "compiled OCP (set ik_code='c' to use it)")

    @staticmethod
    def _describe_iterations(solver):
        """How many SQP iterations this solver will actually take.

        SQP_RTI performs exactly one by construction and ignores
        ``nlp_solver_max_iter`` -- measured: 4.88 ms at 50 versus 4.78 ms at 1,
        i.e. within noise. Reporting the inherited 50 would suggest a knob worth
        turning when there is none.
        """
        options = getattr(solver, "_solver_options", {})
        if options.get("nlp_solver_type") == "SQP_RTI":
            return "1 (SQP_RTI, fixed by the solver type)"
        return str(options.get("nlp_solver_max_iter")
                   or options.get("max_iter") or "solver default")

    def _log_mhe_configuration(self, solver, source):
        """Everything defining the IK, in one banner.

        Messages are pre-formatted rather than passed printf-style: the ROS
        bridge hands in an rclpy logger, whose ``info(message, **kwargs)`` takes
        no positional format arguments and would raise TypeError.

        Printed unconditionally on every path. The Python fatrop path used to
        return silently, so a run with ``ik_code='python'`` was indistinguishable
        from one using the compiled OCP.
        """
        settings = self.settings
        backend = settings.mhe_backend
        weights = list(settings.cost_weights)
        lines = [
            f"profile   : {settings.mhe_profile}   -> "
            f"{ocp_model.profile_options(backend, settings.mhe_profile)}",
            f"backend   : {backend}"
            + (f"   ik_code={settings.ik_code}" if backend == "fatrop" else ""),
            f"OCP       : {source}",
            f"horizon   : N={settings.N} nodes, dt={settings.dt:.4f} s "
            f"({(settings.N - 1) * settings.dt:.3f} s window)"
            + ("   [dt baked in]" if backend == "acados" else "   [dt is a runtime input]"),
            f"iterations: {self._describe_iterations(solver)}",
            f"model     : nq={self._state_model.nq} nv={self._state_model.nv}, "
            f"{len(settings.keys_to_track_list)} of {len(solver.markers)} markers tracked, "
            f"{getattr(solver, 'n_params', '?')} geometry parameters",
            f"cost      : markers={weights[0]:g} state={weights[1]:g} "
            f"control={weights[2]:g}",
            f"subject   : height={self.height:.2f} m weight={self.weight:.1f} kg "
            f"gender={self.gender}",
        ]
        for line in lines:
            self.logger.info(f"[IK] {line}")

    def _solve_mhe(self, mks_dict, append=True):
        settings = self.settings
        hands = self.hand_model is not None
        if append:
            if hands:
                self._ramps.append(self._ramp_hands(mks_dict))
                mks_dict = self._hand_frame(mks_dict, self._x[:self.hand_model.nq, -1])
            self._window.append(mks_dict)
        if hands:
            seen = self._weigh_hands()
        # The markers of the OCP in use: the tracked ones for the first-frame
        # fit, every estimated one for the steady solver, which weights them.
        measurements = np.array([
            np.hstack([frame[marker] for marker in self._ik.markers])
            for frame in self._window]).T
        if hands:                                 # weighed 0 where missing, but numbers
            measurements[self._hand_rows] = np.nan_to_num(measurements[self._hand_rows])

        self._x, self._u = self._ik.solve(
            self._x, self._u, measurements, self._x[:, -1],
            settings.cost_weights, settings.dt)
        self._x, self._u = self._solved(self._x, self._u)
        if self._reseed is not None:
            self._reseed(self._x, self._u)        # rewrites the window in place
        if hands:
            self._hold_unseen(seen)

        q = pin.neutral(self.model)
        q[:] = self._newest()
        return q

    @staticmethod
    def _solved(x, u):
        """A solver's trajectory as arrays (fatrop returns CasADi matrices), the
        pelvis quaternions back to length 1. Nothing held the horizon's first one
        there (pinocchio's integrate normalises the next ones, to first order):
        with two nodes it drifted, the pelvis's rotation stretched to follow the
        landmarks, up to 163 deg off on COMFI once normalised."""
        x, u = np.array(x, dtype=float), np.array(u, dtype=float)
        x[3:7] /= np.linalg.norm(x[3:7], axis=0)
        return x, u

    def _newest(self):
        """The body's configuration at the horizon's newest node; with hands, the
        fingers' angles there go to :attr:`fingers`."""
        return self._split(np.array(self._x[:self._state_model.nq, -1], dtype=float).flatten())
