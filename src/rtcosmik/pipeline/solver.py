"""The human model, its calibration, and the per-frame IK, in one place.

Every entry point that turns markers into joint angles needs the same sequence:
build the model for the subject, scale and register it against the first frame,
solve once to calibrate, then solve every frame after that. That sequence used
to be copy-pasted into the offline script, the live run and the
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
from rtcosmik.human_model.hand_chain import HAND_JOINTS
from rtcosmik.human_model.model_utils import (
    scale_human_model, mks_registration, recalibrate_marker_frames_in_joint_space,
    apply_joint_locks, unobserved_joints)
from rtcosmik.ik.ik import RT_IK, RT_SWIKA_FATROP, RT_SWIKA_ACADOS
from rtcosmik.ik import ocp_model
from rtcosmik.ik.shoulder_branch import BranchReseed, HOLD_SECONDS
from rtcosmik.pipeline.hand_fit import HandFit

LOGGER = logging.getLogger(__name__)

#: Solves of a trial's first frame, each anchored on the last: the anchor's pull
#: on the weakly observed DoF halves at each.
START_PASSES = 5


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
        hands: fit the hands' joints too, whatever the IK, in the same problem as
            the body's: each frame's markers may then hold the hand markers
            (:data:`~rtcosmik.hands.stream.HAND_MARKERS`), NaN or absent for a
            hand not seen; :class:`~rtcosmik.pipeline.hand_fit.HandFit` says how
            they count. The IK then runs on the body model with the hands' chains
            (:attr:`hand_model`); the configuration returned stays the body's
            (:attr:`model`), the fingers' angles go to :attr:`fingers`. The body is
            calibrated as without hands.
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
        self._hand_fit = None                     # with hands, once the body is calibrated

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
        self._judged = self._tracked_frames = None

    # -- properties -------------------------------------------------------

    @property
    def joint_names(self):
        """Model joint names, or an empty list before calibration."""
        return list(self.model.names) if self.model is not None else []

    @property
    def hand_model(self):
        """With hands, once calibrated: the model the IK runs on, the body's with
        the hands' chains; None otherwise."""
        return None if self._hand_fit is None else self._hand_fit.model

    @property
    def hand_visual_model(self):
        """The meshes of :attr:`hand_model`, or None."""
        return None if self._hand_fit is None else self._hand_fit.visual_model

    @property
    def fingers(self):
        """With hands, once calibrated: the latest finger angles (``HAND_JOINTS``'
        order; a hand not seen keeps its last); None otherwise."""
        return None if self._hand_fit is None else self._hand_fit.fingers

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
        self._hand_fit = None                     # the body is calibrated without hands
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
            self._hand_fit = HandFit(self.model, self.height, self.weight, self.gender,
                                     self.settings.N, self.settings.fs)
            self._x, self._u, self._window = self._hand_fit.enter(
                self._x, self._u, mks_dict, np.zeros(len(HAND_JOINTS)))
        if ik_type == "sbs":
            self._init_sbs(q, mks_dict)
        else:
            self._ik = self._build_mhe_solver()
        self._reseed = self._branch_reseed()

        self.data = self.model.createData()
        self._fit_data = self.model.createData()
        # With hands, the body's landmarks of them weigh little in the fit (HandFit), which
        # leaves them far, 6 to 11 cm on lab recordings: they would hide how well it fits.
        self._judged = [marker for marker in self.settings.keys_to_track_list
                        if self._hand_fit is None or marker[1:] not in ("THU", "MID", "PIN")]
        self._tracked_frames = [self.model.getFrameId(marker) for marker in self._judged]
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
        if self._hand_fit is not None:            # the fingers as the gap left them
            self._x, self._u, self._window = self._hand_fit.enter(
                self._x, self._u, mks_dict, self.fingers)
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
            float: the root mean square, over ``settings.keys_to_track_list`` (without
            the body's three landmarks of each hand when the hands are fitted), of
            the distance in metres between each marker of the model and its
            measurement in ``mks_dict``.
        """
        if not self.calibrated:
            raise RuntimeError("HumanSolver.fit_residual called before calibrate")
        pin.framesForwardKinematics(self.model, self._fit_data, np.asarray(q, dtype=float))
        model = np.array([self._fit_data.oMf[frame].translation
                          for frame in self._tracked_frames])
        measured = np.array([mks_dict[marker] for marker in self._judged])
        return float(np.sqrt(np.mean(np.sum((model - measured) ** 2, axis=1))))

    def step(self, mks_dict, advance=1, touches=None):
        """Solve one frame against the calibrated model. ``advance``: the camera
        frames since the previous one, for the hands' weights. ``touches``: with hands,
        the finger each thumb touches (``Hands.touches``; None: none), whose tips the
        moving-horizon IK brings together; the sample-by-sample one does not."""
        if not self.calibrated:
            raise RuntimeError("HumanSolver.step called before calibrate")
        if self.settings.ik_type == "sbs":
            if self._hand_fit is not None:
                mks_dict, self._ik._keys_to_track_list = self._hand_fit.sample(
                    mks_dict, self._ik._q0, self.settings.keys_to_track_list, advance)
            self._ik._dict_m = mks_dict
            q = self._ik.solve_ik_sample_quadprog()
            if self._reseed is not None:
                q = self._reseed.posture(q)
            self._ik._q0 = q
            return self._split(q)
        return self._solve_mhe(mks_dict, advance=advance, touches=touches)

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
        return self.model if self._hand_fit is None else self._hand_fit.model

    def _split(self, state):
        """The body's configuration in ``state``, a configuration of the IK's
        model; with hands, the fingers' angles go to :attr:`fingers`."""
        return state if self._hand_fit is None else self._hand_fit.split(state)

    def _init_sbs(self, q, mks_dict):
        keys = list(self.settings.keys_to_track_list)
        if self._hand_fit is not None:
            keys += HAND_MARKERS
            q, mks_dict = self._hand_fit.start(q, mks_dict)
        self._ik = RT_IK(self._state_model, mks_dict, q, keys, self.settings.dt)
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
            self._hand_fit.bind(solver.markers)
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

    def _solve_mhe(self, mks_dict, append=True, advance=1, touches=None):
        settings = self.settings
        hands = self._hand_fit
        if append:
            if hands is not None:
                mks_dict = hands.append(mks_dict, self._x[:hands.model.nq, -1], advance, touches)
            self._window.append(mks_dict)
        if hands is not None:
            seen = hands.weigh(self._ik, self._window)
        # The markers of the OCP in use: the tracked ones for the first-frame
        # fit, every estimated one for the steady solver, which weights them.
        measurements = np.array([
            np.hstack([frame[marker] for marker in self._ik.markers])
            for frame in self._window]).T
        if hands is not None:                     # weighed 0 where missing, but numbers
            measurements[hands.rows] = np.nan_to_num(measurements[hands.rows])

        self._x, self._u = self._ik.solve(
            self._x, self._u, measurements, self._x[:, -1],
            settings.cost_weights, settings.dt)
        self._x, self._u = self._solved(self._x, self._u)
        if self._reseed is not None:
            self._reseed(self._x, self._u)        # rewrites the window in place
        if hands is not None:
            hands.hold_unseen(self._x, self._u, seen)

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
