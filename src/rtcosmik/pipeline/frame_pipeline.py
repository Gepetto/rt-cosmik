"""One synchronized set of frames in, markers and joint angles out.

:class:`FramePipeline` owns the per-frame chain that every entry point needs
(docs/adr/0005-one-per-frame-pipeline-shared-by-standalone-and-ros.md):

    front end (detector + pose estimator) -> fusion
    -> reference-camera-to-world transform
    -> hands, when estimated, and the body moved onto them -> marker filter
    -> IK: calibrate on the first fused frame, step after

and nothing else. Reading frames, shared memory, frame counters, recording,
display, publishing and what to do when calibration files are missing stay
with the caller, which passes an already-loaded :class:`~rtcosmik.calibration.Calibration`.

It also warns when the tracked person may have changed, and calibrates anew
when asked to (:meth:`FramePipeline.recalibrate`). The model is scaled to the
person it was calibrated on: another person is tracked with the wrong segment
lengths. On three COMFI subjects scored against mocap, a model calibrated on
someone of another build cost 9-15 deg of joint-angle error against 3-6 deg with
their own calibration.
"""
import logging
import time
from collections import deque
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import NamedTuple, Optional

import numpy as np

from rtcosmik.ergonomics.reba import PostureReba
from rtcosmik.filtering.iir import MarkerFilter
from rtcosmik.human_model.collision_body import LAYOUT, fit_collision_body, surface_points
from rtcosmik.human_model.hand_chain import hand_length
from rtcosmik.pipeline.solver import HumanSolver
from rtcosmik.fusion import FUSION_RULES, Fusion
from rtcosmik.hands.placement import BodyPlacement, surface_shift
from rtcosmik.hands.stream import HAND_MARKERS, JOINTS, HandFilter, HandStream

LOGGER = logging.getLogger(__name__)

# When the tracked person may have changed (see FramePipeline.process).
# Measured on the paper campaign's NLF markers, 18 COMFI subjects x 6 tasks: one
# person's proportions, from 2 s after calibration on, stayed within 6.3% of
# those of the first 2 s; 1 trial in 108 went past 6%, by 0.26%.
CHANGE_AFTER_LOST = 3.0    # s: nobody tracked for this long, then someone is
CHANGE_SCALE = 0.06        # body proportions this far from the calibrated ones
CHANGE_REFERENCE = 2.0     # s of tracked frames from calibration on: the calibrated proportions
CHANGE_WINDOW = 5.0        # s of tracked frames whose median proportions are compared to them
CHANGE_REPEAT = 30.0       # s between two warnings while the proportions stay off
# The proportions are read only while a camera sees each foot landmark with at most
# this uncertainty: NLF makes a person whose legs a table hides up to 10% smaller.
FEET_SEEN = 0.07
FEET = [side + name for side in "RL" for name in ("HEE", "TOE", "ANK", "MANK")]

# When the calibration was bad: the model goes on missing its landmarks (the
# median, over MISFIT_WINDOW s of tracked frames, of the RMS distance to them).
# Calibrated on a frame with a wrist 27 cm off, a model missed them by 66 mm all
# along, an arm stuck; 24 good calibrations (8 OakInk2 people, 9 COMFI trials) by
# 1 to 29 mm, 34 at the 95th percentile of the worst.
MISFIT = 0.045             # m
MISFIT_WINDOW = 1.0        # s

# The person's collision body (FramePipeline's collision_body): their surface
# sampled every SURFACE_EVERY processed frames from calibration on, SURFACE_SAMPLES
# times (2 s at 40 fps if every frame is tracked), then fitted. On COMFI, 20 such
# samples fitted as well as 80 (18.8 mm RMS from the surface both).
SURFACE_EVERY = 4
SURFACE_SAMPLES = 20

# The landmarks _body_proportions reads.
PROPORTION_LANDMARKS = frozenset(
    side + name for side in "RL"
    for name in ("KNE", "MKNE", "ANK", "MANK", "ELB", "MELB", "WRI", "MWRI", "HEE", "TOE",
                 "ASI", "PSI")) | {"C7"}


def _body_proportions(mks):
    """Shank, forearm and foot lengths, left and right averaged, pelvis width and
    trunk length, in metres, from landmark name -> (3,) position: of the nine
    segments measured, the five whose length tells people apart best."""
    def mid(a, b):
        return 0.5 * (mks[a] + mks[b])

    def sides(length):
        return 0.5 * (length("R") + length("L"))

    pelvis = 0.25 * (mks["RASI"] + mks["LASI"] + mks["RPSI"] + mks["LPSI"])
    return np.array([
        sides(lambda s: np.linalg.norm(mid(s + "KNE", s + "MKNE") - mid(s + "ANK", s + "MANK"))),
        sides(lambda s: np.linalg.norm(mid(s + "ELB", s + "MELB") - mid(s + "WRI", s + "MWRI"))),
        sides(lambda s: np.linalg.norm(mks[s + "HEE"] - mks[s + "TOE"])),
        np.linalg.norm(mks["RASI"] - mks["LASI"]),
        np.linalg.norm(mks["C7"] - pelvis),
    ])


class FrameStatus(Enum):
    """What :meth:`FramePipeline.process` did with one frame.

    A degraded frame is filtered and fitted like a tracked one: test for
    ``LOST`` to skip frames, not for ``TRACKING`` to keep them.
    """
    CALIBRATING = "calibrating"  # first fused frame, or the first after
                                 # FramePipeline.recalibrate: model built and calibrated
    TRACKING = "tracking"        # IK stepped, every camera saw the subject
    DEGRADED = "degraded"        # IK stepped, on fewer views than cameras or
                                 # with a held view (FrameResult.held_views)
    LOST = "lost"                # no view saw anyone, every view was held, or a
                                 # landmark none of them saw: nothing filtered, no IK


class CalibratedModel(NamedTuple):
    """The model a calibration scaled to the person: the IK's pinocchio
    ``model`` and its ``data``, and the ``visual_model`` and
    ``collision_model`` for drawing it; with hands, the body's model with
    their chains (the solver's ``hand_model``) and its ``hand_visual_model``,
    None without. The solver keeps using them: read, do not change."""
    model: object
    data: object
    visual_model: object
    collision_model: object
    hand_model: object = None
    hand_visual_model: object = None


@dataclass
class FrameResult:
    """One frame's outcome. ``markers`` and ``q`` are None when the frame was
    LOST; ``fused`` and ``missing`` too when no view saw anyone.

    Attributes:
        status: see :class:`FrameStatus`.
        fused: (J, 3) fused landmarks in the world frame, before the filter, moved
            onto the hands when they are estimated (``hands.shift``);
            NaN for a landmark no view saw.
        markers: (J, 3) filtered landmarks in the world frame, as given to the IK.
        q: the IK configuration; on the CALIBRATING frame, the one calibration
            returned.
        timings_ms: ``"pose"`` (front end, with its own breakdown keys),
            ``"reconstruct"`` (fusion), when the hands were estimated
            ``"hands"``, and when the IK ran ``"ik"``.
        valid_views: how many cameras' 3D poses went into the fusion; 0 when
            no view saw anyone.
        fused_views: those cameras, in reference order.
        consecutive_lost: on a LOST frame, how many LOST frames in a row end
            with it (1, 2, ...); 0 on any other frame.
        missing: (J,) True for each landmark no view saw. Such a frame is
            LOST: until the IK can mask a landmark, it is kept out of the
            filter and the IK (ADR-0007).
        restarted: the IK was restarted on this frame, the first after a gap,
            because stepping on missed its markers (see
            :meth:`FramePipeline.process`); ``q`` is the restart's.
        held_views: the cameras whose detection box was held from an earlier
            frame, the detector having missed the person there (ADR-0007). A
            frame with one is DEGRADED, or LOST if every view was held.
        offline_views: the cameras that gave no image for this frame, which
            were left out (see :meth:`FramePipeline.process`).
        person_changed: why the tracked person may have changed since the
            model was calibrated, or the calibration be bad (see
            :meth:`FramePipeline.process`), from the
            frame that warned until the next calibration, LOST frames
            included; else None.
        collision_body: the person's current
            :class:`~rtcosmik.human_model.collision_body.CollisionBody`
            (FramePipeline's ``collision_body``), on every frame from the one
            it was fitted on; None before, and from a recalibration until the
            new person's is fitted.
        calibrated_model: on a CALIBRATING frame, the :class:`CalibratedModel`
            the calibration scaled to the person; else None.
        reba: the frame's posture REBA
            (:class:`~rtcosmik.ergonomics.reba.PostureReba`); None on LOST
            frames, on the first ``NEUTRAL_SECONDS`` of tracked frames from
            each calibration, which give the person's neutral posture, and
            when ``settings.marker_names`` lacks a landmark it reads.
        hands: the frame's :class:`~rtcosmik.hands.stream.Hands` when the
            pipeline estimates hands (FramePipeline's ``hands``) and a view
            saw the person, LOST frames included; else None. Low-passed with
            the landmarks, in step with them
            (:class:`~rtcosmik.hands.stream.HandFilter`); on LOST frames, which
            are not filtered, as estimated.
        fingers: when the pipeline estimates hands, the IK's finger angles
            (:data:`~rtcosmik.human_model.hand_chain.HAND_JOINTS`' order, in
            radians), NaN for a hand not all of whose joints were seen in this
            frame; None on LOST frames, and without hands.
    """
    status: FrameStatus
    fused: Optional[np.ndarray] = None
    markers: Optional[np.ndarray] = None
    q: Optional[np.ndarray] = None
    timings_ms: dict = field(default_factory=dict)
    valid_views: int = 0
    fused_views: tuple = ()
    consecutive_lost: int = 0
    missing: Optional[np.ndarray] = None
    restarted: bool = False
    held_views: tuple = ()
    offline_views: tuple = ()
    person_changed: Optional[str] = None
    collision_body: Optional[object] = None
    calibrated_model: Optional[CalibratedModel] = None
    reba: Optional[dict] = None
    hands: Optional[object] = None
    fingers: Optional[np.ndarray] = None

    def copy(self):
        """This result with its own ``markers`` and ``q``, to keep: the pipeline
        writes the next frame over them."""
        return replace(self, markers=None if self.markers is None else self.markers.copy(),
                       q=None if self.q is None else np.array(self.q, copy=True))


class FramePipeline:
    """The per-frame chain from synchronized frames to joint angles.

    Args:
        settings: the loaded settings.
        calibration: the rig's :class:`~rtcosmik.calibration.Calibration`.
        subject: ``(height, weight, gender)``, or None for the settings' defaults.
        front_end: a callable ``frames -> (Views, timings_ms)``; None builds
            :class:`~rtcosmik.front_end.estimator.EstimatorFrontEnd`.
        logger: passed to the IK solver, and used for the restarts after a gap
            and the warnings that the person may have changed.
        collision_body: also fit the person's collision body after each
            calibration, to their surface (``FrameResult.collision_body``,
            :attr:`collision_body`). The front end must locate the surface:
            :class:`~rtcosmik.front_end.estimator.EstimatorFrontEnd` with
            ``surface``, which None builds.
        hands: estimates the person's hands in each frame (``FrameResult.hands``):
            a callable ``(frames, views, fused_points, offline, advance) -> Hands`` as
            :class:`~rtcosmik.hands.stream.HandStream` is. None builds that on
            FAH when ``settings.hand_estimator`` is ``"fah"``; otherwise no hands.

    Raises:
        ValueError: ``settings.fusion`` is not one of
            :data:`~rtcosmik.fusion.FUSION_RULES`, or a
            One-Euro parameter is out of range; ``collision_body`` with a front
            end that does not locate the surface.
        RuntimeError: ``settings.hand_estimator`` is ``"fah"`` and FAH is not
            installed.
    """

    def __init__(self, settings, calibration, subject=None, front_end=None, logger=None,
                 collision_body=False, hands=None):
        # Checked first: a mistyped rule must fail at startup, not after the
        # models have loaded or on the first frame.
        if settings.fusion not in FUSION_RULES:
            raise ValueError(f"settings.fusion is {settings.fusion!r}; "
                             f"expected one of {FUSION_RULES}")
        self.settings = settings
        self.calibration = calibration
        # What may be fused, how, and in the world frame (rtcosmik.fusion).
        self._fusion = Fusion(calibration, len(settings.marker_names), settings.fusion)
        height, weight, gender = subject or (None, None, None)
        # Built first too: a bad filter parameter fails before the models load.
        self._filter = MarkerFilter(len(settings.marker_names), settings)
        if collision_body and front_end is not None and not callable(getattr(front_end, "surface", None)):
            raise ValueError("collision_body needs a front end that locates the surface "
                             "(EstimatorFrontEnd(..., surface=True))")
        if hands is None and settings.hand_estimator == "fah":
            # Imported here too, and before the front end loads: FAH is
            # optional, and missing it must not cost the front end's loading.
            from rtcosmik.hands.fah import FAHEstimator
            hands = HandStream(calibration, settings.marker_names,
                               FAHEstimator(settings.fah_dir, settings.hand_boxes),
                               BodyPlacement(calibration, settings.marker_names, settings.fs),
                               fs=settings.fs, length=hand_length(
                                   settings.human_height if height is None else height,
                                   settings.human_gender if gender is None else gender))
        self._hands = hands
        self._hand_filter = None if hands is None else HandFilter(settings.marker_names, settings)
        if not front_end:
            # Imported here so FramePipeline itself loads without the GPU stack.
            from rtcosmik.front_end.estimator import EstimatorFrontEnd
            front_end = EstimatorFrontEnd(settings, calibration.intrinsics, surface=collision_body)
        self.front_end = front_end
        # The person's collision body: None until fitted, after each calibration.
        self._fits_body = collision_body
        self._surface_owner = surface_points()[1] if collision_body else None
        self._surface_fusion = (Fusion(calibration, len(surface_points()[0]), settings.fusion)
                                if collision_body else None)
        self.collision_body = None
        self._surface_samples = []
        self._calibrated_frame = None
        self._since_hands = 0       # camera frames since they were last estimated
        # The IK fits the hands the pipeline estimates.
        self.solver = HumanSolver(settings, gender=gender, height=height, weight=weight,
                                  logger=logger, hands=hands is not None)
        self._calibrated = False
        self._lost = 0   # consecutive LOST frames up to the last one processed
        self._change = None   # why this frame warned of a change of person
        self._person_changed = None   # why, until the next calibration
        self._logger = logger or LOGGER
        # Frames processed, LOST ones included, and the one of the last restart.
        self._frame = -1
        self._last_restart = None
        self._restart_interval = round(settings.restart_interval * settings.fs)
        # A change of person (see process): the body proportions of the tracked
        # frames since calibration, the calibrated ones, and the frame of the
        # last warning about them.
        self._proportions = deque(maxlen=round(CHANGE_WINDOW * settings.fs))
        self._reference = None
        self._proportions_warned = None
        # The calibration's fit (see process): how far the model was from the
        # landmarks in the last tracked frames, and the frame of the last warning.
        self._residuals = deque(maxlen=round(MISFIT_WINDOW * settings.fs))
        self._misfit_warned = None
        self._watch_proportions = PROPORTION_LANDMARKS <= set(settings.marker_names)
        self._feet = [i for i, name in enumerate(settings.marker_names) if name in FEET]
        self._reba = PostureReba(settings.joint_angles_names, settings.marker_names, settings.fs)
        if self._reba.missing:
            self._logger.info("[IK] no posture REBA, which reads %s: not in the settings",
                              ", ".join(self._reba.missing))
        if not self._watch_proportions:
            self._logger.info(
                "[IK] marker_names lacks %s, so a change of person is noticed only "
                "after nobody was tracked for %.0f s",
                ", ".join(sorted(PROPORTION_LANDMARKS - set(settings.marker_names))),
                CHANGE_AFTER_LOST)

    def recalibrate(self):
        """Calibrate the model anew on the next fused frame, for a new person.

        That frame is CALIBRATING, as the first one was: the model is built
        and calibrated on it, with this pipeline's ``subject``, and the filter
        restarts from it. The person should stand still and in full view of the
        cameras, as for the first calibration. Changing ``subject`` was not
        worth it: on three COMFI subjects, calibrating with another one's
        height, weight and gender changed the joint angles by 0.05 deg at most.
        """
        self._calibrated = False
        self._filter = MarkerFilter(len(self.settings.marker_names), self.settings)
        if self._hand_filter is not None:
            self._hand_filter.restart()
        self._proportions.clear()
        self._reference = None
        self._proportions_warned = None
        self._residuals.clear()
        self._misfit_warned = None
        # The previous person's body goes; the new one is fitted after calibration.
        self.collision_body = None
        self._surface_samples = []
        self._calibrated_frame = None
        self._logger.info("[IK] recalibrating on the next frame the person is tracked in")

    def process(self, frames, advance=1, worn=None, locate=None):
        """Run one synchronized set of frames (one per camera, in reference order).

        ``advance``: how many camera frames (at ``settings.fs``) went by since
        the previous call, 1 when the loop keeps up with the cameras. The
        landmark filters step once per camera frame, the missed ones included
        (:class:`~rtcosmik.filtering.iir.MarkerFilter`): a loop that falls
        behind does not make them lag more. After a gap they restart from the
        returning frame, whatever ``advance`` is.

        ``worn``: the image of a camera the person wears, taken with these, and
        its pose (:class:`~rtcosmik.calibration.worn_camera.WornView`), for the
        hands only; None without one. ``locate``: a function that gives it with its
        pose, when that is still being sought
        (:class:`~rtcosmik.hands.stream.HandStream`); not called when nobody is seen.

        On the first fused frame after a gap (one or more LOST frames), once
        calibrated, the filter restarts from that frame, whatever the gap's
        length: it would otherwise slide from where the subject was. The IK steps
        on as usual. If the stepped pose misses the frame's tracked markers by
        more than ``settings.restart_residual`` (RMS, metres), the IK restarts on
        this frame keeping the calibration (``HumanSolver.start_trial``), unless
        the previous restart was less than ``settings.restart_interval`` ago,
        counted in processed frames at ``settings.fs``. Without a gap nothing of
        this runs (ADR-0007).

        A view whose detection box was held from an earlier frame is fused like
        any other while another view sees the subject afresh, and the frame is
        DEGRADED. A frame whose every view was held is LOST: the subject may have
        left them all, and NLF would then estimate from the background. Either
        way the held views are listed in ``held_views`` (ADR-0007).

        A camera may give None instead of an image, when it has stopped
        sending them (unplugged, frozen, or its recording ended). It is left
        out of the frame, which is DEGRADED, and listed in ``offline_views``.
        Its view is estimated from a black image, because the detector engines
        take one image per camera, then dropped. A frame no camera gave an
        image for is LOST.

        Once calibrated, a warning says when the tracked person may have changed,
        for someone to call :meth:`recalibrate` while the new person stands
        still; nothing changes otherwise, but ``FrameResult.person_changed``
        holds why until the next calibration. It comes on the first fused frame after
        ``CHANGE_AFTER_LOST`` seconds of LOST frames, and when the person's body
        proportions over the last ``CHANGE_WINDOW`` seconds of fused frames with
        the feet in view (``FEET_SEEN``) are more than ``CHANGE_SCALE`` off those
        of the first ``CHANGE_REFERENCE`` such seconds from calibration on, again
        every ``CHANGE_REPEAT`` seconds while they stay off. Seconds are counted
        in processed frames at ``settings.fs``. The proportions are the median ratio, over five segment
        lengths, of their median over the window to the calibrated one. They
        cannot tell apart two people of a similar build: on COMFI they tell
        apart half of the pairs whose heights differ by 10 cm or more.

        A bad calibration is warned about the same way, and held in
        ``person_changed`` too: when the model misses the tracked landmarks by
        more than ``MISFIT`` (RMS, the median over ``MISFIT_WINDOW`` seconds of
        tracked frames), again every ``CHANGE_REPEAT`` seconds while it does.
        """
        self._frame += 1
        self._since_hands += advance
        offline = tuple(i for i, frame in enumerate(frames or ()) if frame is None)
        if frames is not None and len(offline) == len(frames):
            self._lost += 1
            return FrameResult(FrameStatus.LOST, consecutive_lost=self._lost,
                               offline_views=offline, person_changed=self._person_changed,
                               collision_body=self.collision_body)
        if offline:
            black = np.zeros_like(next(frame for frame in frames if frame is not None))
            frames = [black if frame is None else frame for frame in frames]
        timings = {}
        t0 = time.perf_counter()
        views, front_end_ms = self.front_end(frames)
        t_pose = time.perf_counter()
        timings.update(front_end_ms)
        timings["pose"] = (t_pose - t0) * 1e3

        if len(views.poses3d) != self.calibration.num_cameras:
            raise ValueError(f"{len(views.poses3d)} views but the calibration has "
                             f"{self.calibration.num_cameras} cameras")
        # Whatever came out of an offline camera's black image, a held box
        # included, is left out, and so is every view when all were held.
        fused = self._fusion(views, offline)
        timings["reconstruct"] = (time.perf_counter() - t_pose) * 1e3
        held, fused_views, missing = fused.held, fused.views, fused.missing
        hands = None
        if self._hands is not None and fused_views:
            t_hands = time.perf_counter()
            # In the views the person was fused from only: the others may show
            # someone else's hands, or none, or a black image.
            hands = self._hands(frames, views, fused.points, offline=tuple(
                c for c in range(self.calibration.num_cameras) if c not in fused_views),
                advance=self._since_hands, worn=worn, locate=locate)
            self._since_hands = 0
            if hands.shift is not None:
                fused = fused._replace(points=fused.points + hands.shift)
            timings["hands"] = (time.perf_counter() - t_hands) * 1e3
        if not fused_views:
            self._lost += 1
            return FrameResult(FrameStatus.LOST, timings_ms=timings,
                               consecutive_lost=self._lost, held_views=held,
                               offline_views=offline, person_changed=self._person_changed,
                               collision_body=self.collision_body)
        valid_views = len(fused_views)
        if missing.any():
            self._lost += 1
            return FrameResult(FrameStatus.LOST, fused=fused.points, timings_ms=timings,
                               valid_views=valid_views, fused_views=fused_views,
                               consecutive_lost=self._lost, missing=missing,
                               held_views=held, offline_views=offline,
                               person_changed=self._person_changed,
                               collision_body=self.collision_body, hands=hands)
        gap, self._lost = self._lost, 0
        if gap and self._calibrated:
            # Restart the filter from this frame (see the docstring).
            self._filter = MarkerFilter(len(self.settings.marker_names), self.settings)
            if self._hand_filter is not None:
                self._hand_filter.restart()

        # One frame in, one filtered frame out: the filter is stateful.
        markers = self._filter(fused.points, advance)
        if hands is not None:
            hands = self._hand_filter(hands, fused.points, markers, advance)
        mks_dict = dict(zip(self.settings.marker_names, markers))
        if hands is not None:                     # NaN for a hand not seen
            mks_dict.update(zip(HAND_MARKERS, hands.points))

        t_ik = time.perf_counter()
        restarted = False
        calibrated_model = None
        if not self._calibrated:
            q = self.solver.calibrate(mks_dict)
            self._calibrated = True
            status = FrameStatus.CALIBRATING
            calibrated_model = CalibratedModel(self.solver.model, self.solver.data,
                                               self.solver.visual_model,
                                               self.solver.collision_model,
                                               self.solver.hand_model,
                                               self.solver.hand_visual_model)
            self._person_changed = None   # the model is the person's now
        else:
            q = self.solver.step(mks_dict, advance, None if hands is None else hands.touches)
            if gap:
                q, restarted = self._recover(q, mks_dict, gap)
            if gap >= round(CHANGE_AFTER_LOST * self.settings.fs):
                self._warn_change(f"nobody tracked for {gap / self.settings.fs:.1f} s")
            status = (FrameStatus.TRACKING
                      if valid_views == self.calibration.num_cameras and not held
                      else FrameStatus.DEGRADED)
            self._check_fit(q, mks_dict)
        timings["ik"] = (time.perf_counter() - t_ik) * 1e3
        if self._watch_proportions and self._feet_seen(views, fused_views):
            self._check_proportions(mks_dict)
        if self._change:
            # Held until the next calibration (see the docstring).
            self._person_changed, self._change = self._change, None
        if self._fits_body:
            self._sample_surface(status, q, offline, timings, None if hands is None else hands.shift)
        # A copy: the solver may return a view of a state it overwrites next frame.
        q = np.array(q, copy=True)
        fingers = None
        if hands is not None:                     # a hand not all seen was not fitted
            fingers = np.array(self.solver.fingers, dtype=float).reshape(2, -1)
            fingers[~np.isfinite(hands.points.reshape(2, JOINTS, 3)).all(axis=(1, 2))] = np.nan
            fingers = fingers.ravel()
        reba = self._reba(q, markers, status is FrameStatus.CALIBRATING)
        return FrameResult(status, fused=fused.points, markers=markers, q=q,
                           timings_ms=timings, valid_views=valid_views,
                           fused_views=fused_views, missing=missing,
                           restarted=restarted, held_views=held,
                           offline_views=offline, person_changed=self._person_changed,
                           collision_body=self.collision_body,
                           calibrated_model=calibrated_model, reba=reba, hands=hands,
                           fingers=fingers)

    def _sample_surface(self, status, q, offline, timings, shift):
        """Sample the person's surface on this tracked frame, and fit their
        collision body (``collision_body``) once there are enough samples (see
        the module's SURFACE_EVERY). The surface moves as the body did, by the
        hands' ``shift`` (None: it did not)."""
        if status is FrameStatus.CALIBRATING:
            self.collision_body, self._surface_samples = None, []
            self._calibrated_frame = self._frame
        if (self.collision_body is not None or self._calibrated_frame is None
                or (self._frame - self._calibrated_frame) % SURFACE_EVERY):
            return
        t0 = time.perf_counter()
        surface = self._surface_fusion(self.front_end.surface(), offline)
        timings["surface"] = (time.perf_counter() - t0) * 1e3
        if not surface.views:
            return
        points = surface.points
        if shift is not None:
            points = points + surface_shift(shift, self.settings.marker_names,
                                            [bone.name for bone in LAYOUT])[self._surface_owner]
        self._surface_samples.append((np.array(q, copy=True), points))
        if len(self._surface_samples) < SURFACE_SAMPLES:
            return
        t0 = time.perf_counter()
        self.collision_body = fit_collision_body(self.solver.model, self._surface_samples,
                                                 self._surface_owner)
        timings["collision_body"] = (time.perf_counter() - t0) * 1e3
        self._surface_samples = []
        self._logger.info("[IK] the person's collision body is fitted: %d capsules",
                          len(self.collision_body.capsules))

    def _feet_seen(self, views, fused_views):
        """Whether the ``fused_views`` show the feet (``FEET_SEEN``): always, for a
        front end without uncertainties."""
        if views.uncertainties is None:
            return True
        feet = np.asarray(views.uncertainties)[np.ix_(fused_views, self._feet)]
        return bool((feet <= FEET_SEEN).any(axis=0).all())

    def _check_proportions(self, mks_dict):
        """Warn when the body proportions are off the calibrated ones (see
        :meth:`process`)."""
        self._proportions.append(_body_proportions(mks_dict))
        if self._reference is None:
            if len(self._proportions) == round(CHANGE_REFERENCE * self.settings.fs):
                self._reference = np.median(self._proportions, axis=0)
            return
        if len(self._proportions) < self._proportions.maxlen:
            return
        scale = float(np.median(np.median(self._proportions, axis=0) / self._reference))
        if abs(scale - 1) <= CHANGE_SCALE:
            return
        if (self._proportions_warned is not None
                and self._frame - self._proportions_warned < round(CHANGE_REPEAT * self.settings.fs)):
            return
        self._proportions_warned = self._frame
        self._warn_change(f"body proportions {abs(scale - 1):.0%} "
                          f"{'larger' if scale > 1 else 'smaller'} than calibrated")

    def _check_fit(self, q, mks_dict):
        """Warn when the model goes on missing the landmarks (see :meth:`process`)."""
        self._residuals.append(self.solver.fit_residual(q, mks_dict))
        if len(self._residuals) < self._residuals.maxlen:
            return
        residual = float(np.median(self._residuals))
        if residual <= MISFIT or (
                self._misfit_warned is not None
                and self._frame - self._misfit_warned < round(CHANGE_REPEAT * self.settings.fs)):
            return
        self._misfit_warned = self._frame
        self._change = f"the model misses the landmarks by {residual * 1e3:.0f} mm"
        self._logger.warning("[IK] %s, as after a bad calibration: recalibrate it while the "
                             "person stands still ('c' in a live session)", self._change)

    def _warn_change(self, why):
        self._change = why
        self._logger.warning("[IK] the tracked person may have changed (%s): recalibrate "
                             "the model while they stand still ('c' in a live session)", why)

    def _recover(self, q, mks_dict, gap):
        """After a gap of ``gap`` frames: ``(q, restarted)``, restarting the IK when
        the stepped ``q`` misses this frame's markers (see :meth:`process`)."""
        threshold = self.settings.restart_residual
        if threshold is None:
            return q, False
        residual = self.solver.fit_residual(q, mks_dict)
        if residual <= threshold:
            return q, False
        if (self._last_restart is not None
                and self._frame - self._last_restart < self._restart_interval):
            self._logger.warning(
                "[IK] restart withheld after %d lost frames: fit residual %.1f mm > "
                "%.1f mm, but the last restart was %d frames ago (restart_interval %.2f s)",
                gap, residual * 1e3, threshold * 1e3, self._frame - self._last_restart,
                self.settings.restart_interval)
            return q, False
        self._logger.info("[IK] restarted after %d lost frames: fit residual %.1f mm > %.1f mm",
                          gap, residual * 1e3, threshold * 1e3)
        self._last_restart = self._frame
        return self.solver.start_trial(mks_dict), True
