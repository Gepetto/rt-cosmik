"""One synchronized set of frames in, markers and joint angles out.

:class:`FramePipeline` owns the per-frame chain that every entry point needs
(docs/adr/0005-one-per-frame-pipeline-shared-by-standalone-and-ros.md):

    front end (detector + NLF) -> fusion -> reference-camera-to-world transform
    -> marker filter -> IK: calibrate on the first fused frame, step after

and nothing else. Reading frames, shared memory, frame counters, recording,
display, publishing and what to do when calibration files are missing stay
with the caller, which passes an already-loaded :class:`Calibration`.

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
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

from rtcosmik.filtering.iir import MarkerFilter
from rtcosmik.human_model.collision_body import fit_collision_body, surface_points
from rtcosmik.pipeline.solver import HumanSolver
from rtcosmik.triangulation.triangulation import FUSION_RULES, reconstruct_3d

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

# The person's collision body (FramePipeline's collision_body): their surface
# sampled every SURFACE_EVERY processed frames from calibration on, SURFACE_SAMPLES
# times (2 s at 40 fps if every frame is tracked), then fitted. On COMFI, 20 such
# samples fitted as well as 80 (18.8 mm RMS from the surface both; ticket 45).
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


@dataclass(frozen=True)
class Calibration:
    """The camera calibration of one rig, as the caller loaded it.

    Attributes:
        intrinsics: per-camera 3x3 K matrices, in reference order; only the
            default front end uses them.
        projections: (C, 3, 4) ``[R | T]`` mapping the reference camera frame
            to each camera.
        world_R: (3, 3) rotation from the reference camera frame to the world.
        world_T: (3,) translation of the same transform.
    """
    intrinsics: Optional[list]
    projections: np.ndarray
    world_R: np.ndarray
    world_T: np.ndarray

    @property
    def num_cameras(self):
        return len(self.projections)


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


@dataclass
class FrameResult:
    """One frame's outcome. ``markers`` and ``q`` are None when the frame was
    LOST; ``fused`` and ``missing`` too when no view saw anyone.

    Attributes:
        status: see :class:`FrameStatus`.
        fused: (J, 3) fused landmarks in the reference camera frame; NaN for a
            landmark no view saw.
        markers: (J, 3) filtered landmarks in the world frame, as given to the IK.
        q: the IK configuration; on the CALIBRATING frame, the one calibration
            returned.
        timings_ms: ``"pose"`` (front end, with its own breakdown keys),
            ``"reconstruct"`` (fusion) and, when the IK ran, ``"ik"``.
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
        person_changed: on the frame that warned that the tracked person may
            have changed, why (see :meth:`FramePipeline.process`); else None.
        collision_body: on the frame the person's collision body was fitted,
            that :class:`~rtcosmik.human_model.collision_body.CollisionBody`
            (FramePipeline's ``collision_body``); else None.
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


class NLFFrontEnd:
    """The default front end: person detection, NLF, then per-view ``Views``.

    With ``settings.pose_estimator = "instanthmr"``, InstantHMR estimates the
    landmarks instead of NLF, after the same detection
    (:class:`~rtcosmik.front_end.instanthmr.InstantHMREstimator`).

    Args:
        image_size: ``(width, height)`` of the frames; None for the settings' size.
        surface: also locate on demand (:meth:`surface`) the person's surface:
            True for the points of their collision body
            (:func:`~rtcosmik.human_model.collision_body.surface_points`), or a
            sequence of SMPL-X template vertices.
    """

    def __init__(self, settings, calibration, image_size=None, surface=False):
        # Imported here so FramePipeline itself loads without the GPU stack.
        from rtcosmik.model_weights import estimator_arguments, estimator_class
        from rtcosmik.front_end.nlf.estimator import extract_views
        self._extract_views = extract_views
        self._num_cameras = calibration.num_cameras
        if settings.pose_estimator != "nlf" and settings.fusion == "invvar":
            LOGGER.info("[INFO] fusion 'invvar': %s gives no uncertainties, so the views are "
                        "weighted equally, as fusion 'mean' weights them", settings.pose_estimator)
        self.estimator = estimator_class(settings)(
            **estimator_arguments(settings, self._num_cameras),
            image_size=image_size or (settings.width, settings.height),
            cam_Ks=calibration.intrinsics,
            surface_indices=(surface_points()[0] if surface is True else list(surface) if surface
                             else None),
        )

    def __call__(self, frames):
        nlf_out, infer_ms, _, _ = self.estimator.estimate_from_frames(frames)
        return (self._extract_views(nlf_out, self._num_cameras,
                                    held=self.estimator.held_views),
                dict(infer_ms))

    def surface(self):
        """The person's surface points in the last frame's views, as ``Views``."""
        return self._extract_views(self.estimator.surface(), self._num_cameras,
                                   held=self.estimator.held_views)


class FramePipeline:
    """The per-frame chain from synchronized frames to joint angles.

    Args:
        settings: the loaded settings.
        calibration: the rig's :class:`Calibration`.
        subject: ``(height, weight, gender)``, or None for the settings' defaults.
        front_end: a callable ``frames -> (Views, timings_ms)``; None builds
            :class:`NLFFrontEnd`.
        logger: passed to the IK solver, and used for the restarts after a gap
            and the warnings that the person may have changed.
        collision_body: also fit the person's collision body after each
            calibration, to their surface (``FrameResult.collision_body``,
            :attr:`collision_body`). The front end must locate the surface:
            :class:`NLFFrontEnd` with ``surface``, which None builds.

    Raises:
        ValueError: ``settings.fusion`` is not one of
            :data:`~rtcosmik.triangulation.triangulation.FUSION_RULES`, or a
            One-Euro parameter is out of range; ``collision_body`` with a front
            end that does not locate the surface.
    """

    def __init__(self, settings, calibration, subject=None, front_end=None, logger=None,
                 collision_body=False):
        # Checked first: a mistyped rule must fail at startup, not after the
        # models have loaded or on the first frame.
        if settings.fusion not in FUSION_RULES:
            raise ValueError(f"settings.fusion is {settings.fusion!r}; "
                             f"expected one of {FUSION_RULES}")
        self.settings = settings
        self.calibration = calibration
        height, weight, gender = subject or (None, None, None)
        # Built first too: a bad filter parameter fails before the models load.
        self._filter = MarkerFilter(len(settings.marker_names), settings)
        if collision_body and front_end is not None and not callable(getattr(front_end, "surface", None)):
            raise ValueError("collision_body needs a front end that locates the surface "
                             "(NLFFrontEnd(..., surface=True))")
        self.front_end = front_end or NLFFrontEnd(settings, calibration, surface=collision_body)
        # The person's collision body: None until fitted, after each calibration.
        self._fits_body = collision_body
        self._surface_owner = surface_points()[1] if collision_body else None
        self.collision_body = None
        self._surface_samples = []
        self._calibrated_frame = None
        self.solver = HumanSolver(settings, gender=gender, height=height, weight=weight,
                                  logger=logger)
        self._calibrated = False
        self._lost = 0   # consecutive LOST frames up to the last one processed
        self._change = None   # why this frame warned of a change of person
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
        self._watch_proportions = PROPORTION_LANDMARKS <= set(settings.marker_names)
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
        self._proportions.clear()
        self._reference = None
        self._proportions_warned = None
        # The previous person's body goes; the new one is fitted after calibration.
        self.collision_body = None
        self._surface_samples = []
        self._calibrated_frame = None
        self._logger.info("[IK] recalibrating on the next frame the person is tracked in")

    def process(self, frames):
        """Run one synchronized set of frames (one per camera, in reference order).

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
        still; nothing changes otherwise. It comes on the first fused frame after
        ``CHANGE_AFTER_LOST`` seconds of LOST frames, and when the person's body
        proportions over the last ``CHANGE_WINDOW`` seconds of fused frames are
        more than ``CHANGE_SCALE`` off those of the first ``CHANGE_REFERENCE``
        seconds from calibration on, again every ``CHANGE_REPEAT`` seconds while
        they stay off. Seconds are counted in processed frames at
        ``settings.fs``. The proportions are the median ratio, over five segment
        lengths, of their median over the window to the calibrated one. They
        cannot tell apart two people of a similar build: on COMFI they tell
        apart half of the pairs whose heights differ by 10 cm or more.
        """
        self._frame += 1
        offline = tuple(i for i, frame in enumerate(frames or ()) if frame is None)
        if frames is not None and len(offline) == len(frames):
            self._lost += 1
            return FrameResult(FrameStatus.LOST, consecutive_lost=self._lost,
                               offline_views=offline)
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
        if offline:
            # Whatever came out of the black image, a held box included.
            views = views._replace(
                keypoints=[None if i in offline else k for i, k in enumerate(views.keypoints)],
                poses3d=[None if i in offline else p for i, p in enumerate(views.poses3d)],
                valid_cam_ids=[i for i in views.valid_cam_ids if i not in offline],
                held=tuple(i for i in views.held if i not in offline))
        held = tuple(views.held)
        if held and set(views.valid_cam_ids) <= set(held):
            # Every view was held: nothing left to fuse (see the docstring).
            views = views._replace(poses3d=[None] * len(views.poses3d), valid_cam_ids=[])
        p3d = reconstruct_3d(views, self.calibration.projections,
                             weighting=self.settings.fusion)
        timings["reconstruct"] = (time.perf_counter() - t_pose) * 1e3
        if len(p3d) == 0:
            self._lost += 1
            return FrameResult(FrameStatus.LOST, timings_ms=timings,
                               consecutive_lost=self._lost, held_views=held,
                               offline_views=offline)
        # The views fuse_camera_poses3d takes: those with a 3D pose.
        fused_views = tuple(i for i, pose in enumerate(views.poses3d)
                            if pose is not None and len(pose) > 0)
        valid_views = len(fused_views)
        missing = ~np.isfinite(p3d).all(axis=1)
        if missing.any():
            self._lost += 1
            return FrameResult(FrameStatus.LOST, fused=p3d, timings_ms=timings,
                               valid_views=valid_views, fused_views=fused_views,
                               consecutive_lost=self._lost, missing=missing,
                               held_views=held, offline_views=offline)
        gap, self._lost = self._lost, 0
        if gap and self._calibrated:
            # Restart the filter from this frame (see the docstring).
            self._filter = MarkerFilter(len(self.settings.marker_names), self.settings)

        world_R, world_T = self.calibration.world_R, self.calibration.world_T
        p3d_in_world = np.array([np.dot(world_R, point) + world_T for point in p3d])
        # One frame in, one filtered frame out: the filter is stateful.
        markers = self._filter(p3d_in_world)
        mks_dict = dict(zip(self.settings.marker_names, markers))

        t_ik = time.perf_counter()
        restarted = False
        if not self._calibrated:
            q = self.solver.calibrate(mks_dict)
            self._calibrated = True
            status = FrameStatus.CALIBRATING
        else:
            q = self.solver.step(mks_dict)
            if gap:
                q, restarted = self._recover(q, mks_dict, gap)
            if gap >= round(CHANGE_AFTER_LOST * self.settings.fs):
                self._warn_change(f"nobody tracked for {gap / self.settings.fs:.1f} s")
            status = (FrameStatus.TRACKING
                      if valid_views == self.calibration.num_cameras and not held
                      else FrameStatus.DEGRADED)
        timings["ik"] = (time.perf_counter() - t_ik) * 1e3
        if self._watch_proportions:
            self._check_proportions(mks_dict)
        changed, self._change = self._change, None
        body = self._sample_surface(status, q, offline, timings) if self._fits_body else None
        # A copy: the solver may return a view of a state it overwrites next frame.
        return FrameResult(status, fused=p3d, markers=markers, q=np.array(q, copy=True),
                           timings_ms=timings, valid_views=valid_views,
                           fused_views=fused_views, missing=missing,
                           restarted=restarted, held_views=held,
                           offline_views=offline, person_changed=changed,
                           collision_body=body)

    def _sample_surface(self, status, q, offline, timings):
        """Sample the person's surface on this tracked frame, and fit their
        collision body once there are enough samples (see the module's
        SURFACE_EVERY): the body, on the frame it was fitted; else None."""
        if status is FrameStatus.CALIBRATING:
            self.collision_body, self._surface_samples = None, []
            self._calibrated_frame = self._frame
        if (self.collision_body is not None or self._calibrated_frame is None
                or (self._frame - self._calibrated_frame) % SURFACE_EVERY):
            return None
        t0 = time.perf_counter()
        views = self.front_end.surface()
        if offline:   # as the landmarks' views (see process)
            views = views._replace(
                poses3d=[None if i in offline else p for i, p in enumerate(views.poses3d)],
                valid_cam_ids=[i for i in views.valid_cam_ids if i not in offline],
                held=tuple(i for i in views.held if i not in offline))
        points = reconstruct_3d(views, self.calibration.projections, weighting=self.settings.fusion)
        timings["surface"] = (time.perf_counter() - t0) * 1e3
        if len(points) == 0:
            return None
        world_R, world_T = np.asarray(self.calibration.world_R), np.asarray(self.calibration.world_T)
        self._surface_samples.append((np.array(q, copy=True), points @ world_R.T + world_T))
        if len(self._surface_samples) < SURFACE_SAMPLES:
            return None
        t0 = time.perf_counter()
        self.collision_body = fit_collision_body(self.solver.model, self._surface_samples,
                                                 self._surface_owner)
        timings["collision_body"] = (time.perf_counter() - t0) * 1e3
        self._surface_samples = []
        self._logger.info("[IK] the person's collision body is fitted: %d capsules",
                          len(self.collision_body.capsules))
        return self.collision_body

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
