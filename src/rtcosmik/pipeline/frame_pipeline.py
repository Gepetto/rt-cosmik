"""One synchronized set of frames in, markers and joint angles out.

:class:`FramePipeline` owns the per-frame chain that every entry point needs
(docs/adr/0005-one-per-frame-pipeline-shared-by-standalone-and-ros.md):

    front end (detector + NLF) -> fusion -> reference-camera-to-world transform
    -> marker filter -> IK: calibrate on the first fused frame, step after

and nothing else. Reading frames, shared memory, frame counters, recording,
display, publishing and what to do when calibration files are missing stay
with the caller, which passes an already-loaded :class:`Calibration`.
"""
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np

from rtcosmik.filtering.iir import MarkerFilter
from rtcosmik.pipeline.solver import HumanSolver
from rtcosmik.triangulation.triangulation import FUSION_RULES, reconstruct_3d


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
    CALIBRATING = "calibrating"  # first fused frame: model built and calibrated
    TRACKING = "tracking"        # IK stepped, every camera saw the subject
    DEGRADED = "degraded"        # IK stepped, on fewer views than cameras
    LOST = "lost"                # no view saw anyone, or a landmark none of them
                                 # saw: nothing filtered, no IK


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
        valid_views: the cameras whose 3D pose went into the fusion; 0 when no
            view saw anyone.
        consecutive_lost: on a LOST frame, how many LOST frames in a row end
            with it (1, 2, ...); 0 on any other frame.
        missing: (J,) True for each landmark no view saw. Such a frame is
            LOST: until the IK can mask a landmark, it is kept out of the
            filter and the IK (ADR-0007).
    """
    status: FrameStatus
    fused: Optional[np.ndarray] = None
    markers: Optional[np.ndarray] = None
    q: Optional[np.ndarray] = None
    timings_ms: dict = field(default_factory=dict)
    valid_views: int = 0
    consecutive_lost: int = 0
    missing: Optional[np.ndarray] = None


class NLFFrontEnd:
    """The default front end: person detection, NLF, then per-view ``Views``.

    Args:
        image_size: ``(width, height)`` of the frames; None for the settings' size.
    """

    def __init__(self, settings, calibration, image_size=None):
        # Imported here so FramePipeline itself loads without the GPU stack.
        from rtcosmik.model_weights import resolve_detector_engine
        from rtcosmik.nlf.nlf import NLFEstimator, extract_views
        self._extract_views = extract_views
        self._num_cameras = calibration.num_cameras
        self.estimator = NLFEstimator(
            yolo_path=resolve_detector_engine(settings.yolo_path, self._num_cameras),
            nlf_path=settings.nlf_path,
            cano_path=settings.cano_path,
            image_size=image_size or (settings.width, settings.height),
            cam_Ks=calibration.intrinsics,
            indices=settings.nlf_indices,
            conf=settings.yolo_conf,
            imgsz=settings.yolo_imgsz,
            device=settings.device,
        )

    def __call__(self, frames):
        nlf_out, infer_ms, _, _ = self.estimator.estimate_from_frames(frames)
        return self._extract_views(nlf_out, self._num_cameras), dict(infer_ms)


class FramePipeline:
    """The per-frame chain from synchronized frames to joint angles.

    Args:
        settings: the loaded settings.
        calibration: the rig's :class:`Calibration`.
        subject: ``(height, weight, gender)``, or None for the settings' defaults.
        front_end: a callable ``frames -> (Views, timings_ms)``; None builds
            :class:`NLFFrontEnd`.
        logger: passed to the IK solver.

    Raises:
        ValueError: ``settings.fusion`` is not one of
            :data:`~rtcosmik.triangulation.triangulation.FUSION_RULES`, or a
            One-Euro parameter is out of range.
    """

    def __init__(self, settings, calibration, subject=None, front_end=None, logger=None):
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
        self.front_end = front_end or NLFFrontEnd(settings, calibration)
        self.solver = HumanSolver(settings, gender=gender, height=height, weight=weight,
                                  logger=logger)
        self._calibrated = False
        self._lost = 0   # consecutive LOST frames up to the last one processed

    def process(self, frames):
        """Run one synchronized set of frames (one per camera, in reference order)."""
        timings = {}
        t0 = time.perf_counter()
        views, front_end_ms = self.front_end(frames)
        t_pose = time.perf_counter()
        timings.update(front_end_ms)
        timings["pose"] = (t_pose - t0) * 1e3

        if len(views.poses3d) != self.calibration.num_cameras:
            raise ValueError(f"{len(views.poses3d)} views but the calibration has "
                             f"{self.calibration.num_cameras} cameras")
        p3d = reconstruct_3d(views, self.calibration.projections,
                             weighting=self.settings.fusion)
        timings["reconstruct"] = (time.perf_counter() - t_pose) * 1e3
        if len(p3d) == 0:
            self._lost += 1
            return FrameResult(FrameStatus.LOST, timings_ms=timings,
                               consecutive_lost=self._lost)
        # The views fuse_camera_poses3d takes: those with a 3D pose.
        valid_views = sum(pose is not None and len(pose) > 0 for pose in views.poses3d)
        missing = ~np.isfinite(p3d).all(axis=1)
        if missing.any():
            self._lost += 1
            return FrameResult(FrameStatus.LOST, fused=p3d, timings_ms=timings,
                               valid_views=valid_views, consecutive_lost=self._lost,
                               missing=missing)
        self._lost = 0

        world_R, world_T = self.calibration.world_R, self.calibration.world_T
        p3d_in_world = np.array([np.dot(world_R, point) + world_T for point in p3d])
        # One frame in, one filtered frame out: the filter is stateful.
        markers = self._filter(p3d_in_world)
        mks_dict = dict(zip(self.settings.marker_names, markers))

        t_ik = time.perf_counter()
        if not self._calibrated:
            q = self.solver.calibrate(mks_dict)
            self._calibrated = True
            status = FrameStatus.CALIBRATING
        else:
            q = self.solver.step(mks_dict)
            status = (FrameStatus.TRACKING if valid_views == self.calibration.num_cameras
                      else FrameStatus.DEGRADED)
        timings["ik"] = (time.perf_counter() - t_ik) * 1e3
        # A copy: the solver may return a view of a state it overwrites next frame.
        return FrameResult(status, fused=p3d, markers=markers, q=np.array(q, copy=True),
                           timings_ms=timings, valid_views=valid_views, missing=missing)
