"""A person walking in front of a live rig, captured for :mod:`rtcosmik.calibration.human`.

:class:`WalkCapture` reads the rig's newest images
(:class:`~rtcosmik.camera.rig.CameraRig`), runs the front end on each
set, and keeps every camera's landmarks with the time its image was captured.
It saves them when the rig stops, so that the calibration can be solved,
and solved again, without the cameras or the GPU.
"""
import logging
import math
import time

import numpy as np

from rtcosmik.calibration import human

LOGGER = logging.getLogger(__name__)

#: Seconds between two progress lines.
PROGRESS_INTERVAL = 2.0
#: Seconds of walking, in every view, before a walk is said to be enough. On a
#: walk cut into parts of 2 s, 10 s and 30 s, the second of two cameras was at
#: worst 25, 13 and 9 cm off (2026-12-15, against a checkerboard).
ENOUGH_SECONDS = 30.0


def view_landmarks(views, num_landmarks):
    """(C, J, 3) landmarks of one frame set, each in its camera's frame, in metres;
    NaN where a camera saw nobody."""
    frame = np.full((len(views.poses3d), num_landmarks, 3), np.nan)
    for camera, pose in enumerate(views.poses3d):
        if pose is not None:
            frame[camera] = pose[:num_landmarks]
    return frame


def save_walk(path, poses3d, stamps):
    """Write a walk: ``poses3d`` (F, C, J, 3) as :func:`view_landmarks` gives
    them, ``stamps`` (F, C) when each image was captured, s since 1970-01-01
    UTC, NaN where unknown."""
    np.savez(path, poses3d=np.asarray(poses3d, float), stamps=np.asarray(stamps, float))


def load_walk(path):
    """``(poses3d, stamps)`` of a walk written by :func:`save_walk`."""
    with np.load(path) as data:
        return data["poses3d"], data["stamps"]


class WalkCapture:
    """Every camera's landmarks while a person walks, saved when the rig stops.

    It logs its progress every :data:`PROGRESS_INTERVAL` seconds: how long it
    has run, how many frame sets every camera saw the person in, and what is
    missing for a calibration: time (:data:`ENOUGH_SECONDS`) or ground covered
    (:func:`~rtcosmik.calibration.human.travel`). A camera that went offline
    (:class:`~rtcosmik.camera.camera.NewestFrames`) sees nobody meanwhile.

    Args:
        settings: the RT-COSMIK settings object.
        num_cameras: how many cameras the rig has.
        path: the ``.npz`` file the walk is saved to (:func:`save_walk`).
        logger: optional logger.
    """

    def __init__(self, settings, num_cameras, path, logger=None):
        self.settings = settings
        self.num_cameras = num_cameras
        self.path = path
        self.logger = logger or LOGGER
        self.poses, self.stamps = [], []

    def capture(self, rig, views_of, clock=time.monotonic):
        """Read ``rig``'s images until it stops, keeping their landmarks, then
        save the walk: the work of :meth:`CameraRig.run
        <rtcosmik.camera.rig.CameraRig.run>`.

        Args:
            rig: the cameras, a :class:`~rtcosmik.camera.rig.CameraRig`.
            views_of: ``frames -> Views``, the front end.
            clock: seconds, for the progress lines.
        """
        rig.release()
        count = len(self.settings.marker_names)
        start = report = clock()
        try:
            while not rig.stopping():
                frame_set = rig.read()
                if frame_set is None:
                    continue
                frames = frame_set.frames
                if all(frame is None for frame in frames):
                    continue
                # An offline camera sees nobody, as in FramePipeline.process.
                black = np.zeros_like(next(frame for frame in frames if frame is not None))
                views = views_of([black if frame is None else frame for frame in frames])
                self.poses.append(view_landmarks(views, count))
                self.stamps.append(frame_set.stamps)
                now = clock()
                if now - report >= PROGRESS_INTERVAL:
                    report = now
                    self._progress(now - start)
        finally:
            self.save()

    def _progress(self, seconds):
        poses = np.asarray(self.poses)
        seen_by_all = int(np.isfinite(poses).all(axis=(2, 3)).all(axis=1).sum())
        travel = human.travel(poses[:, 0])
        missing = []
        left = ENOUGH_SECONDS - seconds * seen_by_all / len(poses)
        if left > 0:
            missing.append(f"{math.ceil(left)} s more")
        if travel < human.MIN_TRAVEL:
            missing.append(f"over more ground (spread {travel:.2f} of {human.MIN_TRAVEL:.2f} m)")
        self.logger.info(
            "[WALK] %.0f s, %d frame sets, %d with the person in every view; %s",
            seconds, len(poses), seen_by_all,
            f"keep walking: {', '.join(missing)}" if missing
            else "enough to calibrate, 'q' to finish")

    def save(self):
        """Write the walk captured so far to ``path``."""
        count = len(self.settings.marker_names)
        save_walk(self.path, np.reshape(self.poses, (-1, self.num_cameras, count, 3)),
                  np.reshape(self.stamps, (-1, self.num_cameras)))
        self.logger.info("[WALK] %d frame sets saved to %s", len(self.poses), self.path)
