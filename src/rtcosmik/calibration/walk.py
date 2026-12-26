"""A person walking in front of a live rig, captured for :mod:`rtcosmik.calibration.human`.

:class:`WalkCapture` reads the camera processes' newest frames
(:class:`~rtcosmik.camera.camera.NewestFrames`), runs the front end on each
set, and keeps every camera's landmarks with the time its image was captured.
It saves them when the session stops, so that the calibration can be solved,
and solved again, without the cameras or the GPU.
"""
import logging
import math
import time
from multiprocessing import Process

import numpy as np

from rtcosmik.calibration import human
from rtcosmik.camera.camera import NewestFrames
from rtcosmik.utils.mp_utils import StopRequest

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


class WalkCapture(Process):
    """Every camera's landmarks while a person walks, saved when the session stops.

    It logs its progress every :data:`PROGRESS_INTERVAL` seconds: how long it
    has run, how many frame sets every camera saw the person in, and what is
    missing for a calibration: time (:data:`ENOUGH_SECONDS`) or ground covered
    (:func:`~rtcosmik.calibration.human.travel`). A camera that went offline
    (:class:`~rtcosmik.camera.camera.NewestFrames`) sees nobody meanwhile.

    Args:
        settings: the RT-COSMIK settings object.
        frame_counters, camera_buffers, camera_locks, timestamp_buffers: the
            shared memory of the camera processes, one entry per camera (see
            :func:`~rtcosmik.utils.mp_utils.create_camera_shared_ressources`).
        stop_event: the session's stop event.
        intrinsics: per-camera 3x3 K matrices, in camera order.
        frame_shape: ``(height, width, 3)`` of the images.
        path: the ``.npz`` file the walk is saved to (:func:`save_walk`).
        ready_event: set once the front end is loaded; replayed recordings hold
            their first image until then, so that none of the walk is skipped.
        logger: optional logger.
    """

    def __init__(self, settings, frame_counters, camera_buffers, camera_locks,
                 timestamp_buffers, stop_event, intrinsics, frame_shape, path,
                 ready_event=None, logger=None):
        super().__init__(name="walk")
        self.settings = settings
        self.shared = (frame_counters, camera_buffers, camera_locks, timestamp_buffers)
        self.stop_event = stop_event
        self.intrinsics = [np.asarray(K, np.float32) for K in intrinsics]
        self.frame_shape = tuple(frame_shape)
        self.path = path
        self.ready_event = ready_event
        self.logger = logger or LOGGER
        self.poses, self.stamps = [], []

    def run(self):
        """Capture until the session stops, then save the walk."""
        views_of = self._front_end()
        # Only now is there anything to finish before ending: until here a stop
        # ends the loading at once, from here it saves the walk.
        should_stop = StopRequest(self.stop_event)
        if self.ready_event is not None:
            self.ready_event.set()
        try:
            self.capture(views_of, should_stop)
        finally:
            self.save()

    def _front_end(self):
        """NLF's front end, built as for a recorded walk: the cameras are placed
        with NLF, whatever ``settings.pose_estimator``."""
        from rtcosmik.front_end.estimator import EstimatorFrontEnd

        front_end = EstimatorFrontEnd(self.settings, self.intrinsics,
                                      image_size=(self.frame_shape[1], self.frame_shape[0]),
                                      pose_estimator="nlf")
        return lambda frames: front_end(frames)[0]

    def capture(self, views_of, should_stop, clock=time.monotonic):
        """Read frame sets until ``should_stop()``, keeping their landmarks.

        Args:
            views_of: ``frames -> Views``, the front end.
            should_stop: called before each read; True ends the capture.
            clock: seconds, for the progress lines.
        """
        counters, buffers, locks, timestamps = self.shared
        reader = NewestFrames(counters, buffers, locks, timestamps, self.frame_shape,
                              logger=self.logger)
        count = len(self.settings.marker_names)
        start = report = clock()
        while not should_stop():
            frame_set = reader.read()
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
        cameras = len(self.intrinsics)
        save_walk(self.path, np.reshape(self.poses, (-1, cameras, count, 3)),
                  np.reshape(self.stamps, (-1, cameras)))
        self.logger.info("[WALK] %d frame sets saved to %s", len(self.poses), self.path)
