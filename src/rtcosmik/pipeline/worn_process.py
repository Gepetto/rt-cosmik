"""The worn camera followed in a process of its own, beside the live pipeline.

Following it takes some 15 ms of one CPU core an image, most of it in Python: in a
thread of the pipeline's process, the two would wait for each other.
"""
import logging
import multiprocessing as mp
import os
import signal

import cv2
import numpy as np

from rtcosmik.calibration.worn_camera import WornTracker, WornView
from rtcosmik.utils.mp_utils import create_shared_buffer

LOGGER = logging.getLogger(__name__)
#: OpenCV's threads there: more gain nothing.
THREADS = 4
#: How long its answer is waited for (s): its first comes after it has started.
ANSWER = 15.0


class _Messages(logging.Handler):
    """The tracker's messages, kept for the run to log: each a (level, text)."""

    def __init__(self):
        super().__init__()
        self.kept = []

    def emit(self, record):
        self.kept.append((record.levelname.lower(), record.getMessage()))


def _follow(connection, buffers, frame_shape, *tracker):
    """The process: a :class:`WornTracker`, its images in ``buffers``, asked through
    ``connection`` until that is closed."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)    # Ctrl-C is the run's to handle
    cv2.setNumThreads(THREADS)
    messages = _Messages()
    logger = logging.Logger("worn camera", logging.INFO)
    logger.addHandler(messages)
    tracker = WornTracker(*tracker, logger)
    images = [np.frombuffer(buffer, dtype=np.uint8).reshape(frame_shape) for buffer in buffers]
    while True:
        try:
            there, advance, hands = connection.recv()
        except (EOFError, OSError):             # the pipeline is over, or gone
            return
        *fixed, worn = [image if given else None for image, given in zip(images, there)]
        view = tracker.view(fixed, worn, advance, hands)
        found = None if view is None else (view.pose, view.by, view.scene)
        try:
            connection.send((found, tracker.marker, messages.kept))
        except OSError:
            return
        messages.kept = []
        tracker.rest()


def _start_with_one_blas_thread(process):
    """Start ``process`` with NumPy's matrix products on one thread: its matrices are
    small, and one thread per core took the processor from the pipeline, which ran at
    half its speed. Read from the environment when the process loads NumPy."""
    before = os.environ.get("OMP_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        process.start()
    finally:
        if before is None:
            del os.environ["OMP_NUM_THREADS"]
        else:
            os.environ["OMP_NUM_THREADS"] = before


class WornProcess:
    """A :class:`~rtcosmik.calibration.worn_camera.WornTracker` in its own process: give
    it a frame set (:meth:`start`), then ask for the view (:meth:`view`); :meth:`process`
    does both around a frame's processing.

    Should that process end, or not answer for :data:`ANSWER`, the log says so, and there
    is no worn camera from then on.

    Args:
        calibration, camera_matrix, dist_coeffs, fs: as the tracker takes them.
        frame_shape: (height, width, 3) of every camera's images.
        logger: optional logger.
    """

    def __init__(self, calibration, camera_matrix, dist_coeffs, fs, frame_shape, logger=None):
        self.marker = None                      # where it lies (Marker), None until placed
        self._intrinsics = (camera_matrix, dist_coeffs)
        self._logger = logger or LOGGER
        self._shape = frame_shape
        self._buffers = [create_shared_buffer(frame_shape, np.uint8)
                         for _ in range(calibration.num_cameras + 1)]
        self._connection, theirs = mp.Pipe()
        # Spawned, as the live run's others: OpenCV's threads do not outlive a fork.
        self._process = mp.get_context("spawn").Process(
            target=_follow, name="worn camera", daemon=True,
            args=(theirs, self._buffers, frame_shape, calibration, camera_matrix, dist_coeffs, fs))
        _start_with_one_blas_thread(self._process)
        theirs.close()                          # so that its end is seen from here
        self._image = None
        self._waiting = False                   # for the view of the last frame set
        self._view = None
        self._placed = False                    # the marker was, once
        self._hands = ()                        # the hands in its last image

    def process(self, pipeline, images, worn_image, advance=1):
        """One frame set through ``pipeline``
        (:class:`~rtcosmik.pipeline.frame_pipeline.FramePipeline`), the worn camera
        located while the body and the hands are sought. ``images``: the fixed cameras'.
        Returns the frame's result and the worn camera's view (:meth:`view`)."""
        sought = self.start(images, worn_image, advance, self._hands)
        result = pipeline.process(images, advance, worn=sought,
                                  locate=None if sought is None else self.view)
        self._hands = () if result.hands is None else result.hands.in_worn
        return result, self.view()

    def start(self, images, worn_image, advance=1, hands=()):
        """Give one frame set, as :meth:`WornTracker.view` takes it. Returns the worn
        image's :class:`WornView`, its pose still to come from :meth:`view`; None when
        there is none to expect: no image, or the marker never placed yet."""
        self.view()                             # its answer, if nobody asked for it
        self._image, self._view = worn_image, None
        images = [*images, worn_image]
        if self._connection is None:
            return None
        for image, buffer in zip(images, self._buffers):
            if image is not None:
                np.copyto(np.frombuffer(buffer, dtype=np.uint8).reshape(self._shape), image)
        self._waiting = self._exchange(lambda connection: connection.send(
            ([image is not None for image in images], advance, tuple(hands)))) is not False
        return None if worn_image is None or not self._placed or not self._waiting else WornView(
            worn_image, *self._intrinsics, None)

    def view(self):
        """The :class:`WornView` of the last frame set given, waited for; None without a
        worn image."""
        if self._waiting:
            self._waiting = False
            found = self._exchange(self._answer)
            if found:
                view, self.marker, messages = found
                for level, text in messages:
                    getattr(self._logger, level)(text)
                self._placed = self._placed or self.marker is not None
                if view is not None:
                    pose, by, scene = view
                    self._view = WornView(self._image, *self._intrinsics, pose, by, scene)
        return self._view

    @staticmethod
    def _answer(connection):
        if not connection.poll(ANSWER):
            raise TimeoutError
        return connection.recv()

    def _exchange(self, exchange):
        """What ``exchange`` gives of the connection; False when the process is no more."""
        try:
            return exchange(self._connection)
        except (EOFError, OSError):             # a TimeoutError is an OSError
            self._logger.error("[WORN] the worn camera's process ended or does not answer: "
                               "going on without it")
            self._connection = self.marker = None
            return False

    def close(self):
        """Stop the process; it is killed when it does not end within 2 s."""
        if self._connection is not None:
            self._connection.close()
        self._process.join(2.0)
        if self._process.is_alive():
            self._process.kill()
            self._process.join()
