"""One live run, from the cameras' images to joint angles, whoever uses it.

A :class:`LiveSession` is all that a live run is, whatever shows its results: a
page in the browser, or topics. It holds the cameras
(:class:`~rtcosmik.camera.rig.CameraRig`), the per-frame chain
(:class:`~rtcosmik.pipeline.frame_pipeline.FramePipeline`), the camera the person
wears, the recording and the log of its speed.
"""
import logging
import os
import threading
import time
from typing import NamedTuple, Optional

import numpy as np

from rtcosmik.calibration import Calibration
from rtcosmik.calibration.worn_camera import WornView, worn_calibration
from rtcosmik.calibration.files import check_image_size
from rtcosmik.camera.rig import CameraRig
from rtcosmik.pipeline.frame_pipeline import FramePipeline, FrameResult, FrameStatus
from rtcosmik.pipeline.speed_report import SpeedReport
from rtcosmik.pipeline.worn_process import WornProcess
from rtcosmik.saver.recorder import Recorder

LOGGER = logging.getLogger(__name__)


class LiveFrame(NamedTuple):
    """One processed frame of a live run, for the caller to keep."""
    result: FrameResult         # LOST ones too
    images: list                # the fixed cameras', in the calibration's order; None offline
    captured: Optional[float]   # when, in s since 1970-01-01 UTC
    worn: Optional[WornView]    # the worn camera's view; None without one, or its image
    marker: object              # the scene's marker where it lies; None until placed
    stamps: list                # when each fixed camera's image was; NaN offline
    fingers: object             # the IK's, a hand not seen held as it was; None without hands


class LiveSession:
    """A live run of the pipeline on a rig's cameras, or on a replay of them.

    ::

        session = LiveSession(settings, "config/cam_params", [0, 2])
        status = session.run(lambda frame: print(frame.result.q))

    Making it finds the cameras and loads the models; :meth:`run` starts the
    cameras. The newest image of every camera is processed: images that arrive
    meanwhile are skipped, so the delay never grows. An offline camera is gone on
    without (:class:`~rtcosmik.camera.camera.NewestFrames`).

    The camera the person wears (``settings.worn_camera``), if any, sees the
    hands too (:class:`~rtcosmik.pipeline.worn_process.WornProcess`).

    Args:
        settings: the RT-COSMIK settings object.
        cam_params: the calibration directory.
        cameras: the ids of the fixed cameras to use.
        subject: ``(height, weight, gender)`` of the person; None for the settings'.
        replay, every_frame: recordings to play, or read, in the cameras' place
            (:class:`~rtcosmik.camera.rig.CameraRig`).
        collision_body: also fit the person's collision body
            (:class:`~rtcosmik.pipeline.frame_pipeline.FramePipeline`).
        logger: optional logger.

    Raises:
        ValueError: the worn camera is also one of ``cameras``.
        RuntimeError: a camera was calibrated on images of another size
            (:func:`~rtcosmik.calibration.files.check_image_size`).
    """

    def __init__(self, settings, cam_params, cameras, subject=None, replay=None,
                 every_frame=False, collision_body=False, logger=None):
        self._logger = logger or LOGGER
        self._fs = settings.fs
        #: The rig's :class:`~rtcosmik.calibration.Calibration`, in the cameras' order.
        self.calibration = Calibration.load(cam_params, cameras)
        #: The worn camera's camera matrix; None without one.
        self.worn_matrix = None
        fixed, worn = list(self.calibration.cameras), settings.worn_camera
        if worn in fixed:
            raise ValueError(f"camera {worn} is both worn (settings.worn_camera) and fixed "
                             "(--cameras or settings.cameras)")
        # First, so that a missing camera is known before the models load.
        self._rig = CameraRig(settings, fixed if worn is None else [*fixed, worn], cam_params,
                              replay=replay, every_frame=every_frame,
                              record_to=settings.SAVE_DIR if settings.SAVE_VID else None,
                              logger=self._logger)
        self._worn = None
        if worn is not None:
            self.worn_matrix, distortion = worn_calibration(cam_params, worn)
            check_image_size(self.worn_matrix, (settings.width, settings.height),
                             f"the worn camera {worn}")
            self._worn = WornProcess(self.calibration, self.worn_matrix, distortion, settings.fs,
                                     self._rig.frame_shape, self._logger)
        self._pipeline = FramePipeline(settings, self.calibration, subject=subject,
                                       logger=self._logger, collision_body=collision_body)
        self._recorder = Recorder(settings, len(fixed), logger=self._logger)
        self._recalibrate = threading.Event()

    def run(self, show, keys=None):
        """Process the cameras' frames until the run stops; from the main thread.

        Args:
            show: called with each frame, a :class:`LiveFrame`, on the pipeline's
                thread: the next frame waits for it.
            keys: what each key of the terminal does meanwhile, or None.

        Returns:
            int: the program's exit status (:meth:`CameraRig.run
            <rtcosmik.camera.rig.CameraRig.run>`).
        """
        return self._rig.run(lambda: self._process(show), keys)

    def stop(self):
        """Ask the run to stop. This and those below: from any thread."""
        self._rig.stop()

    def replay_ended(self):
        """Whether the run is a replay whose recordings have all been read."""
        return self._rig.replay_ended()

    def recalibrate(self):
        """Calibrate the model anew, for a new person, on the next frame they are
        tracked in."""
        self._recalibrate.set()

    def record(self, on):
        """Start or stop writing the frames to the CSV files."""
        self._recorder.set_enabled(on)

    def _process(self, show):
        """The run's loop: read, process, record, show."""
        speed = SpeedReport(self._fs, self._logger, worn=self._worn is not None)
        recorder = self._recorder.start()
        try:
            while not self._rig.stopping():
                times = [time.perf_counter()]
                frame_set = self._rig.read()
                if frame_set is None:
                    # Python is handed to the page's thread, whose drawing would
                    # otherwise slow the next frame by 3 ms. Never a sleep, not even
                    # of 0 s: the processor lowers its clock meanwhile, and every
                    # step is then slower.
                    os.sched_yield()
                    continue
                times.append(time.perf_counter())
                if self._recalibrate.is_set():
                    self._recalibrate.clear()
                    self._pipeline.recalibrate()
                frame = self._one(frame_set)
                result = frame.result
                # Every frame is recorded, LOST ones too: their row places the
                # gap in time (docs/outputs.md).
                times.append(time.perf_counter())
                fixed = self.calibration.num_cameras
                recorder.record(frame_set.counters[:fixed], frame_set.stamps[:fixed], result)
                times.append(time.perf_counter())
                show(frame)
                times.append(time.perf_counter())
                if result.status is FrameStatus.CALIBRATING:
                    self._rig.release()
                ms = None
                if result.status not in (FrameStatus.LOST, FrameStatus.CALIBRATING):
                    wait, _, record, display = np.diff(times) * 1e3
                    ms = dict(result.timings_ms, wait=wait, record=record, display=display,
                              loop=(times[-1] - times[0]) * 1e3)
                speed.add(frame_set.advance, ms, None if frame.worn is None else frame.worn.by,
                          frame_set.captured)
        finally:
            if self._worn is not None:
                self._worn.close()
            speed.close()
            recorder.close()

    def _one(self, frame_set):
        """One frame set through the pipeline: its :class:`LiveFrame`."""
        advance = frame_set.advance or 1
        images, worn_view = frame_set.frames, None
        if self._worn is None:
            result = self._pipeline.process(images, advance)
        else:
            *images, worn_image = images
            result, worn_view = self._worn.process(self._pipeline, images, worn_image, advance)
        fingers = self._pipeline.solver.fingers
        return LiveFrame(result.copy(), images, frame_set.captured, worn_view,
                         None if self._worn is None else self._worn.marker,
                         frame_set.stamps[:len(images)],
                         None if fingers is None else np.array(fingers, copy=True))
