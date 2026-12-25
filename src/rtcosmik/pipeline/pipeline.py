"""The live pipeline: one process from the cameras' images to joint angles."""
from dataclasses import replace
import numpy as np
from multiprocessing import Event, Process
import time

from rtcosmik.pipeline.frame_pipeline import FramePipeline, FrameStatus
from rtcosmik.pipeline.worn_process import WornProcess
from rtcosmik.camera.camera import NewestFrames
from rtcosmik.saver.recorder import Recorder
from rtcosmik.viewer.async_display import AsyncDisplay
from rtcosmik.viewer.live_view import LiveView
from rtcosmik.viewer.page import start_page
from rtcosmik.utils.mp_utils import StopRequest

import logging

LOGGER = logging.getLogger(__name__)

# The most camera images a second the live viewer is sent: they are most of
# its data (about 32 kB each). The rest is sent for every frame.
LIVE_IMAGES_PER_S = 10

class PipelineProcess(Process):
    """Turn the images the camera processes publish into joint angles, live.

    Each turn takes the latest image of every camera from shared memory --
    frames that arrived meanwhile are skipped, so the delay never grows --
    estimates the landmarks, fuses and filters them, and solves the inverse
    kinematics, calibrating the model on the first frame. Results are
    recorded, drawn in the 3D viewer, and timings are logged periodically.

    A turn waits for a new image from every camera, except one the others
    have gone on without for :data:`~rtcosmik.camera.camera.NO_FRAME_TIMEOUT`
    (see :class:`~rtcosmik.camera.camera.CameraWatch`): that camera is
    offline, and the frame is processed without it.

    Args:
        settings: the RT-COSMIK settings object.
        frame_counters, camera_buffers, camera_locks, timestamp_buffers: the
            shared memory of the camera processes, one entry per camera
            (see :func:`~rtcosmik.utils.mp_utils.create_camera_shared_ressources`).
        stop_event: set to stop the process.
        calibration: the rig's :class:`~rtcosmik.calibration.Calibration`.
        frame_shape: ``(height, width, 3)`` of the images.
        num_cameras: number of cameras.
        saving_flag: shared flag turning recording on and off.
        subject: ``(height, weight, gender)`` of the person.
        calibrated_event: set once the model is calibrated, which releases
            replayed recordings.
        recalibrate_event: set to calibrate the model anew, for a new person,
            on the next frame the person is tracked in
            (:meth:`FramePipeline.recalibrate`); cleared here.
        worn_camera: the worn camera's ``(camera_matrix, dist_coeffs)``, its shared
            memory then being the last of the lists above and not counted in
            ``num_cameras``; None without one. The hands are then seen by it too
            (:class:`~rtcosmik.pipeline.worn_process.WornProcess`).
        report_every: seconds between two timing reports.
        logger: optional logger.
    """
    def __init__(self, 
                 settings,
                 frame_counters,
                 camera_buffers, 
                 camera_locks, 
                 timestamp_buffers,
                 stop_event: Event,
                 calibration,
                 frame_shape: tuple = (720, 1280, 3),
                 num_cameras: int = 2,
                 saving_flag=None,
                 subject=None,   # (height, weight, gender)
                 calibrated_event=None,
                 recalibrate_event=None,
                 worn_camera=None,
                 report_every: float = 2.0,
                 logger=None,
                 ):
        super().__init__(name="pipeline")
        # MP
        self.camera_buffers = camera_buffers
        self.camera_locks = camera_locks
        self.timestamp_buffers = timestamp_buffers
        self.frame_shape = frame_shape  # (height, width, channels)
        self.num_cameras = num_cameras
        self.stop_event = stop_event
        self.saving_flag = saving_flag
        self.subject = subject
        self.calibrated_event = calibrated_event
        self.recalibrate_event = recalibrate_event
        self.worn_camera = worn_camera
        self.report_every = report_every

        self.frame_counters = frame_counters

        # Settings related parameters
        self.settings=settings

        self.calibration = calibration
        self.logger = logger or LOGGER

    def _log_live(self, recent, window_s):
        """One line per reporting window, while the session runs."""
        loop = float(np.median(recent["loop"]))
        skip = float(np.mean(recent["skip"])) if recent["skip"] else 1.0
        self.logger.info(
            "[TIME] %5.1f turns/s | loop %5.1f ms (pose %4.1f, ik %4.1f) | "
            "kept %3.0f%% of camera frames | %d turns in %.1fs%s",
            1000.0 / max(loop, 1e-9), loop,
            float(np.median(recent["pose"])), float(np.median(recent["ik"])),
            100.0 / max(skip, 1e-9), len(recent["loop"]), window_s,
            " | worn camera located in {:.0f}% (by the marker {:.0f}%)".format(*(
                100 * np.mean([by in ways for by in recent["worn"]])
                for ways in (("marker", "scene"), ("marker",)))) if recent["worn"] else "")

    def _log_timing(self, stage_ms, skipped):
        """What one pipeline turn cost, and whether it kept up with the cameras."""
        if not stage_ms["loop"]:
            return
        self.logger.info("[TIME] over %d turns (median / p95 / max, ms):",
                         len(stage_ms["loop"]))
        for name in ("wait", "pose", "reconstruct", "ik", "record", "display",
                     "loop"):
            vals = np.asarray(stage_ms[name], dtype=float)
            if vals.size:
                self.logger.info(
                    "[TIME]   %-11s %7.1f / %7.1f / %7.1f", name,
                    np.median(vals), np.percentile(vals, 95), vals.max())
        loop = float(np.median(stage_ms["loop"]))
        self.logger.info("[TIME]   -> %.1f turns/s (cameras run at %d fps)",
                         1000.0 / max(loop, 1e-9), self.settings.fs)
        if skipped:
            steps = np.asarray(skipped, dtype=float)
            kept = 100.0 / max(steps.mean(), 1e-9)
            self.logger.info(
                "[TIME]   camera frames per processed frame: median %.0f, "
                "p95 %.0f, max %.0f -> %.0f%% of frames processed",
                np.median(steps), np.percentile(steps, 95), steps.max(), kept)

    def run(self):
        """Process frames until the session stops
        (:class:`~rtcosmik.utils.mp_utils.StopRequest`), then log the timing
        summary."""
        # Front end, fusion, world transform, filter and IK (docs/adr/0005).
        # Built here, in the child process, never pickled; imported here too, as
        # FramePipeline does: importing this module does not load the GPU stack.
        from rtcosmik.front_end.estimator import EstimatorFrontEnd
        calibration = self.calibration
        worn = None if self.worn_camera is None else WornProcess(
            calibration, *self.worn_camera, self.settings.fs, self.frame_shape, self.logger)
        hands_there = ()        # the hands in the worn camera's last image
        pipeline = FramePipeline(
            self.settings, calibration, subject=self.subject,
            front_end=EstimatorFrontEnd(self.settings, calibration.intrinsics,
                                        image_size=(self.frame_shape[1], self.frame_shape[0])),
            logger=self.logger)
        # Only now is there anything to finish before ending: until here, a
        # stop ends the loading at once.
        should_stop = StopRequest(self.stop_event)

        # Recording and display both live here, with the data. The display is a
        # thread that drops frames when it falls behind, so a slow viewer can
        # never hold up the estimate; recording writes straight from the
        # calibrated results.
        # Same stage breakdown as the offline script, plus what only matters
        # online: how many camera frames went by between the ones processed.
        stage_ms = {"wait": [], "pose": [], "reconstruct": [], "ik": [],
                    "record": [], "display": [], "loop": []}
        skipped = []
        # Rolling window for the live line: a summary printed only at the end
        # cannot show *when* a stall happened, which is the thing worth seeing
        # while a session runs.
        recent = {"loop": [], "pose": [], "ik": [], "skip": [], "worn": []}
        t_report = time.perf_counter()

        recorder = Recorder(self.settings, self.num_cameras,
                            saving_flag=self.saving_flag, logger=self.logger).start()
        # Drawn on the display thread, where a viewer that fails or stops
        # answering cannot stop the session.
        view = start_page(lambda: LiveView(
            calibration, LIVE_IMAGES_PER_S,
            worn_matrix=None if worn is None else self.worn_camera[0]), self.logger)
        display = AsyncDisplay(enabled=view is not None, logger=self.logger)
        display.__enter__()
        reader = NewestFrames(self.frame_counters, self.camera_buffers, self.camera_locks,
                              self.timestamp_buffers, self.frame_shape, logger=self.logger)

        try:
            while not should_stop():
                    t_loop0 = time.perf_counter()
                    frame_set = reader.read()
                    if frame_set is None:
                        continue
                    frames, stamps, new_counters = (
                        entries[:self.num_cameras] for entries in frame_set[:3])
                    # How far the cameras moved on since the last processed
                    # frame: 1 means keeping up, more means frames were missed.
                    if frame_set.advance is not None:
                        skipped.append(frame_set.advance)
                    t_wait = time.perf_counter()

                    if self.recalibrate_event is not None and self.recalibrate_event.is_set():
                        self.recalibrate_event.clear()
                        pipeline.recalibrate()
                    advance = frame_set.advance or 1
                    if worn is None:
                        worn_view, result = None, pipeline.process(frames, advance)
                    else:
                        # It is located while the body and the hands are sought.
                        sought = worn.start(frames, frame_set.frames[-1], advance, hands_there)
                        result = pipeline.process(frames, advance, worn=sought, locate=(
                            None if sought is None else worn.view))
                        worn_view = worn.view()
                        hands_there = () if result.hands is None else result.hands.in_worn
                    frame_ms = result.timings_ms
                    # Every processed frame is recorded, LOST ones too: their
                    # row places the gap in time (docs/outputs.md).
                    t_rec0 = time.perf_counter()
                    recorder.record(new_counters, stamps, result)
                    record_ms = (time.perf_counter()-t_rec0)*1e3

                    # Every frame is drawn, LOST ones as such, with its images,
                    # at its capture time. A calibration, which draws the
                    # person from the model it scaled (and again for a new
                    # person), is never dropped.
                    t_disp0 = time.perf_counter()
                    shown = replace(
                        result, markers=None if result.markers is None else result.markers.copy(),
                        q=None if result.q is None else np.array(result.q, copy=True))
                    display.submit(lambda shown=shown, images=frames,
                                   captured=frame_set.captured, worn_view=worn_view,
                                   marker=None if worn is None else worn.marker:
                                   view.show(shown, images, captured, worn_view, marker),
                                   keep=result.calibrated_model is not None)
                    display_ms = (time.perf_counter() - t_disp0) * 1e3
                    if result.status is FrameStatus.LOST:
                        continue

                    if result.status is FrameStatus.CALIBRATING:
                        # Releases the replay sources, which have been
                        # holding their first frame while this ran.
                        if self.calibrated_event is not None:
                            self.calibrated_event.set()
                    else:
                        stage_ms["ik"].append(frame_ms["ik"])

                        stage_ms["record"].append(record_ms)
                        stage_ms["display"].append(display_ms)
                        stage_ms["wait"].append((t_wait-t_loop0)*1e3)
                        stage_ms["pose"].append(frame_ms["pose"])
                        stage_ms["reconstruct"].append(frame_ms["reconstruct"])
                        loop_ms = (time.perf_counter()-t_loop0)*1e3
                        stage_ms["loop"].append(loop_ms)

                        recent["loop"].append(loop_ms)
                        recent["pose"].append(frame_ms["pose"])
                        recent["ik"].append(stage_ms["ik"][-1])
                        recent["skip"].append(skipped[-1] if skipped else 1)
                        if worn is not None:
                            recent["worn"].append(None if worn_view is None else worn_view.by)
                        now = time.perf_counter()
                        if now - t_report >= self.report_every:
                            self._log_live(recent, now - t_report)
                            for v in recent.values():
                                v.clear()
                            t_report = now

        finally:
            if worn is not None:
                worn.close()
            self._log_timing(stage_ms, skipped)
            display.close()
            if view is not None:
                view.close()
            recorder.close()
            self.logger.info("[INFO] Pipeline Process terminated")
