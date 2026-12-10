"""The live pipeline: one process from the cameras' images to joint angles."""
import numpy as np
import pinocchio as pin
from datetime import datetime
from multiprocessing import Process, Array, Lock, Value, Event, Queue
from typing import List
import time

from rtcosmik.pipeline.frame_pipeline import (
    Calibration, FramePipeline, FrameStatus, NLFFrontEnd)
from rtcosmik.camera.camera import NO_FRAME_TIMEOUT, CameraWatch
from rtcosmik.saver.recorder import Recorder
from rtcosmik.viewer.async_display import AsyncDisplay
from rtcosmik.viewer.viewer import Viewer
from rtcosmik.camera.cam_utils import load_camera_parameters,load_world_transformation
from rtcosmik.utils.mp_utils import StopRequest

import logging

LOGGER = logging.getLogger(__name__)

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
        mtxs, dists: per-camera intrinsics and distortion coefficients.
        projections: per-camera 3x4 ``[R | T]`` from the reference camera.
        world_R1_cam, world_T1_cam: pose of the reference camera in the world.
        frame_shape: ``(height, width, 3)`` of the images.
        num_cameras: number of cameras.
        saving_flag: shared flag turning recording on and off.
        subject: ``(height, weight, gender)`` of the person.
        calibrated_event: set once the model is calibrated, which releases
            replayed recordings.
        recalibrate_event: set to calibrate the model anew, for a new person,
            on the next frame the person is tracked in
            (:meth:`FramePipeline.recalibrate`); cleared here.
        report_every: seconds between two timing reports.
        viewer_url: the viewer's server (``ViewerServer.zmq_url``), run by
            the session's parent; None starts one in this process.
        logger: optional logger.
    """
    def __init__(self, 
                 settings,
                 frame_counters,
                 camera_buffers, 
                 camera_locks, 
                 timestamp_buffers,
                 stop_event: Event,
                 mtxs,
                 dists,
                 projections,
                 world_R1_cam,
                 world_T1_cam,
                 frame_shape: tuple = (720, 1280, 3),
                 num_cameras: int = 2,
                 saving_flag=None,
                 subject=None,   # (height, weight, gender)
                 calibrated_event=None,
                 recalibrate_event=None,
                 report_every: float = 2.0,
                 viewer_url=None,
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
        self.report_every = report_every
        self.viewer_url = viewer_url

        self.last_frame_counters = [0] * self.num_cameras
        self.frame_counters = frame_counters

        # Settings related parameters
        self.settings=settings

        # Others, cam parameters
        self.first_sample = True

        self.mtxs=mtxs
        self.dists=dists
        self.projections=projections
        self.world_R1_cam=world_R1_cam
        self.world_T1_cam=world_T1_cam
        
        self.logger = logger or LOGGER

    def _log_live(self, recent, window_s):
        """One line per reporting window, while the session runs."""
        loop = float(np.median(recent["loop"]))
        skip = float(np.mean(recent["skip"])) if recent["skip"] else 1.0
        self.logger.info(
            "[TIME] %5.1f turns/s | loop %5.1f ms (pose %4.1f, ik %4.1f) | "
            "kept %3.0f%% of camera frames | %d turns in %.1fs",
            1000.0 / max(loop, 1e-9), loop,
            float(np.median(recent["pose"])), float(np.median(recent["ik"])),
            100.0 / max(skip, 1e-9), len(recent["loop"]), window_s)

    def _log_offline(self, before, now):
        """Say which cameras went offline or came back (see the class docstring)."""
        for i in sorted(set(now) - set(before)):
            self.logger.warning("[CAP] view_%d: no new frame for %.1f s while the "
                                "others sent theirs; processing without it",
                                i, NO_FRAME_TIMEOUT)
        for i in sorted(set(before) - set(now)):
            self.logger.warning("[CAP] view_%d is back", i)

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
        # Built here, in the child process, never pickled.
        calibration = Calibration(intrinsics=self.mtxs, projections=self.projections,
                                  world_R=self.world_R1_cam, world_T=self.world_T1_cam)
        pipeline = FramePipeline(
            self.settings, calibration, subject=self.subject,
            front_end=NLFFrontEnd(self.settings, calibration,
                                  image_size=(self.frame_shape[1], self.frame_shape[0])),
            logger=self.logger)
        self.solver = pipeline.solver
        # Only now is there anything to finish before ending: until here, a
        # stop ends the loading at once.
        should_stop = StopRequest(self.stop_event)

        # Recording and display both live here now, with the data. The display
        # is a thread that drops frames when it falls behind, so a slow viewer
        # can never hold up the estimate; recording writes straight from the
        # calibrated results.
        # Same stage breakdown as the offline script, plus what only matters
        # online: how many camera frames went by between the ones processed.
        stage_ms = {"wait": [], "pose": [], "reconstruct": [], "ik": [],
                    "record": [], "display": [], "loop": []}
        skipped = []
        # Rolling window for the live line: a summary printed only at the end
        # cannot show *when* a stall happened, which is the thing worth seeing
        # while a session runs.
        recent = {"loop": [], "pose": [], "ik": [], "skip": []}
        t_report = time.perf_counter()

        recorder = Recorder(self.settings, self.num_cameras,
                            saving_flag=self.saving_flag, logger=self.logger).start()
        display = AsyncDisplay(logger=self.logger)
        display.__enter__()
        viewer = None
        watch = CameraWatch(self.num_cameras)
        offline_before = ()

        try:
            while not should_stop():
                    t_loop0 = time.perf_counter()
                    # One entry per camera: None, NaN when it has no new frame.
                    frames = [None] * self.num_cameras
                    stamps = [float("nan")] * self.num_cameras
                    new_counters = [float("nan")] * self.num_cameras
                    counters = []
                    for i, (lock, buffer, cam_ts, frame_counter) in enumerate(zip(self.camera_locks, self.camera_buffers, self.timestamp_buffers, self.frame_counters)):
                        with lock:
                            counters.append(frame_counter.value)
                            #  Only accept data if this camera has produced a new frame
                            if frame_counter.value > self.last_frame_counters[i]:
                                # Read and copy shared data atomically
                                arr = np.frombuffer(buffer, dtype=np.uint8)
                                frame = arr.reshape(self.frame_shape).copy()
                                # Get current timestamp
                                timestamp = bytes(cam_ts[:]).decode().strip('\x00')

                                if timestamp == '': # empty data
                                    continue
                                else:
                                    frames[i] = frame
                                    stamps[i] = datetime.fromisoformat(timestamp).timestamp()
                                new_counters[i] = frame_counter.value

                    offline = watch.update(counters, time.perf_counter())
                    if offline != offline_before:
                        self._log_offline(offline_before, offline)
                        offline_before = offline
                    fresh = [i for i, frame in enumerate(frames) if frame is not None]
                    # Wait for every camera, except those that are offline.
                    if not fresh or len(fresh) + len(offline) < self.num_cameras:
                        continue

                    # How far the cameras moved on since the last processed
                    # frame: 1 means keeping up, more means frames were missed.
                    first = fresh[0]
                    if self.last_frame_counters[first]:
                        skipped.append(new_counters[first] - self.last_frame_counters[first])
                    for i in fresh:
                        self.last_frame_counters[i] = new_counters[i]
                    t_wait = time.perf_counter()

                    if self.recalibrate_event is not None and self.recalibrate_event.is_set():
                        self.recalibrate_event.clear()
                        pipeline.recalibrate()
                    result = pipeline.process(frames)
                    frame_ms = result.timings_ms
                    # Every processed frame is recorded, LOST ones too: their
                    # row places the gap in time (docs/outputs.md).
                    t_rec0 = time.perf_counter()
                    recorder.record(new_counters, stamps, result)
                    record_ms = (time.perf_counter()-t_rec0)*1e3
                    if result.status is FrameStatus.LOST:
                        continue

                    mks_dict = dict(zip(self.settings.marker_names, result.markers))
                    q = result.q

                    if result.status is FrameStatus.CALIBRATING:
                        self.first_sample = False
                        # Built here, from the *calibrated* model, and again
                        # on a recalibration, for the new person. The old
                        # viewer process rebuilt its own from settings
                        # defaults and drew a differently sized person.
                        # Releases the replay sources, which have been
                        # holding their first frame while this ran.
                        if self.calibrated_event is not None:
                            self.calibrated_event.set()
                        viewer = Viewer(self.solver.model,
                                        self.solver.collision_model,
                                        self.solver.visual_model,
                                        self.settings.marker_names,
                                        zmq_url=self.viewer_url)
                    else:
                        stage_ms["ik"].append(frame_ms["ik"])

                        stage_ms["record"].append(record_ms)

                        t_disp0 = time.perf_counter()
                        if viewer is not None:
                            display.submit(
                                lambda m=dict(mks_dict), qq=np.array(q, copy=True):
                                (viewer.display_markers(m), viewer.display_q(qq)))
                        stage_ms["display"].append(
                            (time.perf_counter()-t_disp0)*1e3)
                        stage_ms["wait"].append((t_wait-t_loop0)*1e3)
                        stage_ms["pose"].append(frame_ms["pose"])
                        stage_ms["reconstruct"].append(frame_ms["reconstruct"])
                        loop_ms = (time.perf_counter()-t_loop0)*1e3
                        stage_ms["loop"].append(loop_ms)

                        recent["loop"].append(loop_ms)
                        recent["pose"].append(frame_ms["pose"])
                        recent["ik"].append(stage_ms["ik"][-1])
                        recent["skip"].append(skipped[-1] if skipped else 1)
                        now = time.perf_counter()
                        if now - t_report >= self.report_every:
                            self._log_live(recent, now - t_report)
                            for v in recent.values():
                                v.clear()
                            t_report = now

        finally:
            self._log_timing(stage_ms, skipped)
            display.close()
            recorder.close()
            self.logger.info("[INFO] Pipeline Process terminated")
