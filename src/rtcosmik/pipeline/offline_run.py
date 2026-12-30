"""One recorded trial, from its videos to joint angles, every frame of it.

An :class:`OfflineRun` is all that an offline run is, whatever shows its results:
the per-frame chain (:class:`~rtcosmik.pipeline.frame_pipeline.FramePipeline`), the
CSV files, ``run_info.json``, which describes the run, and the log of its speed.
"""
import json
import logging
import signal
import time
from pathlib import Path

import numpy as np

from rtcosmik.front_end.precomputed import PrecomputedFrontEnd
from rtcosmik.model_weights import detection_for
from rtcosmik.pipeline.frame_pipeline import FramePipeline, FrameStatus
from rtcosmik.pipeline.speed_report import SpeedReport
from rtcosmik.saver.csv_saver import FrameFiles
from rtcosmik.utils.VideoReader import OfflineVideoSource

LOGGER = logging.getLogger(__name__)


class OfflineRun:
    """A run of the pipeline over a trial's videos, as fast as it goes.

    ::

        run = OfflineRun(settings, calibration, videos, (1.80, 75.0, "m"), "output/trial")
        status = run.run(lambda index, result, images: print(result.q))

    Making it loads the models; :meth:`run` reads the videos.

    Args:
        settings: the RT-COSMIK settings object.
        calibration: the rig's :class:`~rtcosmik.calibration.Calibration`.
        videos: one per camera, in the calibration's order.
        subject: ``(height, weight, gender)`` of the person.
        out_dir: where the files go; None writes none.
        landmarks: a folder of landmarks another pose estimator computed, to use
            instead of the settings' estimator
            (:class:`~rtcosmik.front_end.precomputed.PrecomputedFrontEnd`).
        about: what ``run_info.json`` says of the trial besides: a dict.
        logger: optional logger.

    Raises:
        RuntimeError: a setup the run cannot start with (an engine to rebuild...);
            the message says what to do.
    """

    def __init__(self, settings, calibration, videos, subject, out_dir=None, landmarks=None,
                 about=None, logger=None):
        self._settings, self._calibration, self._subject = settings, calibration, subject
        self._videos = [str(video) for video in videos]
        self._out_dir = None if out_dir is None else Path(out_dir)
        self._about = about or {}
        self._logger = logger or LOGGER
        self._front_end = None if landmarks is None else PrecomputedFrontEnd(
            settings, calibration, landmarks, list(calibration.cameras))
        self._pipeline = FramePipeline(settings, calibration, subject=subject,
                                       front_end=self._front_end, logger=self._logger)

    def run(self, show):
        """Process every frame; from the main thread.

        Ctrl-C ends the run once the frame in hand is written, so that every file
        ends on the same frame; from then on, another one is ignored.

        Args:
            show: called with each frame, LOST ones too: its index, its
                :class:`~rtcosmik.pipeline.frame_pipeline.FrameResult`, the caller's
                to keep, and the images it was computed from.

        Returns:
            int: the program's exit status: 0, 1 when no image could be read, or 130 after
            a Ctrl-C.
        """
        self._logger.info(f"Processing {len(self._videos)} camera(s): {', '.join(self._videos)}")
        source = OfflineVideoSource(paths=self._videos,
                                    size_wh=(self._settings.width, self._settings.height))
        stop = []

        def interrupt(signum, _):
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            stop.append(signum)
        before = signal.signal(signal.SIGINT, interrupt)
        try:
            frames, calibrated = self._process(source, show, stop)
            if stop:
                self._logger.warning(f"[STOP] interrupted after {frames} frames")
            elif self._front_end is not None and frames != self._front_end.frames:
                self._logger.warning(
                    f"[WARN] The landmark files hold {self._front_end.frames} frames, the videos "
                    f"{frames}: were they exported from these videos?")
            if self._out_dir is not None:
                self._write_info(frames, bool(stop), calibrated)
            self._logger.info(f"{'Interrupted' if stop else 'Finished'}: {frames} frames" + (
                "" if self._out_dir is None else f", written to {self._out_dir}"))
        finally:
            # An unreleased decoder never exits on its own: it blocks on a full
            # pipe, holding GPU memory.
            source.release()
            if not stop:
                signal.signal(signal.SIGINT, before)
        if not frames and not stop:
            self._logger.error("[ERR] no image could be read from the videos (ffmpeg's messages are above)")
            return 1
        return 130 if stop else 0

    def _process(self, source, show, stop):
        """The run's loop: read, process, write, show. Returns how many frames there
        were, and the last calibration's model, or None."""
        files = None
        if self._out_dir is not None:
            files = FrameFiles(self._out_dir, self._settings, self._calibration.num_cameras)
            self._logger.info(f"Writing markers.csv, joint_angles.csv and reba.csv to {self._out_dir}")
        speed = SpeedReport(self._settings.fs, self._logger)
        frames, calibrated = 0, None
        try:
            while not stop:
                times = [time.perf_counter()]
                images = source.read()
                if images is None:
                    break
                times.append(time.perf_counter())
                result = self._pipeline.process(images)
                times.append(time.perf_counter())
                # Every frame is written, LOST ones too: their row places the gap
                # in time (docs/outputs.md).
                if files is not None:
                    files.write([frames + 1], result)
                times.append(time.perf_counter())
                show(frames, result.copy(), images)
                times.append(time.perf_counter())
                frames += 1
                if result.calibrated_model is not None:
                    calibrated = result.calibrated_model
                if result.status not in (FrameStatus.LOST, FrameStatus.CALIBRATING):
                    wait, _, record, display = np.diff(times) * 1e3
                    speed.add(None, dict(result.timings_ms, wait=wait, record=record,
                                         display=display, loop=(times[-1] - times[0]) * 1e3))
        finally:
            speed.close()
            if files is not None:
                files.close()
        return frames, calibrated

    def _write_info(self, frames, interrupted, calibrated):
        """Write ``run_info.json``: what an evaluation needs to tell runs apart and
        to align their frames."""
        settings, front_end = self._settings, self._front_end
        detection = detection_for(settings, len(self._videos)) if front_end is None else None
        height, weight, gender = self._subject
        mhe = settings.ik_type == "mhe"
        info = {
            **self._about,
            "cameras": list(self._calibration.cameras),
            "num_cameras": len(self._videos),
            "videos": self._videos,
            "fps": settings.fs,
            "preset": settings.preset,
            # The NLF fields describe the run only when NLF ran it; the
            # detection fields whenever the detector did.
            "front_end": ({"name": "precomputed", "estimator": front_end.estimator,
                           "landmarks": str(front_end.directory)}
                          if front_end is not None else
                          {"name": settings.pose_estimator,
                           **({"model": settings.instanthmr_model}
                              if settings.pose_estimator == "instanthmr" else {})}),
            "nlf_backend": (settings.nlf_backend
                            if front_end is None and settings.pose_estimator == "nlf" else None),
            "detection_mode": detection,
            "yolo_tiled_imgsz": list(settings.yolo_tiled_imgsz) if detection == "tiled" else None,
            "detection_trigger": settings.detection_trigger if front_end is None else None,
            "hand_boxes": settings.hand_boxes if settings.hand_estimator is not None else None,
            "ik": {
                "type": settings.ik_type,
                "mhe_backend": settings.mhe_backend if mhe else None,
                "horizon_N": settings.N if mhe else None,
                "cost_weights": list(settings.cost_weights) if mhe else None,
                "mhe_profile": settings.mhe_profile if mhe else None,
                "keys_to_track_list": list(settings.keys_to_track_list),
                "locked_joints": list(settings.locked_joints),
                # The fingers fitted with the body, which moves the wrist.
                "hands": settings.hand_estimator is not None,
            },
            "filter": {
                "order": settings.order if settings.filter_type == "lowpass" else None,
                "cutoff_hz": settings.cutoff_freq if settings.filter_type == "lowpass" else None,
                "type": settings.filter_type,
                "one_euro_min_cutoff": (settings.one_euro_min_cutoff
                                        if settings.filter_type == "one_euro" else None),
                "one_euro_beta": (settings.one_euro_beta
                                  if settings.filter_type == "one_euro" else None),
            },
            "subject": {"height": height, "weight": weight, "gender": gender},
            "frames_read": frames,
            "frames_written": frames,
            "interrupted": interrupted,
            "joint_angles_names": list(settings.joint_angles_names),
            "marker_names": list(settings.marker_names),
            **self._kinematics(calibrated),
        }
        with open(self._out_dir / "run_info.json", "w") as handle:
            json.dump(info, handle, indent=2)

    def _kinematics(self, calibrated):
        """The model the IK ran on, scaled to the person: the root placement's
        rotation, in whose frame joint_angles.csv gives the free flyer's pose, then
        each joint's name and placement. None when no frame was calibrated."""
        if calibrated is None:
            self._logger.warning("no frame was calibrated (nobody was seen in full): "
                                 "run_info.json records no model")
            return {"root_placement_rotation": None, "joint_names": None, "joint_placements": None}
        model = calibrated.model
        return {"root_placement_rotation": np.asarray(model.jointPlacements[1].rotation).tolist(),
                "joint_names": [model.names[i] for i in range(model.njoints)],
                "joint_placements": [np.asarray(model.jointPlacements[i].translation).tolist()
                                     for i in range(model.njoints)]}
