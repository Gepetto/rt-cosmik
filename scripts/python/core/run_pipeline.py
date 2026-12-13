#!/usr/bin/env python3
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[3] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
import argparse
import contextlib
import json
import os
import signal

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import rerun as rr
import torch
import pinocchio as pin 

from rtcosmik.config_loader import settings
from rtcosmik.model_weights import detection_for
from rtcosmik.calibration import Calibration
from rtcosmik.pipeline.frame_pipeline import FramePipeline, FrameStatus
from rtcosmik.camera.cam_utils import select_live_cameras
from rtcosmik.camera.camera import Camera
from rtcosmik.utils.mp_utils import create_camera_shared_ressources, run_session
from rtcosmik.utils.VideoReader import OfflineVideoSource
from rtcosmik.saver.csv_saver import REBA_COLUMNS, CSVSaver, frame_rows, reba_row, status_header
from rtcosmik.saver.hotkeys import TerminalHotkeys
from rtcosmik.viewer.async_display import AsyncDisplay
from rtcosmik.viewer.comfi_scene import TrialAssets
from rtcosmik.viewer.run_view import RunView
from rtcosmik.viewer.server import RerunServer
from rtcosmik.utils.dataset import (
    TRIAL_CLI_EPILOG, add_trial_arguments, load_subject, resolve_trial, run_variant)
from rtcosmik.pipeline.pipeline import PipelineProcess
from rtcosmik.front_end.precomputed import PrecomputedFrontEnd

from multiprocessing import set_start_method, Value, Event as MPEvent
from collections import deque, OrderedDict

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    force=True
)

LOGGER = logging.getLogger(__name__)


def _calibrated_kinematics(calibrated):
    """run_info.json's model fields: the root placement's rotation, then each
    joint's name and placement, of the last calibration's model; None when no
    frame was calibrated, said in the log."""
    if calibrated is None:
        LOGGER.warning("no frame was calibrated (nobody was seen in full): "
                       "run_info.json records no model")
        return {"root_placement_rotation": None, "joint_names": None, "joint_placements": None}
    model = calibrated.model
    return {"root_placement_rotation": np.asarray(model.jointPlacements[1].rotation).tolist(),
            "joint_names": [model.names[i] for i in range(model.njoints)],
            "joint_placements": [np.asarray(model.jointPlacements[i].translation).tolist()
                                 for i in range(model.njoints)]}



def _run_view(recording, calibration, args):
    """What the viewer shows of this run. A dataset trial is drawn in the room it
    was recorded in (settings.viewer_scene); anything else, or a room that
    cannot be resolved, is the bare scene. Run on the display thread."""
    assets = None
    if settings.viewer_scene and args.dataset:
        try:
            assets = TrialAssets.resolve(args.dataset, args.participant, args.task)
        except Exception as exc:
            LOGGER.warning("[VIZ] room not drawn (%s: %s)", type(exc).__name__, exc)
    return RunView(recording, settings.joint_angles_names, settings.fs, calibration, assets)


def _show(view, recording, calibration, args, frame, result, images):
    """Draw one frame, setting the viewer up on the first. Run on the display thread."""
    if "run" not in view:
        view["run"] = _run_view(recording, calibration, args)
    view["run"].show(frame, result, images)


def _start_viewer():
    """The run's viewer server (RerunServer), or None: the run goes on without one."""
    try:
        server = RerunServer()
    except Exception as exc:
        LOGGER.warning("[VIZ] no viewer (%s: %s); the run goes on without it",
                       type(exc).__name__, exc)
        return None
    LOGGER.info("[VIZ] viewer at %s (from another computer, forward ports %d and %d)",
                server.web_url, server.web_port, server.grpc_port)
    return server


def _wait_for_enter(server):
    """From a terminal, keep the viewer open until Enter (or Ctrl-C), to look
    back through the run."""
    if not sys.stdin.isatty():
        return
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        input(f"\nThe viewer stays open at {server.web_url}\n"
              "press Enter to close it. ")
    except (EOFError, KeyboardInterrupt):
        pass


def _close_viewer(server, recording, interrupted):
    """End an offline run's viewer; after a complete run, from a terminal, it
    stays open until Enter."""
    if server is None:
        return
    try:
        recording.flush(timeout_sec=5.0)
        if not interrupted:
            _wait_for_enter(server)
        recording.disconnect()
    finally:
        server.close()


def main(args):
    # Determine size
    W = settings.width
    H = settings.height

    if args.online:
        # --cam-params still applies online: a replay uses the recordings' own
        # calibration, not whatever happens to sit in config/cam_params.
        cam_params_path = args.cam_params or settings.cam_calib_path
        # --subject too: replaying a recorded subject with default anthropometry
        # would calibrate a different body than the one in the video.
        subject_path = args.subject
        video_paths = out_dir = None
    else:
        cam_params_path, video_paths, subject_path, out_dir = resolve_trial(args)
        if len(video_paths) != len(args.cameras):
            raise ValueError(
                f"{len(video_paths)} videos but {len(args.cameras)} cameras requested; "
                "pass --cameras matching the videos, in the same order"
            )

    # The reference camera, which every position is relative to, is the first
    # with a world pose (Calibration.load); the cameras run in its order.
    calibration = Calibration.load(cam_params_path, args.cameras)
    camera_ids = list(calibration.cameras)
    if video_paths is not None:
        by_camera = dict(zip(args.cameras, video_paths))
        video_paths = [by_camera[c] for c in camera_ids]

    if args.online:
        # --replay feeds recordings through the *online* path: the same camera
        # processes, barrier, shared buffers and pipeline, with files standing in
        # for devices. Paced at the recording's own frame rate, so it shows
        # whether the pipeline keeps up rather than just how fast it can chew
        # through a file. It exercises the software path, not the capture
        # hardware: every file source is always ready, so the barrier never
        # actually waits and real inter-camera skew stays invisible.
        if args.replay:
            replay_dir = Path(args.replay)
            sources = [str(replay_dir / f"camera_{c}.mp4") for c in camera_ids]
            missing = [s for s in sources if not Path(s).is_file()]
            if missing:
                raise FileNotFoundError(f"missing recordings for replay: {missing}")
            LOGGER.info("[CAP] replaying %d recordings from %s as live cameras",
                        len(sources), replay_dir)
        else:
            # The ids name calibrated cameras, not devices: open the device behind
            # each of them, and nothing else that happens to be plugged in.
            sources = [f"/dev/video{index}"
                       for index in select_live_cameras(cam_params_path, camera_ids)]

        NUM_CAMERAS = len(camera_ids)
        FRAME_SHAPE = (H, W, 3)
        camera_buffers, camera_timestamps, camera_locks, frame_counters, camera_barrier, stop_event = create_camera_shared_ressources(NUM_CAMERAS, FRAME_SHAPE)
        # Shared with the video writers so one toggle drives every recorder.
        saving_flag = Value('b', settings.record_on_start)
        # Replay sources hold their first frame until this is set.
        calibrated_event = MPEvent()
        # Set by the 'c' key: the pipeline calibrates anew, for a new person.
        recalibrate_event = MPEvent()

        # Recording is a stream copy alongside capture, so it costs no decode
        # and no re-encode -- which is why the online path can now save video at
        # all.
        record_paths = [None] * NUM_CAMERAS
        if settings.SAVE_VID:
            os.makedirs(settings.SAVE_DIR, exist_ok=True)
            record_paths = [os.path.join(settings.SAVE_DIR, f"camera_{c}.mkv")
                            for c in camera_ids]
            LOGGER.info("[CAP] recording video to %s", settings.SAVE_DIR)

        camera_processes = [
            Camera(camera_ids[i],
                camera_buffers[i],
                camera_timestamps[i],
                camera_locks[i],
                frame_counters[i],
                camera_barrier,
                stop_event,
                FRAME_SHAPE,
                settings.fs,
                settings.fourcc,
                source=sources[i],
                record_path=record_paths[i],
                realtime=bool(args.replay),
                calibrated_event=calibrated_event if args.replay else None)
            for i in range(NUM_CAMERAS)
        ]

        online_height, online_weight, online_gender = load_subject(subject_path)
        # The viewer's server is this process's, not the pipeline's: it then
        # outlives a pipeline that crashes, and closes with the session. The
        # pipeline draws in it, the person once calibrated.
        server = _start_viewer()
        pipeline = PipelineProcess(
            settings=settings,
            subject=(online_height, online_weight, online_gender),
            frame_counters=frame_counters,
            camera_buffers=camera_buffers,
            camera_locks=camera_locks,
            timestamp_buffers=camera_timestamps,
            stop_event=stop_event,
            saving_flag=saving_flag,
            calibrated_event=calibrated_event,
            recalibrate_event=recalibrate_event,
            calibration=calibration,
            frame_shape=FRAME_SHAPE,
            num_cameras=NUM_CAMERAS,
            viewer_url=None if server is None else server.grpc_url,
        )

        # Display and recording now live inside the pipeline process, where the
        # calibrated model and the results already are.
        processes = camera_processes + [pipeline]

        # The hotkey listener lives here, in the parent: children are started
        # with 'spawn' and get /dev/null for stdin, and reading the terminal is
        # what works over SSH where pynput's X hook does not.
        def _set_recording(on):
            saving_flag.value = on
            LOGGER.info("[KEY] recording %s", "started" if on else "stopped")

        hotkeys = TerminalHotkeys(
            {"s": lambda: _set_recording(True),
             "q": lambda: _set_recording(False),
             "c": recalibrate_event.set}, logger=LOGGER)

        @contextlib.contextmanager
        def hotkeys_on():
            with hotkeys:
                if hotkeys.active:
                    LOGGER.info("[KEY] press 's' to start recording, 'q' to stop, "
                                "'c' to recalibrate for a new person, Ctrl-C to quit")
                yield

        try:
            status = run_session(processes, stop_event, camera_barrier,
                                 while_running=hotkeys_on(), logger=LOGGER)
            if server is not None:
                _wait_for_enter(server)
        finally:
            if server is not None:
                server.close()
        if status:
            sys.exit(status)
    
    else: # offline mode

        # --- 1. THE VIEWER ---
        # Its server is a process of its own, on this computer only, that ends
        # with the run. Every viewer call after this one runs on the display
        # thread (AsyncDisplay): a viewer that fails or stops answering is left
        # behind, and the run goes on.
        server, recording = _start_viewer(), None
        if server is not None:
            try:
                recording = rr.RecordingStream("rtcosmik")
                recording.connect_grpc(server.grpc_url)
            except Exception as exc:
                server.close()
                server = None
                LOGGER.warning("[VIZ] no viewer (%s: %s); the run goes on without it",
                               type(exc).__name__, exc)

        paths = video_paths
        NUM_CAMERAS = len(paths)
        LOGGER.info(
            "Processing %d camera(s): %s", NUM_CAMERAS, ", ".join(str(p) for p in paths)
        )

        subject_height, subject_weight, subject_gender = load_subject(subject_path)

        # loop=False so the run ends at the end of the videos instead of
        # restarting them, which is what makes sweeping over trials possible.
        src = OfflineVideoSource(paths=paths, size_wh=(W, H), loop=False)
        # Set before the setup, which a Ctrl-C may interrupt: the summary and
        # run_info.json below read them.
        saver = front_end = calibrated = calibration_ms = None
        frames_read = frames_written = 0
        interrupted = False
        display = AsyncDisplay(enabled=server is not None, logger=LOGGER)
        display.__enter__()
        view = {}   # "run": what draws the run, set up by the first frame drawn
        stage_ms = {"read": [], "pose": [], "reconstruct": [], "ik": [],
                    "display": [], "save": [], "frame": []}
        # NLFEstimator already reports its own split; it was being discarded.
        pose_parts = {"yolo": [], "h2d+pre": [], "nlf": []}
        try:

            # joint_angles.csv uses the reference mocap's column names so a trial's
            # estimate lines up with its ground truth without renaming anything.
            if not args.no_save:
                saver = CSVSaver(
                    str(out_dir),
                    markers_header=['Frame'] + list(settings.marker_names),
                    joint_angles_header=list(settings.joint_angles_names),
                    status_header=status_header(NUM_CAMERAS),
                    reba_header=['Frame'] + list(REBA_COLUMNS),
                )
                LOGGER.info("Writing markers.csv, joint_angles.csv and reba.csv to %s", out_dir)

            # Front end, fusion, world transform, filter and IK (docs/adr/0005).
            # The front end is NLF, or landmarks an offline estimator computed.
            front_end = (PrecomputedFrontEnd(settings, calibration, args.landmarks, camera_ids)
                         if args.landmarks else None)
            pipeline = FramePipeline(
                settings, calibration,
                subject=(subject_height, subject_weight, subject_gender),
                front_end=front_end,
                logger=LOGGER,
            )
            first_frame_calibration_ms = 0.0  # subtracted from frame 0

            # From the first frame on, Ctrl-C ends the run once the frame in
            # hand is written, so that every file ends on the same frame; a
            # second one is ignored. Before it, it interrupts the setup.
            stop = []

            def _interrupt(signum, frame):
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                stop.append(signum)
            signal.signal(signal.SIGINT, _interrupt)

            while not stop:
                t0=time.perf_counter()
                frames = src.read()
                t_read=time.perf_counter()
                if frames is None:
                    break
                frames_read += 1

                result = pipeline.process(frames)
                frame_ms = result.timings_ms
                pose_parts["yolo"].append(frame_ms.get("yolo_ms", float("nan")))
                pose_parts["h2d+pre"].append(frame_ms.get("h2d+pre_ms", float("nan")))
                pose_parts["nlf"].append(frame_ms.get("nlf_ms", float("nan")))

                # Every frame is written, LOST ones too: their row places the gap
                # in time (docs/outputs.md).
                t_save0 = time.perf_counter()
                if saver is not None:
                    marker_row, angle_row, status_row = frame_rows(
                        result, settings.marker_names, settings.joint_angles_names,
                        NUM_CAMERAS)
                    saver.save_markers(OrderedDict(
                        [("Frame", frames_read), *marker_row.items(), *status_row.items()]))
                    saver.save_joint_angles(OrderedDict(
                        [*angle_row.items(), *status_row.items()]))
                    saver.save_reba(OrderedDict(
                        [("Frame", frames_read), *reba_row(result).items(), *status_row.items()]))
                    frames_written += 1
                save_ms = (time.perf_counter() - t_save0) * 1e3

                # Every frame is drawn too, LOST ones as such, with its images,
                # on the display thread: out of this loop and of the frame
                # statistics. The calibration frame, which loads the person's
                # meshes, is never dropped.
                t_disp0 = time.perf_counter()
                shown = replace(
                    result, markers=None if result.markers is None else result.markers.copy(),
                    q=None if result.q is None else np.array(result.q, copy=True))
                display.submit(lambda frame=frames_read - 1, shown=shown, images=frames:
                               _show(view, recording, calibration, args, frame, shown, images),
                               keep=result.calibrated_model is not None)
                display_ms = (time.perf_counter() - t_disp0) * 1e3
                if result.status is FrameStatus.LOST:
                    continue

                if result.status is FrameStatus.CALIBRATING:
                    # Kept OUT of the per-frame IK statistics: this call builds
                    # and scales the model, registers the markers, runs an IPOPT
                    # solve and loads the OCP. It is seconds, happens once, and
                    # would otherwise sit in the same distribution as the
                    # millisecond steady-state solves.
                    calibration_ms = frame_ms["ik"]
                    first_frame_calibration_ms = calibration_ms
                    calibrated = result.calibrated_model
                else:
                    stage_ms["ik"].append(frame_ms["ik"])

                stage_ms["display"].append(display_ms)
                stage_ms["save"].append(save_ms)
                t1=time.perf_counter()
                # perf_counter is in SECONDS; this used to be printed as "ms",
                # understating every timing by a factor of 1000.
                stage_ms["read"].append((t_read-t0)*1e3)
                stage_ms["pose"].append(frame_ms["pose"])
                stage_ms["reconstruct"].append(frame_ms["reconstruct"])
                # The model's calibration is charged to its own line, not to
                # this frame, where it showed as a ~1000 ms "frame" outlier.
                stage_ms["frame"].append((t1-t0)*1e3 - first_frame_calibration_ms)
                first_frame_calibration_ms = 0.0
                if frames_read % 100 == 0:
                    print(f"  {frames_read} frames, last {(t1-t0)*1e3:.1f} ms", flush=True)
            interrupted = bool(stop)
        except KeyboardInterrupt:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            interrupted = True
        finally:
            # Explicit teardown: an unreleased decoder never exits on
            # its own, it blocks on a full pipe holding GPU memory.
            src.release()
        if interrupted:
            # What was processed is kept, summed up and recorded as interrupted.
            LOGGER.warning("[STOP] interrupted after %d frames", frames_read)
        display.close()

        # Timing summary. Medians, because the first frames include model
        # calibration and solver warm-up and would drag a mean.
        if stage_ms["frame"]:
            if calibration_ms is not None:
                print(f"\nOne-off setup, excluded below: model calibration "
                      f"{calibration_ms/1000:.1f} s")
            print(f"Timing over {len(stage_ms['frame'])} frames "
                  f"(median / p95 / max, ms; @ = frame of the max):")
            for name in ("read", "pose", "reconstruct", "ik", "display",
                         "save", "frame"):
                vals = np.asarray(stage_ms[name], dtype=float)
                if vals.size:
                    # Where the max happened separates a one-off from a
                    # recurring stall; without it a single outlier is
                    # indistinguishable from a periodic one.
                    print(f"  {name:<12} {np.median(vals):7.1f} / "
                          f"{np.percentile(vals, 95):7.1f} / {vals.max():7.1f}"
                          f"   @ {int(np.argmax(vals))}")
            print("  pose breaks down as:")
            for name in ("yolo", "h2d+pre", "nlf"):
                vals = np.asarray(pose_parts[name], dtype=float)
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    print(f"    {name:<10} {np.median(vals):7.1f} / "
                          f"{np.percentile(vals, 95):7.1f} / {vals.max():7.1f}")
            fps = 1000.0 / max(np.median(stage_ms["frame"]), 1e-9)
            print(f"  -> {fps:.1f} fps sustained (dataset is {settings.fs} fps)")
            # What the same pipeline would sustain with the viewer detached.
            if stage_ms["display"]:
                headless = np.median(stage_ms["frame"]) - np.median(stage_ms["display"])
                print(f"  -> {1000.0/max(headless,1e-9):.1f} fps without display "
                      f"({headless:.1f} ms/frame)")
            print("  ('ik' is the solver alone; 'pose' is YOLO + preprocess + NLF)")

        if front_end is not None and frames_read != front_end.frames and not interrupted:
            LOGGER.warning("[WARN] The landmark files hold %d frames, the videos %d: "
                           "were they exported from these videos?",
                           front_end.frames, frames_read)
        if saver is not None:
            saver.close()
            # Provenance so an evaluation can tell runs apart and align frames.
            # The model's root placement is recorded because the free-flyer pose
            # in joint_angles.csv is expressed in that frame.
            run_info = {
                "participant": args.participant,
                "task": args.task,
                "cameras": camera_ids,
                "num_cameras": NUM_CAMERAS,
                "videos": [str(v) for v in paths],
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
                "detection_mode": (detection_for(settings, NUM_CAMERAS)
                                   if front_end is None else None),
                "yolo_tiled_imgsz": (list(settings.yolo_tiled_imgsz)
                                     if front_end is None
                                     and detection_for(settings, NUM_CAMERAS) == "tiled" else None),
                "detection_trigger": settings.detection_trigger if front_end is None else None,
                "ik": {
                    "type": settings.ik_type,
                    "mhe_backend": settings.mhe_backend if settings.ik_type == "mhe" else None,
                    "horizon_N": settings.N if settings.ik_type == "mhe" else None,
                    "cost_weights": list(settings.cost_weights) if settings.ik_type == "mhe" else None,
                    "mhe_profile": settings.mhe_profile if settings.ik_type == "mhe" else None,
                    "keys_to_track_list": list(settings.keys_to_track_list),
                    "locked_joints": list(settings.locked_joints),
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
                "variant": run_variant(args.cameras),
                "subject": {"height": subject_height,
                            "weight": subject_weight,
                            "gender": subject_gender},
                "frames_read": frames_read,
                "frames_written": frames_written,
                "interrupted": interrupted,
                "joint_angles_names": list(settings.joint_angles_names),
                "marker_names": list(settings.marker_names),
                # The model is rescaled from the measured markers during
                # calibration, so record the resulting kinematics: that lets a
                # viewer rebuild exactly the model the IK ran on rather than a
                # nominal one built from height and weight alone. None when no
                # frame was calibrated.
                **_calibrated_kinematics(calibrated),
            }
            with open(Path(out_dir) / "run_info.json", "w") as handle:
                json.dump(run_info, handle, indent=2)
        LOGGER.info(
            "%s: %d frames read, %d rows written to %s",
            "Interrupted" if interrupted else "Finished", frames_read, frames_written, out_dir,
        )
        _close_viewer(server, recording, interrupted)
        if interrupted:
            sys.exit(130)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Run the RT-COSMIK pipeline live, or offline over one recorded trial.",
        epilog=TRIAL_CLI_EPILOG + "\nSweep trials with a shell loop; there is no separate batch script.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--replay", default=None, metavar="DIR",
                   help="run the ONLINE path against recordings in DIR "
                        "(camera_<id>.mp4), paced as if live")
    p.add_argument("--online", action="store_true",
                   help="Capture from live cameras instead of video files")
    add_trial_arguments(p)
    p.add_argument("--landmarks", default=None, metavar="DIR",
                   help="offline only: replay the landmarks another pose estimator "
                        "computed for this trial (camera_<id>.npz in DIR, one per "
                        "--cameras id; docs/howto/pose-estimator.md) instead of running NLF")
    p.add_argument("--no-save", action="store_true", help="Visualise only, write no CSV files")
    args = p.parse_args()
    if args.landmarks and (args.online or args.replay):
        p.error("--landmarks replays an offline run's landmarks; it does not apply with "
                "--online or --replay")

    if args.online:
        set_start_method('spawn')

    main(args)