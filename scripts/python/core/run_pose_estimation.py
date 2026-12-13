#!/usr/bin/env python3
"""Run the pose estimator of the settings (settings.pose_estimator) live on the
rig, or offline over one recorded trial, and show each view's landmarks and
tracked box over its image: a check of the rig before a session.
"""
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[3] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import argparse

from pathlib import Path

import cv2
import numpy as np
from rtcosmik.front_end.estimator import EstimatorFrontEnd
from rtcosmik.front_end.preview import DisplayConsumer
from rtcosmik.config_loader import settings
from rtcosmik.calibration import Calibration
from rtcosmik.camera.cam_utils import select_live_cameras
from rtcosmik.camera.camera import Camera
from rtcosmik.utils.mp_utils import create_camera_shared_ressources, run_session
from rtcosmik.utils.VideoReader import OfflineVideoSource
from rtcosmik.utils.dataset import TRIAL_CLI_EPILOG, add_trial_arguments, resolve_trial

from multiprocessing import set_start_method

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    force=True
)

def main(args):
    # Determine size
    W = settings.width
    H =settings.height
    if args.online:
        cam_params_path = settings.cam_calib_path
        video_paths = None
    else:
        cam_params_path, video_paths, _, _ = resolve_trial(args)
        if len(video_paths) != len(args.cameras):
            raise ValueError(
                f"{len(video_paths)} videos but {len(args.cameras)} cameras requested; "
                "pass --cameras matching the videos, in the same order"
            )

    # The cameras run in the order of the rig's calibration (Calibration.load).
    calibration = Calibration.load(cam_params_path, args.cameras)
    camera_ids = list(calibration.cameras)
    if video_paths is not None:
        by_camera = dict(zip(args.cameras, video_paths))
        video_paths = [by_camera[c] for c in camera_ids]

    if args.online:
        # The ids name calibrated cameras, not devices: open the device behind
        # each of them, and nothing else that happens to be plugged in.
        devices = select_live_cameras(cam_params_path, camera_ids)
        NUM_CAMERAS = len(camera_ids)
        FRAME_SHAPE = (H, W, 3)
        camera_buffers, camera_timestamps, camera_locks, frame_counters, camera_barrier, stop_event = create_camera_shared_ressources(NUM_CAMERAS, FRAME_SHAPE)

        # Create camera processes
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
                source=f"/dev/video{devices[i]}")
            for i in range(NUM_CAMERAS)
        ]

        # Create display consumer
        display = DisplayConsumer(
            settings=settings,
            frame_counters=frame_counters,
            camera_buffers=camera_buffers,
            camera_locks=camera_locks,
            timestamp_buffers=camera_timestamps,
            stop_event=stop_event,
            calibration=calibration,
            frame_shape=FRAME_SHAPE,
            num_cameras=NUM_CAMERAS,
        )

        processes = camera_processes + [display]

        status = run_session(processes, stop_event, camera_barrier)
        if status:
            sys.exit(status)

    else: # offline mode
        paths = video_paths

        src = OfflineVideoSource(paths=paths, size_wh=(W, H), loop=False)
        try:


            front_end = EstimatorFrontEnd(settings, calibration.intrinsics, image_size=(W, H))

            cv2.namedWindow("Visualization", cv2.WINDOW_NORMAL)

            while True:
                frames = src.read()
                if frames is None:
                    break

                _, infer_ms = front_end(frames)

                print(f"Timings to perform inference = {infer_ms}")

                vis_frames = front_end.draw(frames)
                vis = np.hstack(vis_frames)

                cv2.imshow("Visualization", vis)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    break
        finally:
            # Explicit teardown: an unreleased decoder never exits on
            # its own, it blocks on a full pipe holding GPU memory.
            src.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Run the pose estimator live, or offline over one recorded trial.",
        epilog=TRIAL_CLI_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--online", action="store_true",
                   help="Capture from live cameras instead of video files")
    add_trial_arguments(p)
    args = p.parse_args()

    if args.online:
        set_start_method('spawn')

    main(args)