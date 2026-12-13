#!/usr/bin/env python3
"""Run the pose estimator of the settings live on the rig, or offline over one
recorded trial, fuse the views into 3D points, and show them in the viewer,
coloured by side, with the cameras and their images: a check of the rig and its
calibration before a session.
"""
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[3] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
import argparse
import logging
from multiprocessing import set_start_method

from rtcosmik.config_loader import settings
from rtcosmik.calibration import Calibration
from rtcosmik.camera.cam_utils import select_live_cameras
from rtcosmik.front_end.preview import preview_live, preview_offline
from rtcosmik.utils.dataset import TRIAL_CLI_EPILOG, add_trial_arguments, resolve_trial

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    force=True
)

LOGGER = logging.getLogger(__name__)


def main(args):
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

    # The reference camera is the first with a world pose; the cameras run in its order.
    calibration = Calibration.load(cam_params_path, args.cameras)
    camera_ids = list(calibration.cameras)
    if video_paths is not None:
        by_camera = dict(zip(args.cameras, video_paths))
        video_paths = [by_camera[c] for c in camera_ids]

    if args.online:
        # The ids name calibrated cameras, not devices: open the device behind
        # each of them, and nothing else that happens to be plugged in.
        devices = select_live_cameras(cam_params_path, camera_ids)
        sys.exit(preview_live(settings, "fused", camera_ids, devices, calibration, LOGGER))
    sys.exit(preview_offline(settings, "fused", camera_ids, video_paths, calibration, LOGGER))


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Run the pose estimator and fuse its views, live or offline over one "
                    "recorded trial, and show the fused points in the viewer.",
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