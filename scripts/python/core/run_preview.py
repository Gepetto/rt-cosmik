#!/usr/bin/env python3
"""Check a rig before a session: what its cameras see, up to one stage of the pipeline."""
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[3] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
import argparse
import logging
from multiprocessing import set_start_method

from rtcosmik.camera.cam_utils import list_cameras
from rtcosmik.config_loader import settings
from rtcosmik.front_end.preview import MODES, preview_live, preview_offline
from rtcosmik.utils.dataset import add_trial_arguments, load_trial

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    force=True
)

LOGGER = logging.getLogger(__name__)


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Show the cameras in the viewer, live, or over the recorded trial named:\n"
                    "  cameras    their images, before any calibration: every camera attached\n"
                    "  landmarks  the pose estimator's landmarks and box, over each view\n"
                    "  fused      the views fused into 3D points: a check of the calibration",
        epilog="Over a recorded trial:\n"
               "  %(prog)s fused --dataset /path/to/COMFI --participant 1012 --task Lifting",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("show", choices=MODES)
    add_trial_arguments(p)
    p.set_defaults(cameras=None)
    args = p.parse_args(argv)

    attached = args.show == "cameras" and args.cameras is None
    args.cameras = args.cameras or list(settings.cameras)
    if args.dataset or args.trial_dir or args.videos:
        trial = load_trial(args)
        return preview_offline(settings, args.show, list(trial.calibration.cameras), trial.videos,
                               trial.calibration, LOGGER)
    set_start_method("spawn")
    if attached:
        args.cameras = sorted(list_cameras())
        if not args.cameras:
            p.exit(1, "no camera attached (v4l2-ctl --list-devices)\n")
    # Before a calibration, the cameras are their /dev/video numbers.
    cam_params = None if args.show == "cameras" else args.cam_params or settings.cam_calib_path
    try:
        return preview_live(settings, args.show, args.cameras, cam_params, LOGGER)
    except (FileNotFoundError, RuntimeError) as exc:
        LOGGER.error("[ERR] %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
