#!/usr/bin/env python3
"""Show every attached camera's live image in the viewer: to frame the cameras
before calibrating them. Ctrl-C stops.

    python3 scripts/python/core/run_cameras.py
"""
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[3] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
import logging
from multiprocessing import set_start_method

from rtcosmik.config_loader import settings
from rtcosmik.camera.cam_utils import list_cameras
from rtcosmik.front_end.preview import preview_live

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    force=True
)

LOGGER = logging.getLogger(__name__)


def main():
    # Before a calibration, the cameras are their /dev/video numbers.
    devices = sorted(list_cameras())
    if not devices:
        raise SystemExit("no camera attached (v4l2-ctl --list-devices)")
    sys.exit(preview_live(settings, "images", devices, devices, logger=LOGGER))


if __name__ == "__main__":
    set_start_method("spawn")
    main()
