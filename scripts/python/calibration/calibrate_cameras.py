#!/usr/bin/env python3
"""Calibrate the cameras with a checkerboard: intrinsics, then each adjacent pair.

Move the board through the working area, holding it still in each place: a set
of images, one per camera, is saved by itself each time the board is still in a
new place, and the window says when there are enough.

A single camera, enough for joint angles, gets its intrinsics only, and so do
cameras that never see the board together with --no-pairs: facing cameras, for
instance, which calibrate_from_human.py then places.

    python3 scripts/python/calibration/calibrate_cameras.py --cameras 0 2 4 6
    python3 scripts/python/calibration/calibrate_cameras.py --cameras 0 2 --from-images --no-show
"""
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[3] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
import argparse
import glob
import os
import time

import cv2
import numpy as np

from rtcosmik.config_loader import settings
from rtcosmik.camera.cam_utils import (
    intrinsics_path, load_cam_params, load_camera_manifest, select_live_cameras)
from rtcosmik.calibration.checkerboard import (
    PAIR_VIEWS_GOAL, ShotSelector, board_bulge, calibrate_intrinsics, calibrate_stereo_pair,
    checkerboard_grid, count_shared_checkerboard_views, find_checkerboard)
from rtcosmik.calibration.files import (
    foreign_world_poses, foreign_world_poses_message, remove_stereo_poses, save_camera_manifest,
    save_intrinsics, save_stereo_pose)

# A pair with fewer shared views is not solved.
MIN_SHARED_VIEWS = 6


def images_glob(images_root, camera_id):
    return os.path.join(images_root, f"images_calib_cam_{camera_id}", "color", "*.png")


BARS = ("X", "Y", "Size", "Skew")
TILE = (640, 480)
GREEN, ORANGE, WHITE = (0, 200, 0), (0, 165, 255), (255, 255, 255)
FLASH = 0.3  # s, a green frame around the views once saved


def draw_capture(frames, camera_ids, corners, selector, size, flash, saved):
    """Every camera's view, with the board's corners (coloured when still) and its
    coverage bars, over a line with the pairs' shared views."""
    bars, pairs = selector.progress()
    tiles = []
    for frame, camera_id in zip(frames, camera_ids):
        tile = cv2.resize(frame, TILE, interpolation=cv2.INTER_NEAREST)
        if corners[camera_id] is not None:
            scale = np.array(TILE, np.float32) / frame.shape[1::-1]
            cv2.drawChessboardCorners(tile, size, (corners[camera_id] * scale).astype(np.float32),
                                      selector.still(camera_id))
        cv2.putText(tile, f"cam {camera_id}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, GREEN, 2)
        cv2.rectangle(tile, (4, 48), (228, 54 + 26 * len(BARS)), (0, 0, 0), -1)
        for row, (name, value) in enumerate(zip(BARS, bars[camera_id])):
            top = 54 + 26 * row
            cv2.rectangle(tile, (70, top), (70 + int(150 * value), top + 18),
                          GREEN if value >= 1.0 else ORANGE, -1)
            cv2.rectangle(tile, (70, top), (220, top + 18), WHITE, 1)
            cv2.putText(tile, name, (12, top + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1)
        if flash:
            cv2.rectangle(tile, (0, 0), (TILE[0] - 1, TILE[1] - 1), GREEN, 12)
        tiles.append(tile)
    view = np.hstack(tiles)

    status = [f"cam {a}-{b}: {count}/{PAIR_VIEWS_GOAL} shared" for (a, b), count in pairs.items()]
    status.append(f"{saved} saved")
    status.append("enough: q to calibrate" if selector.enough() else "q finishes")
    line = np.zeros((40, view.shape[1], 3), np.uint8)
    cv2.putText(line, "   ".join(status), (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                GREEN if selector.enough() else WHITE, 2)
    return np.vstack([view, line])


def capture(root, camera_ids, pairs, images_root):
    """Show the live views and save the board's views by themselves; q finishes.

    A set of images, one per camera, is saved each time the board is held still
    in a new place (checkerboard.ShotSelector); bars on each view show how well
    it is covered, and the window and the terminal say when there are enough.
    The previous capture's images of these cameras are deleted first.

    Each camera is the device behind its id (select_live_cameras): by its USB
    port when the calibration in ``root`` records one, so calibrating some
    cameras again takes the same cameras; by its v4l2 index otherwise, which a
    first calibration thereby makes the id. Returns the v4l2 index of each
    camera, by id.
    """
    devices = dict(zip(camera_ids, select_live_cameras(root, camera_ids)))
    captures = [cv2.VideoCapture(devices[camera_id], cv2.CAP_V4L2) for camera_id in camera_ids]
    for cap in captures:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*settings.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.height)
        cap.set(cv2.CAP_PROP_FPS, settings.fs)

    folders = [os.path.dirname(images_glob(images_root, c)) for c in camera_ids]
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        previous = glob.glob(os.path.join(folder, "img_*.png"))
        for path in previous:
            os.remove(path)
        if previous:
            print(f"Deleted the previous capture's {len(previous)} images in {folder}")

    size, _ = checkerboard_grid()
    selector = None
    print("Move the checkerboard through the working area and hold it still in each place:\n"
          "each new view is saved by itself. ESC or q finishes.")
    saved, told, flash_until = 0, False, 0.0
    try:
        while True:
            frames = [cap.read()[1] for cap in captures]
            if any(frame is None for frame in frames):
                continue
            if selector is None:
                selector = ShotSelector({camera_id: frame.shape[1::-1]
                                         for camera_id, frame in zip(camera_ids, frames)},
                                        pairs, size)
            corners = {camera_id: find_checkerboard(frame, size, refine=False, fast=True)
                       for camera_id, frame in zip(camera_ids, frames)}
            if selector.offer(corners):
                for frame, folder in zip(frames, folders):
                    cv2.imwrite(os.path.join(folder, f"img_{saved}.png"), frame)
                saved += 1
                flash_until = time.monotonic() + FLASH
                print(f"  saved view set {saved}")
            if not told and selector.enough():
                print("  enough views: q to calibrate")
                told = True
            cv2.imshow("calibration", draw_capture(frames, camera_ids, corners, selector, size,
                                                   time.monotonic() < flash_until, saved))

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        for cap in captures:
            cap.release()
        cv2.destroyAllWindows()
    return devices


def parse_labels(items):
    labels = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"--labels expects ID=NAME, got {item!r}")
        key, value = item.split("=", 1)
        labels[int(key)] = value
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cameras", type=int, nargs="+", default=list(settings.cameras),
                        help="camera ids, in rig order; adjacent ones are paired")
    parser.add_argument("--cam-params", default=settings.cam_calib_path,
                        help="calibration directory to write")
    parser.add_argument("--images", metavar="DIR",
                        default=os.path.join(settings.output_dir, "calibration"),
                        help="where the images_calib_cam_<id>/ folders are")
    parser.add_argument("--from-images", action="store_true",
                        help="skip capture and calibrate from the images on disk")
    parser.add_argument("--no-show", action="store_true",
                        help="do not open detection windows; needed without a display")
    parser.add_argument("--no-pairs", action="store_true",
                        help="intrinsics only: the cameras are placed by "
                             "calibrate_from_human.py instead")
    parser.add_argument("--labels", nargs="+", default=None, metavar="ID=NAME",
                        help="names for the cameras, e.g. 0=front_left 2=front_right")
    args = parser.parse_args()

    cameras, root = args.cameras, args.cam_params
    # Before the capture: a dataset's folder keeps the calibration it came with.
    foreign = foreign_world_poses(root, cameras)
    if foreign:
        raise SystemExit(foreign_world_poses_message(
            root, foreign, "its intrinsics and stereo pairs would be overwritten")
            + ": give --cam-params a new folder")
    labels = parse_labels(args.labels)

    pairs = [] if args.no_pairs else list(zip(cameras[:-1], cameras[1:]))
    devices = {} if args.from_images else capture(root, cameras, pairs, args.images)

    print("\nIntrinsics")
    boards = {}
    for camera_id in cameras:
        pattern = images_glob(args.images, camera_id)
        if not os.path.isdir(os.path.dirname(pattern)):
            raise SystemExit(f"no images for camera {camera_id}: {os.path.dirname(pattern)}")
        try:
            reproj, mtx, dist, boards[camera_id] = calibrate_intrinsics(
                pattern, show=not args.no_show)
        except ValueError:
            raise SystemExit(f"  camera_{camera_id}: no view shows the checkerboard in "
                             f"{os.path.dirname(pattern)}") from None
        path = save_intrinsics(mtx, dist, reproj, camera_id, root)
        print(f"  camera_{camera_id}: reprojection {float(reproj):.4f} px -> "
              f"{os.path.relpath(path, root)}")
        print(f"    the board bulges by {board_bulge(boards[camera_id]) * 1e3:.1f} mm "
              f"(taken into account)")

    if pairs:
        print("\nStereo pairs")
    else:
        print("\nNo stereo pair: " + ("--no-pairs" if len(cameras) > 1 else "a single camera"))
    stereo = []
    for cam_a, cam_b in pairs:
        pattern_a, pattern_b = images_glob(args.images, cam_a), images_glob(args.images, cam_b)
        shared, total = count_shared_checkerboard_views(pattern_a, pattern_b)
        if shared < MIN_SHARED_VIEWS:
            raise SystemExit(
                f"  camera_{cam_a} -> camera_{cam_b}: only {shared} of {total} shots "
                f"show the checkerboard to both cameras (need {MIN_SHARED_VIEWS}).\n"
                f"  Capture more shots with the board where the two views overlap.")
        mtx_a, dist_a = load_cam_params(intrinsics_path(root, cam_a))
        mtx_b, dist_b = load_cam_params(intrinsics_path(root, cam_b))
        rmse, R, T = calibrate_stereo_pair(mtx_a, dist_a, mtx_b, dist_b,
                                           pattern_a, pattern_b, show=not args.no_show,
                                           board=(boards[cam_a] + boards[cam_b]) / 2)
        stereo.append((mtx_a, dist_a, mtx_b, dist_b, R, T, rmse, cam_a, cam_b))
        print(f"  camera_{cam_a} -> camera_{cam_b}: {shared}/{total} shared views, "
              f"rmse {float(rmse):.4f}, baseline {np.linalg.norm(T):.4f} m")
    # Every pair solved: the new chain replaces the pairs between these cameras.
    if stereo:
        remove_stereo_poses(root, cameras)
    for pair in stereo:
        path = save_stereo_pose(*pair, root)
        print(f"  -> {os.path.relpath(path, root)}")

    manifest = save_camera_manifest(root, cameras, labels, devices)
    print(f"\nRecorded the rig in {os.path.relpath(manifest, root)}:")
    entries = load_camera_manifest(root)
    for camera_id in cameras:
        entry = entries[camera_id]
        print(f"  {entry.get('label', f'camera_{camera_id}')}: "
              f"{entry.get('model', 'unknown')} on port {entry.get('bus_info', 'unknown')}")

    print(f"\nWritten under {root}")
    if args.no_pairs and len(cameras) > 1:
        print("Place the cameras next: scripts/python/calibration/calibrate_from_human.py")
    else:
        print("Set the world frame next: scripts/python/calibration/set_world_frame.py")


if __name__ == "__main__":
    main()
