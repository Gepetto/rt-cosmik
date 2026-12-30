#!/usr/bin/env python3
"""Set the world frame by pointing a wand at known positions.

    default    a frame marked on the ground, 3 pointed positions
    --robot    the robot base, 4 pointed positions

Hold the wand still at each position in turn: it is saved after a couple of
seconds, and the capture ends with the last position.

Each position is measured by all the cameras together, through the stereo pairs
of calibrate_cameras.py. Only the first camera gets a world pose; the others are
placed from it through the same pairs.

    python3 scripts/python/calibration/set_world_frame.py --cameras 0 2 4 6
    python3 scripts/python/calibration/set_world_frame.py --cameras 0 2 --robot --from-images --no-show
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
from rtcosmik.camera.cam_utils import select_live_cameras
from rtcosmik.calibration.files import (
    chain_relative_poses, foreign_world_poses, foreign_world_poses_message, intrinsics_path,
    load_cam_params, save_world_pose)
from rtcosmik.calibration.world_frame import (
    HOLD, WandHold, expected_marker, ground_frame, invert_pose, off_square, robot_frame, several_markers,
    wand_corners, wand_corners_in_images, wand_detector, wand_pose_in_camera, wand_positions)

CHECK_AXIS_LENGTH = 0.1  # m, axes drawn on the check image
# px rms between the corners a camera saw and the marker all of them agree on:
# a few tenths on a sound rig, over 1 with a camera turned by a degree.
DISAGREEMENT_WARN_PX = 1.0
# deg from square, for the robot's 4 positions: 1 cm off on lines 20 cm long is 3.
OFF_SQUARE_WARN = 5.0

# frame -> (construction, what to point at in turn, description)
FRAMES = {
    "ground": (ground_frame, ("the origin", "a point along x", "a point of the floor on the y side"),
               "a frame marked on the ground"),
    "robot": (robot_frame, ("a point beside the base, on its y side", "the point across the base",
                            "a point behind the base, on its y side", "the point across from it"),
              "the robot base"),
}
GREEN, WHITE = (0, 200, 0), (255, 255, 255)
FLASH = 0.3  # s, a green frame around the views once a position is saved


def images_glob(images_root, camera_id):
    return os.path.join(images_root, f"images_world_cam_{camera_id}", "color", "*.png")


def draw_wand_overlay(shown, corners, camera_matrix, dist_coeffs):
    """Draw the wand's axes and its tip, the point a hold records, from its
    marker's corners."""
    pose = wand_pose_in_camera(corners, camera_matrix, dist_coeffs)
    if pose is None:
        return
    tip, rvec, tvec = pose
    cv2.drawFrameAxes(shown, camera_matrix, dist_coeffs, rvec, tvec,
                      settings.wand_marker_size / 2)
    image_points, _ = cv2.projectPoints(tip.reshape(1, 3), np.zeros(3), np.zeros(3),
                                        camera_matrix, dist_coeffs)
    point = image_points.reshape(2)
    if not np.all(np.isfinite(point)):
        return
    tip_xy = tuple(int(v) for v in np.round(point))
    marker_xy = tuple(int(v) for v in np.round(corners.reshape(-1, 2).mean(axis=0)))
    cv2.line(shown, marker_xy, tip_xy, (0, 255, 255), 2)
    cv2.drawMarker(shown, tip_xy, (0, 0, 255), cv2.MARKER_CROSS, 40, 3)
    cv2.putText(shown, f"tip {tip[2]:.2f} m", (tip_xy[0] + 24, tip_xy[1]),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)


def draw_capture(frames, camera_ids, detections, intrinsics, positions, saved, countdown,
                 flash):
    """Every camera's view with the wand drawn, over a line naming the next position
    and the countdown of its hold."""
    tiles = []
    for frame, camera_id in zip(frames, camera_ids):
        shown = frame.copy()
        corners, ids = detections[camera_id]
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(shown, corners, ids)
        wand = wand_corners(corners, ids)
        if wand is not None:
            draw_wand_overlay(shown, wand, *intrinsics[camera_id])
        else:
            several = several_markers(ids)
            cv2.putText(shown, f"markers {several}: set wand_marker_id" if several
                        else f"no wand{expected_marker()}",
                        (24, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 255), 3)
        tile = cv2.resize(shown, (640, 480), interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile, f"cam {camera_id}", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, GREEN, 2)
        if flash:
            cv2.rectangle(tile, (0, 0), (639, 479), GREEN, 12)
        tiles.append(tile)
    view = np.hstack(tiles)

    line = np.zeros((40, view.shape[1], 3), np.uint8)
    if saved < len(positions):
        cv2.rectangle(line, (12, 10), (12 + int(150 * countdown), 30), GREEN, -1)
        cv2.rectangle(line, (12, 10), (162, 30), WHITE, 1)
        cv2.putText(line, f"position {saved + 1} of {len(positions)}: {positions[saved]}",
                    (180, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    return np.vstack([view, line])


def capture(root, camera_ids, images_root, positions, intrinsics):
    """Save one image per camera at each position, once the wand is held still there.

    The wand is pointed at each of ``positions`` in turn and held still for
    HOLD seconds (world_frame.WandHold): a countdown fills meanwhile, any
    movement restarts it. The capture ends with the last position; ESC or q
    stops it before, u takes back the last position saved. The previous
    capture's images of these cameras are deleted first.

    Each camera is the device behind its id (select_live_cameras): by its USB
    port when the calibration in ``root`` records one, so a recabled or
    rebooted rig still pairs each view with its own intrinsics. The live views
    are always shown: the keys reach the script only through its window.
    """
    captures = [cv2.VideoCapture(index, cv2.CAP_V4L2)
                for index in select_live_cameras(root, camera_ids)]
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

    detector = wand_detector()
    hold = WandHold()
    print(f"Point the wand at each of the {len(positions)} positions in turn and hold it "
          f"still for {HOLD:g} s:\neach is saved by itself. u undoes the last one, ESC or q stops.")
    print(f"  position 1 of {len(positions)}: {positions[0]}")
    saved, flash_until, told = 0, 0.0, set()
    try:
        while saved < len(positions):
            frames = [cap.read()[1] for cap in captures]
            if any(frame is None for frame in frames):
                continue
            detections = {}
            for frame, camera_id in zip(frames, camera_ids):
                corners, ids, _ = detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
                detections[camera_id] = (corners, ids)
            now = time.monotonic()
            markers = {camera_id: wand_corners(corners, ids)
                       for camera_id, (corners, ids) in detections.items()}
            for camera_id, (_, ids) in detections.items():
                several = several_markers(ids)
                if several and camera_id not in told:
                    told.add(camera_id)
                    print(f"  camera_{camera_id} sees markers {several}: none is taken for "
                          f"the wand until wand_marker_id names it in settings.py")
            if hold.offer(markers, now):
                for frame, folder in zip(frames, folders):
                    cv2.imwrite(os.path.join(folder, f"img_{saved}.png"), frame)
                saved += 1
                flash_until = now + FLASH
                following = (f"; next, {saved + 1}: {positions[saved]}"
                             if saved < len(positions) else "")
                print(f"\a  saved position {saved} of {len(positions)}{following}")
                blind = [f"camera_{camera_id}" for camera_id, found in markers.items() if found is None]
                if blind:
                    print(f"  warning: {', '.join(blind)} did not see the wand there, and will not "
                          f"count for any position: press u and hold it where every camera sees it")
            cv2.imshow("world frame", draw_capture(frames, camera_ids, detections, intrinsics,
                                                   positions, saved, hold.progress(now),
                                                   now < flash_until))

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("u") and saved:
                saved -= 1
                for folder in folders:
                    os.remove(os.path.join(folder, f"img_{saved}.png"))
                print(f"  position {saved + 1} undone; again, {saved + 1}: {positions[saved]}")
    finally:
        for cap in captures:
            cap.release()
        cv2.destroyAllWindows()
    if saved == len(positions):
        print("  all positions captured")


def save_world_frame_check(camera_ids, reference, world_R_cam, world_T_cam, relative,
                           intrinsics, images_root, root, show=True):
    """Draw the saved world frame on one image per camera, the others through the stereo pairs."""
    ref_R_world, ref_T_world = invert_pose(world_R_cam, world_T_cam)

    tiles = []
    for camera_id in camera_ids:
        names = sorted(glob.glob(images_glob(images_root, camera_id)))
        image = cv2.imread(names[0], 1) if names else None
        if image is None:
            continue
        # p_cam = R_i p_ref + T_i
        R_i, T_i = relative[camera_id]
        cam_R_world = R_i @ ref_R_world
        cam_T_world = R_i @ ref_T_world + T_i

        K, D = intrinsics[camera_id]
        cv2.drawFrameAxes(image, K, D, cv2.Rodrigues(cam_R_world)[0],
                          cam_T_world.reshape(3, 1), CHECK_AXIS_LENGTH, 4)
        role = "reference" if camera_id == reference else "chained"
        cv2.putText(image, f"cam {camera_id} ({role})", (24, 64),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 4)
        cv2.putText(image, os.path.basename(names[0]), (24, 118),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        tiles.append(cv2.resize(image, (640, 480), interpolation=cv2.INTER_AREA))
    if not tiles:
        return None

    check = np.hstack(tiles)
    path = os.path.join(root, "world_frame_check.png")
    cv2.imwrite(path, check)
    if show:
        cv2.imshow("world frame check", check)
        print("  press any key on the check window to finish")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return path


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", action="store_true",
                        help="the robot base as world frame (4 pointed positions) "
                             "instead of a frame on the ground (3)")
    parser.add_argument("--cameras", type=int, nargs="+", default=list(settings.cameras),
                        help="cameras that see the wand; the first is the reference")
    parser.add_argument("--cam-params", default=settings.cam_calib_path,
                        help="calibration directory, holding the intrinsics and stereo pairs")
    parser.add_argument("--images", metavar="DIR",
                        default=os.path.join(settings.output_dir, "calibration"),
                        help="where the images_world_cam_<id>/ folders are")
    parser.add_argument("--from-images", action="store_true",
                        help="skip capture and solve from the images on disk")
    parser.add_argument("--no-show", action="store_true",
                        help="do not open the check window; capturing always opens one")
    args = parser.parse_args()

    cameras, root = args.cameras, args.cam_params
    # Before the capture: the world frame replaces the reference camera's pose.
    foreign = foreign_world_poses(root, cameras[:1])
    if foreign:
        raise SystemExit(
            foreign_world_poses_message(root, foreign, "the world frame would replace them")
            + f", holding the intrinsics and the stereo pairs:\n"
            f"  mkdir -p <folder>/extrinsics && cp -r {os.path.join(root, 'intrinsics')} <folder>/"
            f" && cp -r {os.path.join(root, 'extrinsics', 'cam_to_cam')} <folder>/extrinsics/\n"
            f"then give it to --cam-params")
    build_frame, positions, frame_name = FRAMES["robot" if args.robot else "ground"]
    required_images = len(positions)

    intrinsics = {}
    for camera_id in cameras:
        path = intrinsics_path(root, camera_id)
        if not os.path.isfile(path):
            raise SystemExit(f"missing intrinsics for camera {camera_id}: {path}\n"
                             f"run ./rtcosmik calibrate cameras first")
        intrinsics[camera_id] = load_cam_params(path)

    if not args.from_images:
        capture(root, cameras, args.images, positions, intrinsics)

    reference = cameras[0]

    print(f"\nWand measurements ({frame_name} as world frame)")
    seen = {}
    for camera_id in cameras:
        pattern = images_glob(args.images, camera_id)
        count = len(glob.glob(pattern))
        if count != required_images:
            hint = "" if count == 0 else \
                f": these look like images for the {'ground' if args.robot else 'robot'} frame"
            print(f"  camera_{camera_id}: {count} images "
                  f"(need {required_images}), skipped{hint}")
            continue
        try:
            seen[camera_id] = wand_corners_in_images(pattern, required_images)
        except ValueError as error:
            print(f"  camera_{camera_id}: {error}, skipped")

    if reference not in seen:
        raise SystemExit(
            f"the reference camera {reference} has no usable wand measurement")

    relative = chain_relative_poses(root, cameras)
    points, errors = wand_positions(seen, intrinsics, relative)
    for camera_id, error in errors.items():
        print(f"  camera_{camera_id}: the marker's corners within {error:.2f} px")
    if max(errors.values()) > DISAGREEMENT_WARN_PX:
        print("  warning: the cameras disagree on where the wand is. Either a camera moved since "
              "it was calibrated, or wand_marker_size is not the marker's.")

    if args.robot and off_square(points) > OFF_SQUARE_WARN:
        print(f"  warning: the 4 positions are {off_square(points):.0f} deg from square, and turn the "
              f"frame as much: point 1 and 2, then 3 and 4, straight across the base, and do it again.")

    # The frame is built in the reference camera's coordinates; the camera in
    # the world is its inverse.
    cam_T_world, cam_R_world = build_frame(points)
    world_R_cam, world_T_cam = invert_pose(cam_R_world, cam_T_world)

    path = save_world_pose(world_R_cam, world_T_cam, reference, root)
    print(f"\nWorld pose -> {os.path.relpath(path, root)}")
    print(f"  camera_{reference} is at {np.round(world_T_cam, 3)} m in the world. "
          f"If this is not where the camera is, the pose is wrong.")

    check = save_world_frame_check(cameras, reference, world_R_cam, world_T_cam, relative,
                                   intrinsics, args.images, root, show=not args.no_show)
    if check:
        print(f"\nWorld frame drawn on one image per camera -> "
              f"{os.path.relpath(check, root)}")
        print("  the axes must sit on the pointed frame; x red, y green, z blue")

    print(f"\nWritten under {root}")


if __name__ == "__main__":
    main()
