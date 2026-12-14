#!/usr/bin/env python3
"""Place the cameras from a person walking, with no checkerboard or wand.

Writes the camera pairs and a world frame on the floor: z up, x along the first
camera's viewing direction, origin under that camera. The intrinsics must exist
(calibrate_cameras.py; with --no-pairs for cameras that never see the board
together).

Live, the person walks across the working area for about a minute while the
terminal says how far they have walked; 'q' or Ctrl-C finishes. --replay plays
recordings through the same live path, as cameras. --videos reads a recording
whose videos, camera_<id>.mp4, are synchronized frame by frame, as a dataset's
are; the toolbox's live recordings are not. The landmarks read are saved
(--save-landmarks), and --from-landmarks solves from them again.

    python3 scripts/python/calibration/calibrate_from_human.py --cameras 0 2 4 6
    python3 scripts/python/calibration/calibrate_from_human.py \\
        --videos <dataset>/videos/<participant>/CircularWalking --cam-params <calibration>
    python3 scripts/python/calibration/calibrate_from_human.py \\
        --from-landmarks output/calibration/walk.npz
"""
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[3] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
import argparse
import logging

import numpy as np

from rtcosmik.calibration import human
from rtcosmik.calibration.files import (
    foreign_world_poses, save_relative_poses, save_world_pose)
from rtcosmik.calibration.walk import load_walk, save_walk, view_landmarks
from rtcosmik.camera.cam_utils import intrinsics_path, load_cam_params
from rtcosmik.config_loader import settings

if __name__ in ("__main__", "__mp_main__"):
    # The live capture's processes are spawned and run this module as
    # __mp_main__: their progress lines need the same logging.
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                        force=True)
LOGGER = logging.getLogger(__name__)


def landmarks(videos, cameras, intrinsics):
    """(F, C, J, 3) landmarks of the recording, in each camera's frame."""
    from rtcosmik.front_end.estimator import EstimatorFrontEnd
    from rtcosmik.utils.VideoReader import OfflineVideoSource

    # The cameras are placed with NLF, whatever settings.pose_estimator.
    front_end = EstimatorFrontEnd(settings, intrinsics, pose_estimator="nlf")
    source = OfflineVideoSource(paths=[videos / f"camera_{c}.mp4" for c in cameras],
                                size_wh=(settings.width, settings.height))
    poses = []
    try:
        while (frames := source.read()) is not None:
            views, _ = front_end(frames)
            poses.append(view_landmarks(views, len(settings.marker_names)))
    finally:
        source.release()
    return np.asarray(poses)


def capture_live(cameras, root, intrinsics, replay, path):
    """Capture a walk with the rig, or with ``replay``'s recordings standing in
    for its cameras, and save it to ``path``."""
    from multiprocessing import Event

    from rtcosmik.calibration.walk import WalkCapture
    from rtcosmik.camera.cam_utils import select_live_cameras
    from rtcosmik.camera.camera import Camera
    from rtcosmik.saver.hotkeys import TerminalHotkeys
    from rtcosmik.utils.mp_utils import create_camera_shared_ressources, run_session

    if replay is None:
        # The ids name calibrated cameras, not devices: open the device behind
        # each of them, and nothing else that happens to be plugged in.
        sources = [f"/dev/video{index}" for index in select_live_cameras(root, cameras)]
    else:
        sources = [str(replay / f"camera_{c}.mp4") for c in cameras]
    shape = (settings.height, settings.width, 3)
    buffers, stamps, locks, counters, barrier, stop_event = \
        create_camera_shared_ressources(len(cameras), shape)
    # Replayed recordings hold their first image until the front end is loaded.
    ready = Event()
    processes = [Camera(camera, buffers[i], stamps[i], locks[i], counters[i], barrier,
                        stop_event, shape, settings.fs, settings.fourcc, source=sources[i],
                        realtime=replay is not None,
                        calibrated_event=ready if replay is not None else None)
                 for i, camera in enumerate(cameras)]
    processes.append(WalkCapture(settings, counters, buffers, locks, stamps, stop_event,
                                 intrinsics, shape, str(path), ready_event=ready))
    LOGGER.info("[WALK] walk across the area the cameras cover; 'q' or Ctrl-C finishes")
    status = run_session(processes, stop_event, barrier,
                         while_running=TerminalHotkeys({"q": stop_event.set}, logger=LOGGER),
                         logger=LOGGER)
    if status:
        raise SystemExit(status)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cameras", type=int, nargs="+", default=list(settings.cameras),
                        help="camera ids; the first is the reference")
    parser.add_argument("--cam-params", default=settings.cam_calib_path,
                        help="calibration directory, holding the intrinsics")
    walk = parser.add_mutually_exclusive_group()
    walk.add_argument("--videos", type=Path,
                      help="a recording synchronized frame by frame, camera_<id>.mp4 for "
                           "every camera, instead of the live cameras")
    walk.add_argument("--replay", type=Path, metavar="DIR",
                      help="play the recordings camera_<id>.mp4 in DIR as the live cameras; "
                           "'q' or Ctrl-C finishes once they end")
    walk.add_argument("--from-landmarks", type=Path, metavar="FILE",
                      help="solve from a walk saved before, without cameras or GPU")
    parser.add_argument("--save-landmarks", type=Path, metavar="FILE",
                        default=Path(settings.output_dir) / "calibration" / "walk.npz",
                        help="where the landmarks of the walk are saved")
    args = parser.parse_args()

    cameras, root = args.cameras, args.cam_params
    if len(cameras) < 2:
        raise SystemExit("at least two cameras are needed")
    # Before the walk: placing the cameras replaces their world poses.
    foreign = foreign_world_poses(root, cameras)
    if foreign:
        raise SystemExit(
            f"this toolbox did not write the world poses of "
            f"{', '.join(f'camera_{c}' for c in foreign)} in {root}, such as a dataset's fits "
            f"against motion capture: placing the cameras would replace them. Calibrate in a "
            f"folder of your own, holding the intrinsics:\n"
            f"  mkdir -p <folder> && cp -r {Path(root) / 'intrinsics'} <folder>/\n"
            f"then give it to --cam-params")
    recording = args.videos or args.replay
    if recording is not None:
        missing = [str(recording / f"camera_{c}.mp4") for c in cameras
                   if not (recording / f"camera_{c}.mp4").is_file()]
        if missing:
            raise SystemExit(f"missing recordings: {', '.join(missing)}")
    intrinsics = [load_cam_params(intrinsics_path(root, camera)) for camera in cameras]
    matrices = [np.asarray(K, np.float32) for K, _ in intrinsics]

    if args.from_landmarks is not None:
        poses3d, _ = load_walk(args.from_landmarks)
        if poses3d.shape[1] != len(cameras):
            raise SystemExit(f"{args.from_landmarks} holds {poses3d.shape[1]} cameras, "
                             f"not the {len(cameras)} of --cameras")
    else:
        args.save_landmarks.parent.mkdir(parents=True, exist_ok=True)
        if args.videos is not None:
            poses3d = landmarks(args.videos, cameras, matrices)
            # A file holds no capture times.
            save_walk(args.save_landmarks, poses3d, np.full(poses3d.shape[:2], np.nan))
        else:
            capture_live(cameras, root, matrices, args.replay, args.save_landmarks)
            poses3d, _ = load_walk(args.save_landmarks)
        print(f"landmarks saved to {args.save_landmarks}; --from-landmarks solves from them again")

    try:
        result = human.calibrate(poses3d)
    except human.DegenerateRecording as error:
        raise SystemExit(f"cannot calibrate on this walk: {error}")

    save_relative_poses(result.poses, intrinsics, cameras, root)
    for camera, (R, T), residual in zip(cameras[1:], result.poses[1:], result.residual_m[1:]):
        print(f"camera_{camera}: {np.linalg.norm(T):.3f} m from camera_{cameras[0]}, "
              f"views agree to {1e3 * residual:.0f} mm")
    world_R, world_T = human.floor_frame(result.points, settings.marker_names)
    save_world_pose(world_R, world_T, cameras[0], root)
    print(f"camera_{cameras[0]} is {world_T[2]:.2f} m above the floor\nwritten to {root}")


if __name__ == "__main__":
    from multiprocessing import set_start_method
    # As run_pipeline.py: the camera processes are spawned, never forked.
    set_start_method("spawn")
    main()
