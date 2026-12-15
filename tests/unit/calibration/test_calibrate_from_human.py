"""calibrate_from_human.py: the landmarks it reads from a recording, and what it writes.

The pose estimator and the video decoder are replaced by fakes, so no GPU, model
or video is needed; so is the live capture, whose process test_walk covers. The
walk is test_human's: a body walking a circuit among four cameras of known
extrinsics.
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../src")))

from rtcosmik import model_weights  # noqa: E402
from rtcosmik.calibration import files  # noqa: E402
from rtcosmik.calibration.human import FOOT_LANDMARKS  # noqa: E402
from rtcosmik.calibration.walk import load_walk, save_walk  # noqa: E402
from rtcosmik.camera import cam_utils  # noqa: E402
from rtcosmik.config_loader import settings  # noqa: E402
from rtcosmik.front_end.nlf import estimator as nlf_estimator  # noqa: E402
from rtcosmik.utils import VideoReader  # noqa: E402

from .test_human import CAMERAS, body, circuit, errors  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "python" / "calibration" \
    / "calibrate_from_human.py"
CAMERA_IDS = [0, 2, 4, 6]
K = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]])


def load_script():
    spec = importlib.util.spec_from_file_location("calibrate_from_human", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_main(module, *arguments):
    argv, sys.argv = sys.argv, [str(SCRIPT), *arguments]
    try:
        module.main()
    finally:
        sys.argv = argv


# --- the landmarks of a recording ----------------------------------------------

class FakeSource:
    """Three frames of every video, as OfflineVideoSource gives them."""
    opened = []

    def __init__(self, paths, size_wh):
        self.paths, self.size_wh = list(paths), size_wh
        self.frames, self.released = 3, False
        FakeSource.opened.append(self)

    def read(self):
        if not self.frames:
            return None
        self.frames -= 1
        return [np.zeros((4, 4, 3), np.uint8) for _ in self.paths]

    def release(self):
        self.released = True


def millimetres(frame, view):
    """The landmarks NLF reports for a view in a frame, in millimetres."""
    count = len(settings.marker_names)
    return 1000.0 * (frame + 1) + 10.0 * view + np.arange(3 * count, dtype=float).reshape(count, 3)


class FakeEstimator:
    """NLF's output for two views; the second sees nobody on the second frame."""
    built = []

    def __init__(self, **arguments):
        self.arguments, self.frame, self.held_views = arguments, 0, ()
        FakeEstimator.built.append(self)

    def estimate_from_frames(self, frames):
        count = len(settings.marker_names)
        poses2d, poses3d, sigmas = [], [], []
        for view in range(len(frames)):
            if self.frame == 1 and view == 1:
                poses2d.append([]), poses3d.append([]), sigmas.append([])
                continue
            poses2d.append([torch.zeros(count, 2)])
            poses3d.append([torch.tensor(millimetres(self.frame, view), dtype=torch.float32)])
            sigmas.append([torch.full((count,), 0.04)])
        self.frame += 1
        return {"poses2d": poses2d, "poses3d": poses3d, "uncertainties": sigmas}, {}, None, None


def recordings(folder):
    for camera_id in (0, 2):
        (folder / f"camera_{camera_id}.mp4").touch()
    return folder


def test_landmarks_are_each_views_in_metres_from_the_settings_front_end(monkeypatch, tmp_path):
    FakeSource.opened, FakeEstimator.built = [], []
    monkeypatch.setattr(VideoReader, "OfflineVideoSource", FakeSource)
    monkeypatch.setattr(nlf_estimator, "NLFEstimator", FakeEstimator)
    monkeypatch.setattr(model_weights, "detector_engine", lambda *_: "detector.engine")
    intrinsics = [K.astype(np.float32), (K + 1.0).astype(np.float32)]

    poses = load_script().landmarks(recordings(tmp_path), [0, 2], intrinsics)

    count = len(settings.marker_names)
    assert poses.shape == (3, 2, count, 3)
    assert np.allclose(poses[0, 1], millimetres(0, 1) / 1000.0)
    assert np.allclose(poses[2, 0], millimetres(2, 0) / 1000.0)
    assert np.isnan(poses[1, 1]).all() and np.isfinite(poses[1, 0]).all()
    (source,) = FakeSource.opened
    assert source.paths == [str(tmp_path / f"camera_{camera_id}.mp4") for camera_id in (0, 2)]
    assert source.size_wh == (settings.width, settings.height)
    assert source.released
    (estimator,) = FakeEstimator.built
    expected = {**model_weights.estimator_arguments(settings, 2, "nlf"),
                "image_size": (settings.width, settings.height), "cam_Ks": intrinsics,
                "surface_indices": None}
    assert estimator.arguments.keys() == expected.keys()
    assert all(np.array_equal(estimator.arguments[k], v) if k == "cam_Ks"
               else estimator.arguments[k] == v for k, v in expected.items())


def test_the_landmarks_come_from_nlf_whatever_the_pose_estimator(monkeypatch, tmp_path):
    """Placing the cameras uses NLF; with InstantHMR chosen, NLF got InstantHMR's
    arguments too, and stopped on the first of them."""
    FakeSource.opened, FakeEstimator.built = [], []
    monkeypatch.setattr(VideoReader, "OfflineVideoSource", FakeSource)
    monkeypatch.setattr(nlf_estimator, "NLFEstimator", FakeEstimator)
    monkeypatch.setattr(model_weights, "detector_engine", lambda *_: "detector.engine")
    monkeypatch.setattr(settings, "pose_estimator", "instanthmr")

    load_script().landmarks(recordings(tmp_path), [0, 2], [K.astype(np.float32)] * 2)

    (estimator,) = FakeEstimator.built
    assert "nlf_path" in estimator.arguments
    assert "instanthmr_dir" not in estimator.arguments


# --- what the script writes -------------------------------------------------------

def walk_in_cameras(path):
    """(F, C, J, 3) landmarks of settings.marker_names, in each camera's frame, for a walk."""
    names = list(settings.marker_names)
    rng = np.random.default_rng(2)
    points = rng.uniform([-0.15, -0.25, 0.3], [0.15, 0.25, 1.5], (len(names), 3))
    template = body()
    points[names.index("Head")] = template[0]
    for row, name in zip(template[1:7], FOOT_LANDMARKS):
        points[names.index(name)] = row
    world = points[None] + np.concatenate([path, np.zeros((len(path), 1))], axis=1)[:, None]
    return np.stack([world @ R.T + T for R, T in CAMERAS], axis=1)


@pytest.fixture
def rig(tmp_path):
    """A calibration directory holding the intrinsics only, and a recording's videos."""
    root = tmp_path / "cam_params"
    for camera_id in CAMERA_IDS:
        files.save_intrinsics(K, np.zeros((1, 5)), 0.2, camera_id, str(root))
    videos = tmp_path / "walk"
    videos.mkdir()
    for camera_id in CAMERA_IDS:
        (videos / f"camera_{camera_id}.mp4").touch()
    return str(root), str(videos)


def saved_walk(rig):
    """Where the tests have the script save the landmarks it reads."""
    return os.path.join(os.path.dirname(rig[1]), "walk.npz")


def run_on(rig, poses3d, cameras=CAMERA_IDS):
    root, videos = rig
    module = load_script()
    module.landmarks = lambda *_: poses3d
    run_main(module, "--videos", videos, "--cam-params", root, "--save-landmarks",
             saved_walk(rig), "--cameras", *[str(c) for c in cameras])


def assert_placed(root):
    """The cameras and the floor of test_human's rig, as the walk gives them exactly."""
    rotations, translations = cam_utils.load_camera_parameters(root, CAMERA_IDS)[3:]
    rotation_errors, translation_errors = errors(
        [(R, np.ravel(T)) for R, T in zip(rotations, translations)])
    # As test_human's exact observations: degrees, then metres.
    assert rotation_errors.max() < 1e-4 and translation_errors.max() < 1e-5
    # The floor under camera 0, z up: camera 0 is 1.4 m above it.
    _, position = cam_utils.load_world_transformation(root, ref_camera=0, required=True)
    assert position == pytest.approx([0.0, 0.0, 1.4], abs=1e-6)


def test_a_walk_places_the_cameras_and_the_floor(rig):
    run_on(rig, walk_in_cameras(circuit()))
    assert_placed(rig[0])


def test_the_landmarks_read_are_saved_to_solve_again_without_the_gpu(rig, tmp_path):
    walk = walk_in_cameras(circuit())
    run_on(rig, walk)
    poses3d, stamps = load_walk(saved_walk(rig))
    assert np.array_equal(poses3d, walk) and np.isnan(stamps).all()   # a file has no clock

    again = tmp_path / "again"
    for camera_id in CAMERA_IDS:
        files.save_intrinsics(K, np.zeros((1, 5)), 0.2, camera_id, str(again))
    module = load_script()
    module.landmarks = None   # never called
    run_main(module, "--from-landmarks", saved_walk(rig), "--cam-params", str(again),
             "--cameras", *[str(c) for c in CAMERA_IDS])
    assert_placed(str(again))


@pytest.mark.parametrize("replay", [False, True], ids=["devices", "replay"])
def test_without_videos_the_walk_is_captured_live_then_solved(rig, replay):
    root, videos = rig
    captured = {}

    def capture_live(cameras, cam_params, intrinsics, replay_dir, path):
        captured.update(cameras=cameras, replay=replay_dir, intrinsics=intrinsics)
        walk = walk_in_cameras(circuit())
        save_walk(path, walk, np.full(walk.shape[:2], 1.8e9))

    module = load_script()
    module.capture_live = capture_live
    run_main(module, "--cam-params", root, "--save-landmarks", saved_walk(rig),
             *(["--replay", videos] if replay else []),
             "--cameras", *[str(c) for c in CAMERA_IDS])

    assert captured["cameras"] == CAMERA_IDS
    assert captured["replay"] == (Path(videos) if replay else None)
    assert np.allclose(captured["intrinsics"][1], K)
    assert_placed(root)


def test_a_person_who_stays_in_place_is_refused_and_nothing_written(rig):
    root, _ = rig
    standing = walk_in_cameras(np.zeros((240, 2)))
    with pytest.raises(SystemExit, match="cannot calibrate on this walk"):
        run_on(rig, standing)
    assert not os.path.exists(os.path.join(root, "extrinsics"))


def test_one_camera_is_refused(rig):
    with pytest.raises(SystemExit, match="at least two cameras"):
        run_on(rig, walk_in_cameras(circuit())[:, :1], cameras=[0])


def test_a_missing_video_is_refused_by_name(rig):
    root, videos = rig
    os.remove(os.path.join(videos, "camera_4.mp4"))
    with pytest.raises(SystemExit, match="camera_4.mp4"):
        run_on(rig, walk_in_cameras(circuit()))
    assert not os.path.exists(os.path.join(root, "extrinsics"))


def test_a_missing_replay_is_refused_by_name_before_any_camera_opens(rig):
    root, videos = rig
    os.remove(os.path.join(videos, "camera_6.mp4"))
    module = load_script()
    module.capture_live = None   # never called
    with pytest.raises(SystemExit, match="camera_6.mp4"):
        run_main(module, "--cam-params", root, "--replay", videos,
                 "--cameras", *[str(c) for c in CAMERA_IDS])


def test_a_dataset_calibration_is_refused_before_the_walk_and_kept(rig):
    # Its world poses were fitted against motion capture: placing the cameras
    # would remove or shadow them, and evaluations would run in the walk's frame.
    root, videos = rig
    fitted = os.path.join(root, "extrinsics", "cam_to_world", "camera_2", "calib_1", "soder.txt")
    os.makedirs(os.path.dirname(fitted))
    with open(fitted, "w") as handle:
        handle.write("R = [1 0 0; 0 1 0; 0 0 1]\nd = [0 0 1]\n")
    module = load_script()
    module.landmarks = None   # never called
    with pytest.raises(SystemExit, match=r"(?s)did not write.*camera_2.*cp -r"):
        run_main(module, "--videos", videos, "--cam-params", root, "--save-landmarks",
                 saved_walk(rig), "--cameras", *[str(c) for c in CAMERA_IDS])
    assert os.path.isfile(fitted)
    assert not os.path.exists(os.path.join(root, "extrinsics", "cam_to_cam"))
