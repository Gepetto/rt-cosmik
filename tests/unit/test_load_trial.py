"""load_trial: one offline trial, its videos in the order of its calibration.

Calibration.load moves the first camera with a world pose to the front, so the
cameras can run in another order than --cameras gave; each video must still
go with its own camera.
"""
import argparse

import numpy as np
import pytest

from rtcosmik.calibration import files
from rtcosmik.utils.dataset import add_trial_arguments, load_subject, load_trial

K = np.array([[900.0, 0.0, 640.0], [0.0, 910.0, 360.0], [0.0, 0.0, 1.0]])
D = np.zeros((1, 5))
R_02 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
T_02 = np.array([[0.5], [0.0], [0.1]])


def _trial(tmp_path, world_pose_of):
    """A calibration of cameras 0 and 2, the world pose on one of them, and their videos."""
    cam_params = tmp_path / "cam_params"
    for camera in (0, 2):
        files.save_intrinsics(K, D, 0.2, camera, str(cam_params))
    files.save_stereo_pose(K, D, K, D, R_02, T_02, 0.6, 0, 2, str(cam_params))
    files.save_world_pose(np.eye(3), [0.0, 0.0, 1.0], world_pose_of, str(cam_params))
    videos = tmp_path / "videos"
    videos.mkdir()
    for camera in (0, 2):
        (videos / f"camera_{camera}.mp4").write_bytes(b"")
    return cam_params, videos


def _args(*argv):
    parser = argparse.ArgumentParser()
    add_trial_arguments(parser)
    return parser.parse_args(list(argv))


def test_each_video_goes_with_its_camera_when_the_reference_moves_first(tmp_path):
    cam_params, videos = _trial(tmp_path, world_pose_of=2)

    trial = load_trial(_args("--cam-params", str(cam_params), "--trial-dir", str(videos),
                             "--cameras", "0", "2", "--out", str(tmp_path / "out")))

    assert trial.calibration.cameras == (2, 0)
    assert trial.videos == [videos / "camera_2.mp4", videos / "camera_0.mp4"]
    assert trial.out_dir == tmp_path / "out" and trial.subject is None


def test_explicit_videos_follow_their_cameras_too(tmp_path):
    cam_params, videos = _trial(tmp_path, world_pose_of=2)
    first, second = tmp_path / "a.mp4", tmp_path / "b.mp4"   # for cameras 0 and 2

    trial = load_trial(_args("--cam-params", str(cam_params), "--videos", str(first), str(second),
                             "--cameras", "0", "2", "--out", str(tmp_path / "out")))

    assert trial.videos == [second, first]


def test_the_order_is_kept_when_the_first_camera_is_the_reference(tmp_path):
    cam_params, videos = _trial(tmp_path, world_pose_of=0)

    trial = load_trial(_args("--cam-params", str(cam_params), "--trial-dir", str(videos),
                             "--cameras", "0", "2", "--out", str(tmp_path / "out")))

    assert trial.calibration.cameras == (0, 2)
    assert trial.videos == [videos / "camera_0.mp4", videos / "camera_2.mp4"]


def test_videos_and_cameras_must_match_in_number(tmp_path):
    cam_params, _ = _trial(tmp_path, world_pose_of=0)

    with pytest.raises(ValueError, match="1 videos but 2 cameras"):
        load_trial(_args("--cam-params", str(cam_params), "--videos", str(tmp_path / "a.mp4"),
                         "--cameras", "0", "2", "--out", str(tmp_path / "out")))


def _person(tmp_path, text):
    path = tmp_path / "person.yaml"
    path.write_text(text)
    return path


def test_a_person_file_gives_the_height_the_weight_and_the_sex(tmp_path):
    path = _person(tmp_path, "id: 7\nheight: 1.77\nweight: 62\ngender: female\n")

    assert load_subject(path) == (1.77, 62, "f")


@pytest.mark.parametrize("text, said", [
    ("height: 180\nweight: 70\ngender: m\n", "height must be a height in metres.*got 180"),
    ("height: 1.80\nweight: -70\ngender: m\n", "weight must be a positive number of kilograms.*got -70"),
    ("height: 1.80 m\nweight: 70\ngender: m\n", "height must be .*got '1.80 m'"),
    ("weight: 70\ngender: m\n", "height must be .*got None"),
])
def test_a_person_file_no_run_can_use_is_refused_by_name(tmp_path, text, said):
    with pytest.raises(ValueError, match=f"person.yaml: {said}"):
        load_subject(_person(tmp_path, text))
