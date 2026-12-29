"""Finding a folder's recordings: a dataset's, or a live session's."""
import pytest

from rtcosmik.camera.cam_utils import recorded_videos


def test_a_datasets_videos_and_a_live_sessions_are_both_found(tmp_path):
    (tmp_path / "camera_0.mp4").touch()
    (tmp_path / "camera_2.mkv").touch()
    assert recorded_videos(tmp_path, [2, 0]) == [str(tmp_path / "camera_2.mkv"),
                                                 str(tmp_path / "camera_0.mp4")]


def test_every_missing_recording_is_listed(tmp_path):
    (tmp_path / "camera_0.mkv").touch()
    with pytest.raises(FileNotFoundError, match=r"camera_2\.mp4 \(or \.mkv\), camera_4\.mp4"):
        recorded_videos(tmp_path, [0, 2, 4])


def test_what_a_camera_recorded_once_plugged_back_is_said_not_to_be_read(tmp_path, caplog):
    for name in ("camera_0.mkv", "camera_4.mkv", "camera_4.2.mkv", "camera_4.2_times.txt"):
        (tmp_path / name).touch()
    assert recorded_videos(tmp_path, [0, 4]) == [str(tmp_path / f"camera_{c}.mkv") for c in (0, 4)]
    assert len(caplog.records) == 1
    assert "camera 4 was unplugged" in caplog.text and "(camera_4.2.mkv)" in caplog.text
