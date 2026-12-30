"""A live session's recordings, which do not start together, are read back in step."""
import shutil
import subprocess

import numpy as np
import pytest

from rtcosmik.camera.recordings import paired_images, times_path
from rtcosmik.camera.sources import FFmpegSource
from rtcosmik.utils.VideoReader import OfflineVideoSource

W, H = 64, 48
START = 1_765_800_000.0


def write_times(path, times):
    with open(times_path(path), "w") as handle:
        handle.write("# timecode format v2\n" + "".join(f"{round(t * 1e3)}\n" for t in times))


def recording(path, times):
    """A video whose image taken at ``t`` is as bright as 4 x the images since
    START (40 a second), with its capture times."""
    grey = np.array([round((t - START) * 40) * 4 for t in times], np.uint8)
    frames = np.repeat(grey, W * H * 3).tobytes()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{W}x{H}", "-r", "40", "-i", "-", "-c:v", "ffv1", "-y", str(path)],
                   input=frames, stdin=None, check=True)
    write_times(path, times)
    return str(path)


def moments(frames):
    """The moment each image shows, in images since START."""
    return [round(frame.mean() / 4) for frame in frames]


@pytest.fixture
def session(tmp_path):
    """Camera 2 started 7 images after camera 0, and missed one (the 20th)."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg")
    first = START + np.arange(40) / 40
    second = START + np.delete(np.arange(7, 40), 13) / 40 + 0.004      # 4 ms later, as two cameras are
    return [recording(tmp_path / "camera_0.mkv", first), recording(tmp_path / "camera_2.mkv", second)]


def test_images_are_paired_by_their_capture_times(session):
    pairs = paired_images(session)
    assert [len(images) for images in pairs] == [33, 33]        # what both cameras saw
    assert pairs[0][0] == 7 and pairs[1][0] == 0
    # The missed image: its neighbour stands in for it, and the rest stays in step.
    assert list(pairs[1][12:15]) in ([12, 12, 13], [12, 13, 13])
    assert (pairs[0][-1], pairs[1][-1]) == (39, 31)


def test_without_capture_times_images_are_paired_by_position(tmp_path, caplog):
    paths = [str(tmp_path / "camera_0.mkv"), str(tmp_path / "camera_2.mkv")]
    assert paired_images(paths) is None and not caplog.records       # a dataset's videos
    write_times(paths[0], [START])
    assert paired_images(paths) is None
    assert "camera_2" in caplog.text            # one camera's are missing: said


def test_recordings_of_two_sessions_are_refused(tmp_path):
    paths = [str(tmp_path / "camera_0.mkv"), str(tmp_path / "camera_2.mkv")]
    write_times(paths[0], [START, START + 1])
    write_times(paths[1], [START + 60, START + 61])
    with pytest.raises(ValueError, match="no moment in common"):
        paired_images(paths)


def test_an_offline_run_reads_them_in_step(session):
    seen = []
    with OfflineVideoSource(session, (W, H)) as source:
        while (frames := source.read()) is not None:
            seen.append(moments(frames))
    assert len(seen) == 33 and seen[0] == [7, 7] and seen[-1] == [39, 39]
    assert all(abs(a - b) <= 1 for a, b in seen)
    assert sum(a != b for a, b in seen) == 1            # only the image camera 2 missed


def test_a_replay_delivers_the_images_asked_for(session):
    with FFmpegSource(session[1], width=W, height=H, images=[0, 1, 1, 3]) as source:
        shown = []
        while source.grab(timeout=5.0):
            shown.append(source.retrieve()[1])
        assert source.ended
    assert moments(shown) == [7, 8, 8, 10]


@pytest.fixture
def gaps(tmp_path):
    """A video as a camera records it, a gap where it missed an image, and the
    images it has."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg")
    kept = [n for n in range(40) if n not in (5, 12, 20, 21, 30)]
    whole = recording(tmp_path / "whole.mkv", START + np.arange(40) / 40)
    path = str(tmp_path / "camera_4.mkv")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-nostdin", "-i", whole,
                    "-vf", "select='" + "+".join(f"eq(n,{n})" for n in kept) + "'",
                    "-vsync", "passthrough", "-c:v", "ffv1", "-y", path], check=True)
    return path, kept


# At a constant rate, ffmpeg fills a gap with a copy: counted as an image, it put
# the camera behind the others, a little more at each gap.

def test_a_replay_counts_only_the_images_recorded(gaps):
    path, kept = gaps
    with FFmpegSource(path, width=W, height=H, images=list(range(len(kept)))) as source:
        shown = []
        while source.grab(timeout=5.0):
            shown.append(source.retrieve()[1])
    assert moments(shown) == kept


def test_an_offline_run_counts_only_the_images_recorded(gaps):
    path, kept = gaps
    write_times(path, [START + n / 40 for n in kept])
    seen = []
    with OfflineVideoSource([path], (W, H)) as source:
        while (frames := source.read()) is not None:
            seen += moments(frames)
    assert seen == kept


def test_a_device_is_recorded_with_its_capture_times():
    command = FFmpegSource("/dev/video9", record_path="out/camera_0.2.mkv").command()
    video, times = command.index("out/camera_0.2.mkv"), command.index("out/camera_0.2_times.txt")
    assert command[times - 1] == "-y" and "mkvtimestamp_v2" in command[video:times]
    assert command[command.index("-ts") + 1] == "abs" and "-copyts" in command[:command.index("-i")]
    # The video itself starts at 0, as players expect.
    assert "setts=ts=PTS-STARTPTS" in command[:video]


def test_recording_a_replay_again_keeps_its_capture_times(session, tmp_path):
    copy = tmp_path / "again" / "camera_0.mkv"
    with FFmpegSource(session[0], width=W, height=H, record_path=str(copy)) as source:
        assert source.grab(timeout=5.0)
        with open(times_path(copy)) as kept, open(times_path(session[0])) as original:
            assert kept.read() == original.read()


def test_an_earlier_recordings_capture_times_are_not_left_beside_a_new_one(session, tmp_path):
    copy = tmp_path / "again" / "camera_0.mkv"
    copy.parent.mkdir()
    write_times(copy, [START])                      # an earlier session's
    (tmp_path / "camera_0_times.txt").unlink()      # the replayed video has none
    with FFmpegSource(session[0], width=W, height=H, record_path=str(copy)) as source:
        assert source.grab(timeout=5.0)
    assert paired_images([copy, copy]) is None
