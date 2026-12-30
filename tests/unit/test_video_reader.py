"""Reading a trial's videos: from a terminal, and on a busy computer."""
import os
import pty
import shutil
import subprocess
import termios
import time

import pytest

from rtcosmik.utils import VideoReader
from rtcosmik.utils.VideoReader import OfflineVideoSource

W, H = 64, 48


@pytest.fixture
def video(tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg")
    path = tmp_path / "camera.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-nostdin", "-f", "lavfi",
                    "-i", f"testsrc=size={W}x{H}:rate=30", "-t", "3",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def test_reading_videos_leaves_the_terminal_in_line_mode(video):
    """The decoders do not take the terminal they would inherit: out of line
    mode, Enter arrives as \\r and the viewer's "press Enter to close it" at the
    end of an offline run never returns."""
    master, terminal = pty.openpty()
    stdin = os.dup(0)
    try:
        os.dup2(terminal, 0)
        with OfflineVideoSource([video, video], (W, H)) as source:
            assert source.read() is not None
            local_modes = termios.tcgetattr(terminal)[3]
    finally:
        os.dup2(stdin, 0)
        for fd in (stdin, terminal, master):
            os.close(fd)
    assert local_modes & termios.ICANON, "the terminal was taken out of line mode"
    assert local_modes & termios.ECHO, "the terminal stopped echoing"


@pytest.fixture
def slow_ffmpeg(tmp_path, monkeypatch):
    """``slow_ffmpeg(seconds)``: ffmpeg answers only after that, as on a busy computer."""
    def slow(seconds):
        folder = tmp_path / "bin"
        folder.mkdir()
        (folder / "ffmpeg").write_text(f'#!/bin/sh\n[ {seconds} -lt 10 ] || exec sleep {seconds}\n'
                                       f'sleep {seconds}\nexec {shutil.which("ffmpeg")} "$@"\n')
        (folder / "ffmpeg").chmod(0o755)
        monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    return slow


def test_a_video_slow_to_come_is_waited_for(video, slow_ffmpeg):
    # After 2 s without an image, the video was taken for ended: the run wrote part of
    # the trial, or nothing, and ended as if all was well.
    slow_ffmpeg(3)
    with OfflineVideoSource([video, video], (W, H)) as source:
        frames = 0
        while source.read() is not None:
            frames += 1
    assert frames == 90


def test_a_run_slow_to_take_the_images_reads_them_all(video):
    with OfflineVideoSource([video, video], (W, H)) as source:
        frames = 0
        while source.read() is not None:
            frames += 1
            if frames == 87:                 # the end arrives while the images still wait
                time.sleep(1.5)
    assert frames == 90


def test_a_video_that_never_comes_stops_the_run(video, slow_ffmpeg, monkeypatch):
    monkeypatch.setattr(VideoReader, "WAIT_S", 1.0)
    slow_ffmpeg(20)
    with OfflineVideoSource([video, video], (W, H)) as source:
        with pytest.raises(RuntimeError, match=r"no image of .*camera\.mp4 in 1 s"):
            source.read()
