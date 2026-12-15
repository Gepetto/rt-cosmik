"""Reading a trial's videos, from a terminal."""
import os
import pty
import shutil
import subprocess
import termios

import pytest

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
