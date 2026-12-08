"""A replayed recording is paced like a camera, including after a pause.

During calibration the replay cameras stop reading their source (they hold
their first image). ffmpeg's ``-re`` paced against its own start time, so once
reading resumed it caught up with the wall clock and delivered the rest of the
recording in a burst (ticket 05: 668-741 fps after a 6 s hold). A camera never
delivers faster than its rate; the replay now resumes where it stopped, at the
recording's rate. These tests hold the source to that.
"""
import subprocess
import time

import pytest

from rtcosmik.camera.sources import FFmpegSource, ffmpeg_available

pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason="needs ffmpeg")

FPS = 40
W, H = 320, 240


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """A 3 s, 40 fps synthetic recording (120 frames)."""
    path = tmp_path_factory.mktemp("replay") / "clip.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", f"testsrc=size={W}x{H}:rate={FPS}",
                    "-t", "3", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
                   check=True)
    return path


def _read(source, n):
    """Seconds taken to read ``n`` frames."""
    t0 = time.perf_counter()
    for _ in range(n):
        ok, _ = source.read()
        assert ok
    return time.perf_counter() - t0


def test_replay_is_paced_at_the_recording_rate(clip):
    with FFmpegSource(clip, width=W, height=H, realtime=True) as source:
        source.read()                      # the first frame comes at once
        assert 0.4 <= _read(source, 20) <= 0.7   # nominal 0.5 s


def test_a_pause_is_not_followed_by_a_burst(clip):
    with FFmpegSource(clip, width=W, height=H, realtime=True) as source:
        _read(source, 5)
        time.sleep(1.5)                    # the calibration hold: nobody reads
        assert _read(source, 40) >= 0.8    # nominal 1 s, not a catch-up burst


def test_without_realtime_frames_come_as_fast_as_they_decode(clip):
    with FFmpegSource(clip, width=W, height=H, realtime=False) as source:
        source.read()
        assert _read(source, 20) < 0.3


def test_a_replay_whose_frame_rate_cannot_be_read_is_refused(tmp_path):
    bogus = tmp_path / "not_a_video.mp4"
    bogus.write_text("not a video")
    with pytest.raises(RuntimeError, match="frame rate"):
        FFmpegSource(bogus, width=W, height=H, realtime=True).open()
