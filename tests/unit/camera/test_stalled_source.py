"""A source that stops sending frames: ``grab`` gives up after its timeout.

ffmpeg is replaced by a small writer that sends frames when the test lets it,
so a stall, a frame cut in the middle and the end of the stream all happen on
cue (ticket 24).
"""
import sys
import time

import numpy as np
import pytest

from rtcosmik.camera.sources import FFmpegSource, ffmpeg_available

pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason="needs ffmpeg")

W, H = 8, 4
FRAME = W * H * 3

# Frames A and B at once; half of C once "go1" exists; the rest of C and D
# once "go2" exists; then the stream ends. Each frame is filled with its number.
WRITER = f"""
import os, sys, time
out, frame = sys.stdout.buffer, lambda n: bytes([n]) * {FRAME}
def wait(name):
    while not os.path.exists(os.path.join(sys.argv[1], name)):
        time.sleep(0.01)
out.write(frame(1) + frame(2)); out.flush()
wait("go1"); out.write(frame(3)[:{FRAME // 2}]); out.flush()
wait("go2"); out.write(frame(3)[{FRAME // 2}:] + frame(4)); out.flush()
"""


@pytest.fixture
def source(tmp_path, monkeypatch):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"")
    monkeypatch.setattr(FFmpegSource, "command",
                        lambda self: [sys.executable, "-c", WRITER, str(tmp_path)])
    with FFmpegSource(clip, width=W, height=H) as source:
        yield source


def _frame(source):
    ok, frame = source.retrieve()
    assert ok
    return np.unique(frame).tolist()


def _timed_grab(source, timeout):
    t0 = time.perf_counter()
    ok = source.grab(timeout=timeout)
    return ok, time.perf_counter() - t0


def test_a_stalled_source_gives_up_after_the_timeout_then_resumes(source, tmp_path):
    assert source.grab(timeout=0.2) and _frame(source) == [1]
    assert source.grab(timeout=0.2) and _frame(source) == [2]

    ok, waited = _timed_grab(source, 0.2)
    assert not ok and not source.ended and not source.ready()
    assert 0.15 <= waited < 1.0

    # Half a frame came in: still no frame, and the half is kept.
    (tmp_path / "go1").touch()
    time.sleep(0.2)
    assert source.ready()
    assert not source.grab(timeout=0.2) and not source.ended

    (tmp_path / "go2").touch()
    assert source.grab(timeout=1.0) and _frame(source) == [3]
    assert source.grab(timeout=1.0) and _frame(source) == [4]


def test_the_end_of_the_stream_is_told_apart_from_a_stall(source, tmp_path):
    (tmp_path / "go1").touch()
    (tmp_path / "go2").touch()
    for number in (1, 2, 3, 4):
        assert source.grab(timeout=1.0) and _frame(source) == [number]

    # Once the writer has exited, the end can be read at once too.
    t0 = time.perf_counter()
    while not source.ready():
        assert time.perf_counter() - t0 < 2.0
        time.sleep(0.01)
    assert not source.grab(timeout=1.0)
    assert source.ended


def test_without_a_timeout_grab_waits_for_the_frame(source, tmp_path):
    source.grab(), source.retrieve()
    source.grab(), source.retrieve()
    (tmp_path / "go1").touch()
    (tmp_path / "go2").touch()
    assert source.grab() and _frame(source) == [3]
