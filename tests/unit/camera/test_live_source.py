"""A live camera hands over its newest frame, never one it queued meanwhile.

A device keeps capturing whether it is read or not, and queues what it
captured. Read one frame at a time, a reader that fell behind once would stay
behind for good. The device here is a small writer standing in for ffmpeg:
each frame is filled with its number, paced at 40 fps.
"""
import sys
import time

import pytest

from rtcosmik.camera.sources import FFmpegSource

W, H, FPS = 8, 4, 40
DEVICE = "/dev/rtcosmik-test-camera"      # a device path: read as a live camera

# Frames 1, 2, ... at 40 fps.
STEADY = """
import sys, time
for n in range(1, 256):
    sys.stdout.buffer.write(bytes([n]) * (8 * 4 * 3)); sys.stdout.buffer.flush()
    time.sleep(0.025)
"""
# Frames 1-10 at 40 fps, a 1 s pause, frames 11-50 at once (the queue), then
# 51-150 at 40 fps.
BACKLOG = """
import sys, time
out, frame = sys.stdout.buffer, lambda n: bytes([n]) * (8 * 4 * 3)
def paced(numbers):
    for n in numbers:
        out.write(frame(n)); out.flush(); time.sleep(0.025)
paced(range(1, 11))
time.sleep(1.0)
out.write(b"".join(frame(n) for n in range(11, 51))); out.flush()
paced(range(51, 151))
"""
# Five frames, then the stream ends.
FIVE = """
import sys
sys.stdout.buffer.write(bytes(8 * 4 * 3 * 5)); sys.stdout.buffer.flush()
"""
# ffmpeg failing at once, as on a device another program holds.
BUSY = """
import sys
sys.stderr.write("[video4linux2,v4l2 @ 0x5] Cannot open video device\\n"
                 "/dev/video0: Device or resource busy\\n")
sys.exit(1)
"""


@pytest.fixture
def camera(monkeypatch):
    def open_with(writer):
        monkeypatch.setattr(FFmpegSource, "command", lambda self: [sys.executable, "-c", writer])
        return FFmpegSource(DEVICE, width=W, height=H, fps=FPS).open()
    sources = []
    yield lambda writer: sources.append(open_with(writer)) or sources[-1]
    for source in sources:
        source.release()


def _number(source, timeout=1.0):
    """The number of the frame handed over next, or None."""
    if not source.grab(timeout=timeout):
        return None
    ok, frame = source.retrieve()
    return int(frame[0, 0, 0]) if ok else None


def test_a_camera_read_slower_than_it_captures_hands_over_its_newest_frame(camera):
    source = camera(STEADY)
    first = _number(source)
    time.sleep(0.3)                            # 12 frames captured meanwhile

    assert _number(source) >= first + 10


def test_frames_a_camera_queued_during_a_stall_are_not_handed_over(camera):
    source = camera(BACKLOG)
    numbers, t0 = [], time.time()
    while time.time() - t0 < 3 and (not numbers or numbers[-1] < 150):
        number = _number(source, timeout=0.5)
        if number is not None:
            numbers.append(number)

    after_pause = [n for n in numbers if n > 10]
    assert after_pause and after_pause[0] > 50, after_pause[:5]


def test_the_end_of_a_live_stream_is_told_apart_from_a_stall(camera):
    source = camera(FIVE)
    while _number(source, timeout=1.0) is not None:
        pass

    assert source.ended


def test_a_device_hands_each_captured_frame_over_once():
    # ffmpeg's raw output keeps a constant rate by default: after a gap in
    # capture it sends one frame dozens of times over (measured: about 50 copies
    # after a 2 s freeze), and they would be taken for new ones.
    device = FFmpegSource(DEVICE, width=W, height=H, fps=FPS).command()
    recording = FFmpegSource("recording.mp4", width=W, height=H).command()

    assert device[device.index("-vsync") + 1] == "passthrough"
    # So does a recording, whose images are asked for by their number.
    assert recording[recording.index("-vsync") + 1] == "passthrough"


def test_a_source_that_fails_says_why(camera):
    # ffmpeg's error output used to go to /dev/null: the log said a camera
    # ended, never why.
    source = camera(BUSY)

    assert not source.grab(timeout=2.0)
    assert source.ended
    assert source.error == "/dev/video0: Device or resource busy"
