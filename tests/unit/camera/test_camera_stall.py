"""Camera processes on replayed clips: one camera that stops does not stop the others.

Every camera waits on a shared barrier at each frame. A frozen source used to
hold them all there for as long as it stayed frozen; it now holds them for
``NO_FRAME_TIMEOUT`` at most, then the others go on. A freeze is a
``SIGSTOP`` of the camera's ffmpeg, the end of a source a short clip.

These start real processes and take about 10 s.
"""
import os
import signal
import subprocess
import threading
import time

import pytest

from rtcosmik.camera.camera import NO_FRAME_TIMEOUT, Camera
from rtcosmik.camera.sources import ffmpeg_available
from rtcosmik.utils.mp_utils import create_camera_shared_ressources, run_session

pytestmark = pytest.mark.skipif(not ffmpeg_available(), reason="needs ffmpeg")

FPS = 40
W, H = 1280, 720           # full-size frames take many pipe reads each


def _clip(directory, seconds):
    path = directory / f"clip_{seconds}s.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", f"testsrc=size={W}x{H}:rate={FPS}",
                    "-t", str(seconds), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
                   check=True)
    return path


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    directory = tmp_path_factory.mktemp("stall")
    return {seconds: _clip(directory, seconds) for seconds in (1, 2, 20)}


class Rig:
    """Two camera processes replaying ``sources`` at their recorded rate."""

    def __init__(self, sources):
        shared = create_camera_shared_ressources(len(sources), (H, W, 3))
        buffers, stamps, locks, self.counters, barrier, self.stop = shared
        self.cameras = [Camera(i, buffers[i], stamps[i], locks[i], self.counters[i],
                               barrier, self.stop, (H, W, 3), FPS, source=str(source),
                               realtime=True)
                        for i, source in enumerate(sources)]
        for camera in self.cameras:
            camera.start()
        self._stopped = []

    def counts(self):
        return [counter.value for counter in self.counters]

    def wait_for_frames(self, timeout=10.0):
        t0 = time.time()
        while min(self.counts()) < 5:
            assert time.time() - t0 < timeout, "the cameras never started"
            time.sleep(0.05)

    def ffmpeg(self, index):
        pid = self.cameras[index].pid
        with open(f"/proc/{pid}/task/{pid}/children") as children:
            return int(children.read().split()[0])

    def freeze(self, index):
        pid = self.ffmpeg(index)
        os.kill(pid, signal.SIGSTOP)
        self._stopped.append(pid)

    def thaw(self):
        for pid in self._stopped:
            os.kill(pid, signal.SIGCONT)
        self._stopped = []

    def close(self):
        self.thaw()
        self.stop.set()
        for camera in self.cameras:
            camera.join(5)
            if camera.is_alive():
                camera.kill()


@pytest.fixture
def rig():
    rigs = []
    yield lambda sources: rigs.append(Rig(sources)) or rigs[-1]
    for each in rigs:
        each.close()


def _moved(rig, seconds):
    before = rig.counts()
    time.sleep(seconds)
    return [after - start for start, after in zip(before, rig.counts())]


def test_a_camera_whose_recording_ends_does_not_stop_the_other(rig, clips):
    cameras = rig([clips[20], clips[1]])
    cameras.wait_for_frames()
    time.sleep(1.5)                            # the 1 s clip has ended

    moved = _moved(cameras, 1.0)

    assert moved[0] >= FPS // 2 and moved[1] == 0


def test_a_replay_stops_once_every_recording_has_ended(clips):
    # A recording does not come back as a camera does: once all have ended,
    # the session has nothing left to wait for.
    shared = create_camera_shared_ressources(2, (H, W, 3))
    buffers, stamps, locks, counters, barrier, stop = shared
    cameras = [Camera(i, buffers[i], stamps[i], locks[i], counters[i], barrier, stop,
                      (H, W, 3), FPS, source=str(source), realtime=True)
               for i, source in enumerate([clips[1], clips[2]])]
    watchdog = threading.Timer(20.0, stop.set)    # the session would never end
    watchdog.start()
    t0 = time.monotonic()
    try:
        status = run_session(cameras, stop, barrier)
    finally:
        watchdog.cancel()

    assert time.monotonic() - t0 < 15, "the session went on after every recording had ended"
    assert status == 0
    assert counters[1].value >= 1.5 * FPS, "it stopped with the first recording"


def test_a_frozen_camera_holds_the_others_only_until_the_timeout(rig, clips):
    cameras = rig([clips[20], clips[20]])
    cameras.wait_for_frames()

    cameras.freeze(1)
    time.sleep(NO_FRAME_TIMEOUT + 0.5)
    moved = _moved(cameras, 1.0)
    assert moved[0] >= FPS // 2 and moved[1] == 0

    # Thawed, it publishes again at once, at the others' rate.
    cameras.thaw()
    time.sleep(0.2)
    moved = _moved(cameras, 1.0)
    assert moved[0] >= FPS // 2 and moved[1] >= moved[0] - 2


# A device keeps capturing while nobody reads it, and hands the queued frames
# over at once when reading resumes. Frames 1-10 at 40 fps, a 1 s pause, frames
# 11-50 at once (the queue), then 51-150 at 40 fps; each frame is filled with
# its number. The other camera sends frames at 40 fps throughout: at the
# barrier, it is what would keep the queue from ever draining.
SMALL = (4, 8, 3)
BACKLOG_WRITER = """
import sys, time
out, frame = sys.stdout.buffer, lambda n: bytes([n]) * (4 * 8 * 3)
def paced(numbers):
    for n in numbers:
        out.write(frame(n)); out.flush(); time.sleep(0.025)
paced(range(1, 11))
time.sleep(1.0)
out.write(b"".join(frame(n) for n in range(11, 51))); out.flush()
paced(range(51, 151))
"""
STEADY_WRITER = """
import sys, time
for _ in range(400):
    sys.stdout.buffer.write(bytes([200]) * (4 * 8 * 3)); sys.stdout.buffer.flush()
    time.sleep(0.025)
"""
# Frames on the 40 fps clock, each filled with its tick (time * 40) modulo 256,
# so that how old a published frame is can be read off it. START_DELAY is how
# long the device takes to send its first frame.
CLOCK_WRITER = """
import sys, time
time.sleep(START_DELAY)
while True:
    now = time.time()
    sys.stdout.buffer.write(bytes([int(now * 40) % 256]) * (4 * 8 * 3))
    sys.stdout.buffer.flush()
    time.sleep(0.025 - now % 0.025)
"""


class Devices:
    """Camera processes on fake live devices: ``writers`` stand in for their
    ffmpeg, picked by the device's name."""

    def __init__(self, monkeypatch, writers, calibrated_event=None):
        import sys
        from rtcosmik.camera.sources import FFmpegSource
        monkeypatch.setattr(FFmpegSource, "command", lambda self: [
            sys.executable, "-c", writers[self.source]])
        shared = create_camera_shared_ressources(len(writers), SMALL)
        self.buffers, _, self.locks, self.counters, barrier, self.stop = shared
        self.cameras = [Camera(i, self.buffers[i], shared[1][i], self.locks[i],
                               self.counters[i], barrier, self.stop, SMALL, FPS,
                               source=name, calibrated_event=calibrated_event)
                        for i, name in enumerate(writers)]
        for camera in self.cameras:
            camera.start()                     # forked: the patched command goes with them

    def published(self, index):
        """(frame counter, first byte) of what camera ``index`` published last."""
        with self.locks[index]:
            return self.counters[index].value, int(self.buffers[index][0])

    def age(self, index):
        """How many 40 fps ticks ago camera ``index``'s last frame was captured."""
        return (int(time.time() * 40) - self.published(index)[1]) % 256

    def close(self):
        self.stop.set()
        for camera in self.cameras:
            camera.join(5)
            if camera.is_alive():
                camera.kill()


@pytest.fixture
def devices(monkeypatch):
    opened = []
    yield lambda *args, **kwargs: opened.append(Devices(monkeypatch, *args, **kwargs)) or opened[-1]
    for each in opened:
        each.close()


def test_a_camera_back_from_offline_skips_the_frames_queued_meanwhile(devices):
    cameras = devices({"/dev/rtcosmik-steady": STEADY_WRITER,
                       "/dev/rtcosmik-backlog": BACKLOG_WRITER})
    published, last, t0 = [], 0, time.time()
    while time.time() - t0 < 8 and (not published or published[-1] < 150):
        counter, number = cameras.published(1)
        if counter != last:
            last = counter
            published.append(number)
        time.sleep(0.002)

    after_pause = [n for n in published if n > 10]
    assert after_pause and after_pause[0] > 50, after_pause[:5]


def _ages(cameras, samples=20):
    """The worst age of each camera's published frame, over half a second."""
    ages = [[] for _ in cameras.cameras]
    for _ in range(samples):
        for i in range(len(cameras.cameras)):
            ages[i].append(cameras.age(i))
        time.sleep(0.5 / samples)
    return [max(each) for each in ages]


def test_cameras_that_start_apart_publish_frames_captured_together(devices):
    # Camera 0's device sends its first frame 0.3 s after camera 1's.
    cameras = devices({"/dev/rtcosmik-late": CLOCK_WRITER.replace("START_DELAY", "0.3"),
                       "/dev/rtcosmik-early": CLOCK_WRITER.replace("START_DELAY", "0")})
    time.sleep(1.5)

    assert max(_ages(cameras)) <= 3


def test_after_the_calibration_hold_cameras_publish_their_newest_frames(devices):
    import multiprocessing as mp
    calibrated = mp.Event()
    cameras = devices({"/dev/rtcosmik-0": CLOCK_WRITER.replace("START_DELAY", "0"),
                       "/dev/rtcosmik-1": CLOCK_WRITER.replace("START_DELAY", "0")},
                      calibrated_event=calibrated)
    time.sleep(1.5)                            # calibrating: the first frame is held
    calibrated.set()
    time.sleep(0.5)

    assert max(_ages(cameras)) <= 3
