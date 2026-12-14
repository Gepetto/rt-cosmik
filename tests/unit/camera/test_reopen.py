"""A camera unplugged during a session is reopened once it is plugged back in.

A camera is known by its USB port. Here the kernel's list of devices is a fake
sysfs tree, and each device's ffmpeg a writer that sends small frames: it
"unplugs" its camera by removing the camera's entry from the tree, then ends
the way ffmpeg does (or hangs). Each writer notes its start in a log, so
that what the camera opened, and when, can be checked.

These start real processes and take about 20 s.
"""
import logging
import os
import shutil
import signal
import sys
import time

import pytest

from rtcosmik.camera import camera as camera_module
from rtcosmik.camera import sources
from rtcosmik.camera.camera import Camera, NewestFrames
from rtcosmik.camera.sources import FFmpegSource
from rtcosmik.utils.mp_utils import create_camera_shared_ressources

SMALL = (4, 8, 3)
FPS = 40
A, A2, B = "/dev/rtcosmik-a", "/dev/rtcosmik-a2", "/dev/rtcosmik-b"
PORT_A, PORT_B = "1-7.1:1.0", "1-8.1:1.0"

# argv: log, sysfs, plan, source, record path. The plan says what each start
# does, in turn, the last step repeating: send frames ("steady"), send none
# ("silent"), or send 20 frames, unplug its camera, then end as ffmpeg does
# ("unplug") or go on running without a word ("hang").
WRITER = """
import os, shutil, sys, time
log, sysfs, plan, source, record = sys.argv[1:6]
plan = plan.split(",")
started = sum(1 for _ in open(log)) if os.path.exists(log) else 0
with open(log, "a") as f:
    f.write(f"{os.getpid()} {source} {record}\\n")
step = plan[min(started, len(plan) - 1)]
out = sys.stdout.buffer

def frames(count):
    for n in range(count):
        out.write(bytes([n % 256]) * (4 * 8 * 3)); out.flush(); time.sleep(0.025)

if step == "steady":
    frames(10 ** 6)
elif step == "silent":
    time.sleep(60)
else:
    frames(20)
    shutil.rmtree(os.path.join(sysfs, os.path.basename(source)), ignore_errors=True)
    if step == "unplug":
        # The last line ffmpeg wrote when a webcam was unplugged (measured).
        sys.stderr.write(f"{source}: Invalid argument\\n")
        sys.exit(1)
    time.sleep(60)
"""


def _gone(pid):
    try:
        with open(f"/proc/{pid}/stat") as stat:
            return stat.read().rsplit(")", 1)[1].split()[0] == "Z"
    except FileNotFoundError:
        return True


class Rig:
    """Two cameras on fake devices, the first one's plugged into PORT_A.

    Args:
        plans: ``{source: (log name, plan)}``; the sources of one camera share
            their log, so a plan's steps count every start of that camera.
        sources: the sources the cameras open first.
        record_paths: each camera's recording, or None.
        missing: nodes this system's /dev lacks.
    """

    def __init__(self, tmp_path, monkeypatch, plans, sources_=(A, B), record_paths=None,
                 missing=()):
        self.tmp = tmp_path
        self.sysfs = tmp_path / "sysfs"
        self.sysfs.mkdir()
        self.logs = sorted({str(tmp_path / log) for log, _ in plans.values()})
        monkeypatch.setattr(sources, "V4L2_SYSFS", str(self.sysfs))
        monkeypatch.setattr(camera_module, "REOPEN_INTERVAL", 0.2)
        monkeypatch.setattr(camera_module, "has_node", lambda path: path not in missing)
        sysfs = str(self.sysfs)

        def command(source):
            log, plan = plans[source.source]
            return [sys.executable, "-c", WRITER, str(tmp_path / log), sysfs, plan,
                    source.source, source.record_path or "-"]
        monkeypatch.setattr(FFmpegSource, "command", command)

        self.logger = logging.getLogger(f"test-reopen-{id(self)}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        self._handler = logging.FileHandler(tmp_path / "cameras.log")
        self.logger.addHandler(self._handler)

        for source, port in ((A, PORT_A), (B, PORT_B)):
            if source in sources_:
                self.plug(os.path.basename(source), port)
        record_paths = record_paths or [None] * len(sources_)
        shared = create_camera_shared_ressources(len(sources_), SMALL)
        buffers, stamps, locks, self.counters, barrier, self.stop = shared
        self.shared = (self.counters, buffers, locks, stamps)
        self.cameras = [Camera(i, buffers[i], stamps[i], locks[i], self.counters[i],
                               barrier, self.stop, SMALL, FPS, source=source,
                               record_path=record_paths[i], logger=self.logger)
                        for i, source in enumerate(sources_)]
        for camera in self.cameras:
            camera.start()                 # forked: the patches go with them

    def plug(self, name, port):
        """List node ``/dev/<name>`` as the capture node of the device on ``port``."""
        entry = self.sysfs / name
        entry.mkdir()
        (self.tmp / "usb" / port).mkdir(parents=True, exist_ok=True)
        os.symlink(self.tmp / "usb" / port, entry / "device")
        (entry / "index").write_text("0\n")
        (entry / "dev").write_text("81:0\n")

    def plugged(self, name):
        return (self.sysfs / name).exists()

    def counts(self):
        return [counter.value for counter in self.counters]

    def starts(self, log="a.log"):
        """(pid, source, record path) of each start of a camera's ffmpeg."""
        path = self.tmp / log
        if not path.exists():
            return []
        return [tuple(line.split()) for line in path.read_text().splitlines()]

    def log(self):
        self._handler.flush()
        return (self.tmp / "cameras.log").read_text()

    def wait_until(self, condition, timeout, what):
        deadline = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < deadline, f"not within {timeout} s: {what}"
            time.sleep(0.02)

    def away(self):
        """Wait until camera 0 was unplugged and stopped publishing; returns
        its frame count then."""
        self.wait_until(lambda: not self.plugged("rtcosmik-a"), 5, "camera 0 unplugged")
        time.sleep(0.8)
        return self.counts()[0]

    def close(self):
        self.stop.set()
        for camera in self.cameras:
            camera.join(5)
            if camera.is_alive():
                camera.kill()
        for log in self.logs:           # each ffmpeg runs in a session of its own
            for line in open(log).read().splitlines() if os.path.exists(log) else []:
                try:
                    os.kill(int(line.split()[0]), signal.SIGKILL)
                except ProcessLookupError:
                    pass
        self.logger.removeHandler(self._handler)
        self._handler.close()


@pytest.fixture
def rig(tmp_path, monkeypatch):
    rigs = []
    yield lambda *args, **kwargs: rigs.append(Rig(tmp_path, monkeypatch, *args,
                                                  **kwargs)) or rigs[-1]
    for each in rigs:
        each.close()


def _sources(starts):
    return [source for _, source, _ in starts]


def test_an_unplugged_camera_is_reopened_once_plugged_back_in(rig):
    cameras = rig({A: ("a.log", "unplug,steady"), B: ("b.log", "steady")})
    stopped = cameras.away()
    other = cameras.counts()[1]
    time.sleep(0.6)

    # Away: looked for, not opened; the other camera goes on.
    assert cameras.counts()[0] == stopped
    assert cameras.counts()[1] > other + 10
    assert len(cameras.starts()) == 1

    cameras.plug("rtcosmik-a", PORT_A)
    cameras.wait_until(lambda: cameras.counts()[0] > stopped + 10, 3, "camera 0 back")

    assert _sources(cameras.starts()) == [A, A]
    log = cameras.log()
    assert ("camera 0: /dev/rtcosmik-a ended (/dev/rtcosmik-a: Invalid argument); going on "
            "without it until it is back on its port") in log
    assert "camera 0: back as /dev/rtcosmik-a; reopening it" in log
    assert "camera 0 delivers again" in log


def test_a_frame_is_stamped_in_seconds_since_the_epoch(rig):
    # As NewestFrames reads it: not a local time, which repeats an hour each autumn.
    cameras = rig({B: ("b.log", "steady")}, sources_=(B,))
    cameras.wait_until(lambda: cameras.counts()[0] > 2, 5, "frames")
    stamped = NewestFrames(*cameras.shared, SMALL).read()[1]
    assert abs(stamped[0] - time.time()) < 2


def test_a_camera_back_under_another_number_is_opened_there(rig):
    cameras = rig({A: ("a.log", "unplug,steady"), A2: ("a.log", "unplug,steady"),
                   B: ("b.log", "steady")})
    stopped = cameras.away()

    cameras.plug("rtcosmik-a2", PORT_A)
    cameras.wait_until(lambda: cameras.counts()[0] > stopped + 10, 3, "camera 0 back")

    assert _sources(cameras.starts()) == [A, A2]


def test_another_device_on_the_old_number_is_not_opened(rig):
    cameras = rig({A: ("a.log", "unplug,steady"), B: ("b.log", "steady")})
    stopped = cameras.away()

    cameras.plug("rtcosmik-a", "3-1:1.0")      # another device, on another port
    time.sleep(1.0)

    assert cameras.counts()[0] == stopped
    assert len(cameras.starts()) == 1


def test_a_camera_back_on_a_node_missing_here_stays_offline_and_says_so(rig):
    cameras = rig({A: ("a.log", "unplug,steady"), A2: ("a.log", "unplug,steady"),
                   B: ("b.log", "steady")}, missing={A2})
    stopped = cameras.away()

    cameras.plug("rtcosmik-a2", PORT_A)
    time.sleep(1.0)

    assert cameras.counts()[0] == stopped
    assert len(cameras.starts()) == 1
    assert cameras.log().count(
        "camera 0 is back as /dev/rtcosmik-a2, which has no node in this system's /dev") == 1


def test_a_camera_whose_ffmpeg_hangs_when_unplugged_is_released_then_reopened(rig):
    cameras = rig({A: ("a.log", "hang,steady"), B: ("b.log", "steady")})
    stopped = cameras.away()
    hung = int(cameras.starts()[0][0])

    cameras.wait_until(lambda: _gone(hung), 3, "the hung ffmpeg released")
    cameras.plug("rtcosmik-a", PORT_A)
    cameras.wait_until(lambda: cameras.counts()[0] > stopped + 10, 3, "camera 0 back")

    assert ("camera 0: /dev/rtcosmik-a is no longer plugged in; going on without it "
            "until it is back on its port") in cameras.log()


def test_each_reopening_records_to_a_new_part(rig, tmp_path):
    recording = str(tmp_path / "out" / "camera_0.mkv")
    cameras = rig({A: ("a.log", "unplug,unplug,steady"), B: ("b.log", "steady")},
                  record_paths=[recording, None])
    for _ in range(2):
        stopped = cameras.away()
        cameras.plug("rtcosmik-a", PORT_A)
        cameras.wait_until(lambda: cameras.counts()[0] > stopped + 10, 3, "camera 0 back")

    assert [record for _, _, record in cameras.starts()] == [
        recording, str(tmp_path / "out" / "camera_0.2.mkv"),
        str(tmp_path / "out" / "camera_0.3.mkv")]


def test_a_reopened_camera_that_sends_nothing_is_tried_again(rig, monkeypatch, tmp_path):
    monkeypatch.setattr(camera_module, "FIRST_FRAME_TIMEOUT", 1.0)
    recording = str(tmp_path / "out" / "camera_0.mkv")
    cameras = rig({A: ("a.log", "unplug,silent,steady"), B: ("b.log", "steady")},
                  record_paths=[recording, None])
    stopped = cameras.away()

    cameras.plug("rtcosmik-a", PORT_A)
    cameras.wait_until(lambda: cameras.counts()[0] > stopped + 10, 4, "camera 0 back")

    # The attempt that sent nothing recorded nothing worth keeping: the next
    # one records over it.
    assert [record for _, _, record in cameras.starts()] == [
        recording, str(tmp_path / "out" / "camera_0.2.mkv"),
        str(tmp_path / "out" / "camera_0.2.mkv")]
    assert cameras.log().count(
        "camera 0: /dev/rtcosmik-a sent nothing in 1 s once reopened; trying again") == 1


@pytest.mark.parametrize("what", ["replay", "device the kernel does not list"])
def test_a_source_without_a_usb_port_is_not_reopened(rig, tmp_path, what):
    if what == "replay":
        source = str(tmp_path / "camera_0.mp4")
        open(source, "w").close()
    else:
        source = "/dev/rtcosmik-unlisted"
    cameras = rig({source: ("a.log", "unplug,steady"), B: ("b.log", "steady")},
                  sources_=(source, B))
    cameras.wait_until(lambda: len(cameras.starts()) == 1, 5, "camera 0 started")
    time.sleep(1.5)

    assert len(cameras.starts()) == 1
    assert "going on without it until" not in cameras.log()


def _tree(tmp_path, monkeypatch, nodes):
    """A sysfs tree of ``{name: (port, index, dev)}``."""
    sysfs = tmp_path / "sysfs"
    monkeypatch.setattr(sources, "V4L2_SYSFS", str(sysfs))
    for name, (port, index, dev) in nodes.items():
        (sysfs / name).mkdir(parents=True)
        (tmp_path / "usb" / port).mkdir(parents=True, exist_ok=True)
        os.symlink(tmp_path / "usb" / port, sysfs / name / "device")
        (sysfs / name / "index").write_text(f"{index}\n")
        (sysfs / name / "dev").write_text(f"{dev}\n")
    return sysfs


def test_a_camera_is_found_on_its_port_whatever_its_number(tmp_path, monkeypatch):
    sysfs = _tree(tmp_path, monkeypatch, {"video0": (PORT_A, 0, "81:0"),
                                          "video1": (PORT_A, 1, "81:1"),
                                          "video2": (PORT_B, 0, "81:2")})
    port = sources.device_port("/dev/video0")

    assert port == str((tmp_path / "usb" / PORT_A).resolve())
    assert sources.device_port("/dev/video1") == port         # its metadata node
    assert sources.find_device(port) == "/dev/video0"
    assert sources.device_port("/dev/video9") is None

    shutil.rmtree(sysfs / "video0")
    shutil.rmtree(sysfs / "video1")
    assert sources.find_device(port) is None                  # unplugged

    _tree(tmp_path, monkeypatch, {"video4": (PORT_A, 0, "81:4"),
                                  "video5": (PORT_A, 1, "81:5")})
    assert sources.find_device(port) == "/dev/video4"         # back under 4


def test_a_node_is_the_cameras_only_if_it_is_the_device_listed(tmp_path, monkeypatch):
    # A file stands in for the node: its device number reads 0:0.
    _tree(tmp_path, monkeypatch, {"video7": (PORT_A, 0, "0:0"),
                                  "video8": (PORT_A, 0, "81:8"),
                                  "video9": (PORT_A, 0, "0:0")})
    (tmp_path / "video7").touch()
    (tmp_path / "video8").touch()

    assert sources.has_node(str(tmp_path / "video7"))
    assert not sources.has_node(str(tmp_path / "video8"))     # another device's number
    assert not sources.has_node(str(tmp_path / "video9"))     # no node at all
