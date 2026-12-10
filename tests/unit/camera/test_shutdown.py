"""A live session's processes all stop, by themselves and in bounded time.

Ctrl-C reaches every process of the terminal. The cameras used to quit on it
wherever they were, the shared barrier included, which could leave the others
waiting there for good, and the session's parent waiting on them. Only the
parent acts on it now: it sets the stop event and breaks the barrier
(``stop_processes``). A camera also stops when its parent is gone.

The cameras read fake devices: small writers standing in for ffmpeg.
"""
import multiprocessing as mp
import os
import signal
import sys
import time

import pytest

from rtcosmik.camera.camera import Camera
from rtcosmik.camera.sources import FFmpegSource
from rtcosmik.utils.mp_utils import (create_camera_shared_ressources, start_processes,
                                     stop_processes, wait_for_stop)

SMALL, FPS = (4, 8, 3), 40
STEADY = """
import sys, time
while True:
    sys.stdout.buffer.write(bytes(4 * 8 * 3)); sys.stdout.buffer.flush()
    time.sleep(0.025)
"""
SILENT = "import time; time.sleep(60)"       # a device that never sends a frame


def _cameras(writers):
    """Camera processes, not started, on fake devices named after ``writers``."""
    buffers, stamps, locks, counters, barrier, stop = create_camera_shared_ressources(
        len(writers), SMALL)
    cameras = [Camera(i, buffers[i], stamps[i], locks[i], counters[i], barrier, stop,
                      SMALL, FPS, source=name) for i, name in enumerate(writers)]
    return cameras, counters, barrier, stop


def _children(pid):
    try:
        with open(f"/proc/{pid}/task/{pid}/children") as children:
            return [int(child) for child in children.read().split()]
    except FileNotFoundError:
        return []


def _gone(pid):
    """Whether process ``pid`` has ended (a zombie has)."""
    try:
        with open(f"/proc/{pid}/stat") as stat:
            return stat.read().rsplit(")", 1)[1].split()[0] == "Z"
    except FileNotFoundError:
        return True


def _wait_until(condition, timeout):
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.05)
    return condition()


@pytest.fixture
def fake_devices(monkeypatch):
    """Point ffmpeg at writers; whatever a test leaves running is killed."""
    started = []

    def use(writers):
        monkeypatch.setattr(FFmpegSource, "command",
                            lambda self: [sys.executable, "-c", writers[self.source]])
        return started

    yield use
    for pid in started:
        for each in [pid] + _children(pid):
            try:
                os.kill(each, signal.SIGKILL)
            except ProcessLookupError:
                pass


def _start(cameras, started):
    for camera in cameras:
        camera.start()                         # forked: the patched command goes with them
        started.append(camera.pid)


def test_ctrl_c_is_left_to_the_parent(fake_devices):
    writers = {"/dev/rtcosmik-a": STEADY, "/dev/rtcosmik-b": STEADY}
    cameras, counters, barrier, stop = _cameras(writers)
    _start(cameras, fake_devices(writers))
    assert _wait_until(lambda: min(c.value for c in counters) >= 5, 10)
    ffmpeg = [pid for camera in cameras for pid in _children(camera.pid)]

    for camera in cameras:
        os.kill(camera.pid, signal.SIGINT)
    before = [c.value for c in counters]
    time.sleep(0.5)

    assert all(camera.is_alive() for camera in cameras)
    assert all(c.value > b for c, b in zip(counters, before))
    # Nor does Ctrl-C reach ffmpeg: it is not in the terminal's session.
    assert all(os.getsid(pid) != os.getsid(cameras[0].pid) for pid in ffmpeg)
    assert stop_processes(cameras, stop, barrier, timeout=5) == []
    assert [camera.exitcode for camera in cameras] == [0, 0]
    assert all(_gone(pid) for pid in ffmpeg)


def test_stopping_wakes_the_cameras_that_wait(fake_devices):
    # The steady camera waits at the barrier for the silent one, which waits
    # for its first frame.
    writers = {"/dev/rtcosmik-steady": STEADY, "/dev/rtcosmik-silent": SILENT}
    cameras, counters, barrier, stop = _cameras(writers)
    _start(cameras, fake_devices(writers))
    time.sleep(1.0)

    t0 = time.monotonic()
    assert stop_processes(cameras, stop, barrier, timeout=3) == []
    assert time.monotonic() - t0 < 2
    assert [camera.exitcode for camera in cameras] == [0, 0]


def _session(writers, pids):
    """A live session's parent, as the scripts run it, leading a process group
    as a terminal's foreground job does."""
    os.setpgrp()
    cameras, _, barrier, stop = _cameras(writers)
    try:
        start_processes(cameras)
        pids.put([camera.pid for camera in cameras])
        wait_for_stop(cameras, stop)
    finally:
        stop_processes(cameras, stop, barrier, timeout=5)


def _run_session(writers, started):
    """Start a session; returns its parent, its cameras' pids and their ffmpeg's."""
    pids = mp.Queue()
    parent = mp.Process(target=_session, args=(writers, pids))
    parent.start()
    started.append(parent.pid)
    cameras = pids.get(timeout=10)
    started.extend(cameras)
    time.sleep(1.0)
    return parent, cameras, [pid for camera in cameras for pid in _children(camera)]


@pytest.mark.parametrize("signum, to_whom", [(signal.SIGINT, "the terminal's job"),
                                             (signal.SIGTERM, "the parent")])
def test_a_session_stops_on_ctrl_c_or_sigterm(fake_devices, signum, to_whom):
    writers = {"/dev/rtcosmik-a": STEADY, "/dev/rtcosmik-b": STEADY}
    parent, cameras, ffmpeg = _run_session(writers, fake_devices(writers))
    assert len(ffmpeg) == 2

    if to_whom == "the parent":
        os.kill(parent.pid, signum)
    else:
        os.killpg(parent.pid, signum)
    parent.join(5)

    assert parent.exitcode == 0
    assert all(_gone(pid) for pid in cameras + ffmpeg)


def test_a_session_stops_when_one_of_its_processes_ends(fake_devices):
    # The second camera's recording does not exist: it fails at once.
    writers = {"/dev/rtcosmik-a": STEADY, "missing.mp4": STEADY}
    parent, cameras, ffmpeg = _run_session(writers, fake_devices(writers))

    parent.join(5)

    assert parent.exitcode == 0
    assert all(_gone(pid) for pid in cameras + ffmpeg)


def test_cameras_stop_when_their_parent_dies(fake_devices):
    writers = {"/dev/rtcosmik-a": STEADY, "/dev/rtcosmik-b": STEADY}
    parent, cameras, ffmpeg = _run_session(writers, fake_devices(writers))
    assert len(ffmpeg) == 2

    os.kill(parent.pid, signal.SIGKILL)
    parent.join()

    assert _wait_until(lambda: all(_gone(pid) for pid in cameras + ffmpeg), 3)


def test_a_process_still_loading_ignores_ctrl_c_and_stops_at_once():
    # Like the pipeline loading its models: a spawned child with nothing to
    # finish yet, and no StopRequest. Ctrl-C comes while it starts up.
    loading = mp.get_context("spawn").Process(target=time.sleep, args=(60,))
    start_processes([loading])
    os.kill(loading.pid, signal.SIGINT)
    time.sleep(1.0)
    assert loading.is_alive()

    t0 = time.monotonic()
    assert stop_processes([loading], mp.Event(), mp.Barrier(1), timeout=5) == []

    assert time.monotonic() - t0 < 1
    assert loading.exitcode == -signal.SIGTERM


def _stubborn():
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    while True:
        time.sleep(0.1)


def test_a_process_that_does_not_stop_is_killed():
    process = mp.Process(target=_stubborn)
    process.start()
    time.sleep(0.2)
    ctrl_c = signal.getsignal(signal.SIGINT)

    t0 = time.monotonic()
    assert stop_processes([process], mp.Event(), mp.Barrier(1), timeout=0.5) == [process]

    assert time.monotonic() - t0 < 2
    assert process.exitcode == -signal.SIGKILL
    assert signal.getsignal(signal.SIGINT) is ctrl_c
