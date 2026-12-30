"""A live session's processes all stop, by themselves and in bounded time.

Ctrl-C reaches every process of the terminal. The cameras used to quit on it
wherever they were, the shared barrier included, which could leave the others
waiting there for good, and the session's parent waiting on them. Only the
parent acts on it now: it sets the stop event and breaks the barrier
(``stop_processes``). A camera also stops when its parent is gone.

A camera that cannot start -- no first frame, or its source failing at once --
stops the session, saying why, and the script exits with status 1.

The cameras read fake devices: small writers standing in for ffmpeg.
"""
import contextlib
import logging
import multiprocessing as mp
import os
import signal
import sys
import time

import pytest

from rtcosmik.camera import camera as camera_module
from rtcosmik.camera.camera import Camera
from rtcosmik.camera.sources import FFmpegSource
from rtcosmik.utils.mp_utils import (StopRequest, create_camera_shared_ressources,
                                     run_session, start_processes, stop_processes)

SMALL, FPS = (4, 8, 3), 40
STEADY = """
import sys, time
while True:
    sys.stdout.buffer.write(bytes(4 * 8 * 3)); sys.stdout.buffer.flush()
    time.sleep(0.025)
"""
SILENT = "import time; time.sleep(60)"       # a device that never sends a frame
# Frozen: it sends nothing and SIGTERM does not stop it, so releasing it takes 2 s.
FROZEN = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
# ffmpeg failing at once, as on a device another program holds.
BUSY = """
import sys
sys.stderr.write("[video4linux2,v4l2 @ 0x5] Cannot open video device\\n"
                 "/dev/video0: Device or resource busy\\n")
sys.exit(1)
"""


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
    # Every child listed before any is killed: a killed camera lists none,
    # and its ffmpeg, in a session of its own, would be left running.
    everyone = [each for pid in started for each in [pid] + _children(pid)]
    for each in everyone:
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


class _SlowToStop(logging.LoggerAdapter):
    """Takes a second to log that the session is stopping: a second signal
    then lands while the first is handled, as the pair ``timeout`` sends
    sometimes did."""

    def info(self, msg, *args, **kwargs):
        if msg.startswith("[STOP] stopping"):
            time.sleep(1.0)
        super().info(msg, *args, **kwargs)


def _session(writers, pids, slow=None):
    """A live session's parent, as the scripts run it, leading a process group
    as a terminal's foreground job does. ``slow``: ``"start"`` takes 3 s to
    start once the cameras run (as the terminal's hotkeys could), ``"stop"``
    a second to log the stop."""
    os.setpgrp()
    cameras, _, barrier, stop = _cameras(writers)

    @contextlib.contextmanager
    def tell_pids():
        pids.put([camera.pid for camera in cameras])
        if slow == "start":
            time.sleep(3.0)
        yield

    logger = _SlowToStop(logging.getLogger(__name__), {}) if slow == "stop" else None
    sys.exit(run_session(cameras, stop, barrier, while_running=tell_pids(), logger=logger))


def _run_session(writers, started, slow=None):
    """Start a session; returns its parent, its cameras' pids and their ffmpeg's."""
    pids = mp.Queue()
    parent = mp.Process(target=_session, args=(writers, pids, slow))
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


class _CtrlCOnceHeld:
    """A stop event's lock: this process gets a Ctrl-C just after taking it for
    the fifth time, before Python has noted that it must give it back."""

    def __init__(self, lock):
        self._lock, self._pid, self._taken = lock, os.getpid(), 0

    def __enter__(self):
        self._lock.__enter__()
        if os.getpid() == self._pid:                        # not in the cameras
            self._taken += 1
            if self._taken == 5:
                os.kill(self._pid, signal.SIGINT)

    def __exit__(self, *exc_info):
        return self._lock.__exit__(*exc_info)

    def __getattr__(self, name):
        return getattr(self._lock, name)


def _session_interrupted_as_it_asks(writers):
    cameras, _, barrier, stop = _cameras(writers)
    stop._cond = _CtrlCOnceHeld(stop._cond)
    sys.exit(run_session(cameras, stop, barrier))


def test_a_ctrl_c_while_the_parent_reads_the_stop_event_stops_the_session(fake_devices):
    """The event's lock must not stay taken: the stop sets the event."""
    writers = {"/dev/rtcosmik-a": STEADY, "/dev/rtcosmik-b": STEADY}
    started = fake_devices(writers)
    parent = mp.Process(target=_session_interrupted_as_it_asks, args=(writers,))
    parent.start()
    started.append(parent.pid)
    assert _wait_until(lambda: len(_children(parent.pid)) == 2, 5)
    started.extend(_children(parent.pid))

    parent.join(8)

    assert parent.exitcode == 0
    assert all(_gone(pid) for pid in started)


def test_a_second_signal_while_stopping_is_only_answered(fake_devices, capfd):
    """Two Ctrl-C, the second while the first is handled: one clean stop."""
    writers = {"/dev/rtcosmik-a": STEADY, "/dev/rtcosmik-b": STEADY}
    parent, cameras, ffmpeg = _run_session(writers, fake_devices(writers), slow="stop")

    os.killpg(parent.pid, signal.SIGINT)
    time.sleep(0.3)
    os.killpg(parent.pid, signal.SIGINT)
    parent.join(10)

    assert parent.exitcode == 0
    assert all(_gone(pid) for pid in cameras + ffmpeg)
    assert "[STOP] already stopping, this takes up to 10 s" in capfd.readouterr().err


def test_ctrl_c_while_the_session_starts_stops_it_cleanly(fake_devices):
    writers = {"/dev/rtcosmik-a": STEADY, "/dev/rtcosmik-b": STEADY}
    parent, cameras, ffmpeg = _run_session(writers, fake_devices(writers), slow="start")

    os.killpg(parent.pid, signal.SIGINT)      # 1 s into the 3 s start
    parent.join(10)

    assert parent.exitcode == 0
    assert all(_gone(pid) for pid in cameras + ffmpeg)


def test_after_the_session_ctrl_c_does_what_it_did_before(fake_devices):
    """A script may go on after its session (calibrate_from_human solves the
    calibration): it can still be interrupted."""
    writers = {"/dev/rtcosmik-a": STEADY, "missing.mp4": STEADY}
    cameras, _, barrier, stop = _cameras(writers)
    started = fake_devices(writers)
    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)}

    try:
        assert run_session(cameras, stop, barrier) == 1      # missing.mp4 fails at once
        started.extend(camera.pid for camera in cameras)
        assert {signum: signal.getsignal(signum) for signum in handlers} == handlers
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


def test_a_session_stops_when_one_of_its_processes_ends(fake_devices):
    # The second camera's recording does not exist: it fails at once.
    writers = {"/dev/rtcosmik-a": STEADY, "missing.mp4": STEADY}
    parent, cameras, ffmpeg = _run_session(writers, fake_devices(writers))

    parent.join(5)

    assert parent.exitcode == 1
    assert all(_gone(pid) for pid in cameras + ffmpeg)


@pytest.fixture
def in_this_process():
    """Run a camera's ``run()`` in the test process, for its log; returns its
    exit status. The signal handlers it sets are put back."""
    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)}

    def run(camera):
        with pytest.raises(SystemExit) as ended:
            camera.run()
        return ended.value.code

    yield run
    for signum, handler in handlers.items():
        signal.signal(signum, handler)


def test_a_camera_that_sends_no_first_frame_gives_up(fake_devices, in_this_process,
                                                     monkeypatch, caplog):
    monkeypatch.setattr(camera_module, "FIRST_FRAME_TIMEOUT", 1.0)
    writers = {"/dev/rtcosmik-silent": SILENT}
    fake_devices(writers)
    camera = _cameras(writers)[0][0]

    t0 = time.monotonic()
    assert in_this_process(camera) == 1

    assert 1.0 <= time.monotonic() - t0 < 2.5
    assert ("camera 0: /dev/rtcosmik-silent could not start: no frame in 1 s"
            in caplog.text)


def test_a_camera_whose_source_fails_says_why_at_once(fake_devices, in_this_process, caplog):
    writers = {"/dev/rtcosmik-busy": BUSY}
    fake_devices(writers)
    camera = _cameras(writers)[0][0]

    t0 = time.monotonic()
    assert in_this_process(camera) == 1

    assert time.monotonic() - t0 < 1.0
    assert ("camera 0: /dev/rtcosmik-busy could not start: "
            "/dev/video0: Device or resource busy" in caplog.text)


def test_a_camera_whose_recording_is_missing_says_so(in_this_process, caplog):
    camera = _cameras({"missing.mp4": STEADY})[0][0]

    assert in_this_process(camera) == 1

    assert ("camera 0: missing.mp4 could not start: no such recording: missing.mp4"
            in caplog.text)


@pytest.mark.parametrize("failing", [BUSY, FROZEN], ids=["busy", "frozen"])
def test_a_session_whose_camera_cannot_start_stops_with_status_1(fake_devices, monkeypatch,
                                                                 failing):
    # Frozen, the failing camera is still releasing its device when the other
    # one, woken by the broken barrier, has ended: the status must not be
    # that of the first process to end.
    monkeypatch.setattr(camera_module, "FIRST_FRAME_TIMEOUT", 1.0)
    writers = {"/dev/rtcosmik-a": STEADY, "/dev/rtcosmik-failing": failing}
    parent, cameras, ffmpeg = _run_session(writers, fake_devices(writers))

    parent.join(8)

    assert parent.exitcode == 1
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


class _SlowToDelete:
    def __del__(self, sleep=time.sleep):
        sleep(1.0)


def _fails_then_shuts_down_slowly(stop_event, done):
    """A child whose work failed, then whose Python takes a second to shut
    down, as a spawned camera's does (about 0.5 s on the rig)."""
    global _lingering
    StopRequest(stop_event)
    _lingering = _SlowToDelete()          # deleted with the modules, late in shutdown
    done.set()
    raise SystemExit(1)


def test_an_ended_process_keeps_its_exit_status_through_the_stop():
    # The stop's SIGTERM reaches processes that have already ended their
    # work, and are only shutting down: a camera that failed, while another
    # one, woken by the broken barrier, ended first. Python resets its signal
    # handlers early in its shutdown, so the SIGTERM used to end it there,
    # and its exit status 1 turned into -SIGTERM.
    spawn = mp.get_context("spawn")
    stop, done = spawn.Event(), spawn.Event()
    process = spawn.Process(target=_fails_then_shuts_down_slowly, args=(stop, done))
    process.start()
    assert done.wait(20)
    time.sleep(0.5)

    process.terminate()
    process.join(5)

    assert process.exitcode == 1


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
