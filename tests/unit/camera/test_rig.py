"""A live rig runs a program's work on its cameras, and always stops.

The cameras read fake devices: small writers standing in for ffmpeg
(``test_shutdown.py``).
"""
import functools
import logging
import multiprocessing as mp
import os
import signal
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from rtcosmik.camera import rig as rig_module
from rtcosmik.camera import sources
from rtcosmik.camera.rig import CameraRig
from rtcosmik.utils import mp_utils

from .test_shutdown import SMALL, STEADY, _gone, _wait_until, fake_devices  # noqa: F401

SETTINGS = SimpleNamespace(height=SMALL[0], width=SMALL[1], fs=40, fourcc="MJPG")
ENDS = """
import sys, time
for _ in range(20):
    sys.stdout.buffer.write(bytes(4 * 8 * 3)); sys.stdout.buffer.flush()
    time.sleep(0.025)
"""


@pytest.fixture
def make_rig(monkeypatch, tmp_path, fake_devices):    # noqa: F811
    """A rig replaying ``writers``' images, one camera each."""
    def make(*writers):
        named = {str(tmp_path / f"camera_{i}.mp4"): writer for i, writer in enumerate(writers)}
        for path in named:
            open(path, "w").close()
        fake_devices(named)
        monkeypatch.setattr(sources, "probe_frame_rate", lambda video: 40.0)
        monkeypatch.setattr(rig_module, "paired_images", lambda videos, logger: None)
        return CameraRig(SETTINGS, range(len(writers)), replay=tmp_path)
    return make


def read_until(rig, enough):
    """Read frame sets until there are ``enough``, or the rig stops."""
    sets = []
    while len(sets) < enough and not rig.stopping():
        frame_set = rig.read()
        if frame_set is not None:
            sets.append(frame_set)
    return sets


def test_the_work_reads_every_camera_and_ends_the_run(make_rig):
    rig, read, threads = make_rig(STEADY, STEADY), [], []

    def work():
        threads.append(threading.current_thread())
        read.extend(read_until(rig, 5))

    assert rig.run(work) == 0
    assert len(read) == 5 and all(len(frames) == 2 for frames, *_ in read)
    assert read[0].frames[0].shape == SMALL
    assert threads != [threading.main_thread()]     # that one waits for Ctrl-C
    assert not mp.active_children()


def test_stop_ends_the_run_from_anywhere(make_rig):
    rig = make_rig(STEADY)
    threading.Timer(1.0, rig.stop).start()
    assert rig.run(lambda: read_until(rig, np.inf)) == 0
    assert not rig.replay_ended()


def test_a_replay_holds_its_first_image_until_released_and_ends_the_run(make_rig, caplog):
    rig, held = make_rig(ENDS), []

    def work():
        held.extend(read_until(rig, 40))            # the recording has 20
        rig.release()
        read_until(rig, np.inf)

    caplog.set_level(logging.INFO)
    assert rig.run(work) == 0
    assert len(held) == 40
    assert "every recording has ended" in caplog.text and rig.replay_ended()


def test_a_failing_work_stops_the_cameras_and_says_why(make_rig, caplog):
    def work():
        raise ValueError("no such thing")

    assert make_rig(STEADY).run(work) == 1
    assert "no such thing" in caplog.text
    assert not mp.active_children()


def test_a_camera_that_ends_stops_the_work(make_rig):
    rig = make_rig(STEADY)

    def work():
        read_until(rig, 2)
        os.kill(mp.active_children()[0].pid, signal.SIGKILL)
        read_until(rig, np.inf)

    assert rig.run(work) == 1


def _in_a_program(make_rig, hangs, pids):
    """A program running a rig, leading a process group as a terminal's
    foreground job does; its work hangs, or goes on until stopped."""
    os.setpgrp()
    rig = make_rig(STEADY, STEADY)
    mp_utils.stop_processes = functools.partial(mp_utils.stop_processes, timeout=1.0)

    def work():
        read_until(rig, 2)
        pids.put([os.getpid()] + [camera.pid for camera in mp.active_children()])
        if hangs:
            time.sleep(60)
        read_until(rig, np.inf)
    os._exit(rig.run(work))


@pytest.mark.parametrize("hangs, status", [(False, 0), (True, 1)])
def test_ctrl_c_ends_the_program_even_when_its_work_hangs(make_rig, hangs, status):
    pids = mp.Queue()
    program = mp.Process(target=_in_a_program, args=(make_rig, hangs, pids))
    program.start()
    running = pids.get(timeout=10)

    os.killpg(program.pid, signal.SIGINT)
    program.join(timeout=5)

    assert program.exitcode == status
    assert _wait_until(lambda: all(_gone(pid) for pid in running), 2)


def test_every_frame_of_the_recordings_is_read_once_without_a_camera(monkeypatch):
    videos = ["camera_0.mp4", "camera_2.mp4"]

    class Recordings:
        def __init__(self, paths, size_wh):
            assert (list(paths), size_wh) == (videos, (SMALL[1], SMALL[0]))
            self.left, self.released = [[1, 1], [2, 2], [3, 3]], False

        def read(self):
            return self.left.pop(0) if self.left else None

        def release(self):
            self.released = True

    opened = []
    monkeypatch.setattr(rig_module, "recorded_videos", lambda folder, cameras: videos)
    monkeypatch.setattr(rig_module, "OfflineVideoSource",
                        lambda **given: opened.append(Recordings(**given)) or opened[0])
    rig = CameraRig(SETTINGS, [0, 2], replay="recordings", every_frame=True)
    read = []

    assert rig.run(lambda: read.extend(read_until(rig, np.inf))) == 0
    assert [(s.frames, s.counters, s.advance) for s in read] == [
        ([1, 1], [1, 1], 1), ([2, 2], [2, 2], 1), ([3, 3], [3, 3], 1)]
    assert np.isnan(read[0].stamps).all() and opened[0].released
    assert rig.replay_ended()


def test_the_cameras_are_the_attached_devices_and_record_beside_the_run(monkeypatch, tmp_path):
    built = []
    monkeypatch.setattr(rig_module, "Camera", lambda *a, **k: built.append((a, k)))
    monkeypatch.setattr(rig_module, "select_live_cameras",
                        lambda calibration, cameras: [camera + 10 for camera in cameras])

    CameraRig(SETTINGS, [0, 2], cam_params="calibration", record_to=tmp_path / "test")
    CameraRig(SETTINGS, [3])                        # nothing calibrated yet

    assert [k["source"] for _, k in built] == ["/dev/video10", "/dev/video12", "/dev/video3"]
    assert [k["record_path"] for _, k in built] == [
        str(tmp_path / "test" / "camera_0.mkv"), str(tmp_path / "test" / "camera_2.mkv"), None]
    assert (tmp_path / "test").is_dir()
    assert not any(k["realtime"] or k["calibrated_event"] for _, k in built)
