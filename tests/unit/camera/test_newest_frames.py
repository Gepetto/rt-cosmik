"""The newest frames of a live rig, read from its cameras' shared memory.

A set waits for a new frame from every camera, except one the others went on
without for the offline timeout: the set then goes on without it,
and takes it back as soon as it sends again. The standalone live process and
the ROS 2 bridge both read here. The cameras are played by writing into real
shared memory; the clock is given, so nothing here waits.
"""
import logging
import math

import numpy as np

from rtcosmik.camera.camera import NewestFrames
from rtcosmik.utils.mp_utils import create_camera_shared_ressources

SHAPE = (4, 6, 3)


class Rig:
    """Shared memory as camera processes fill it, and a reader on it."""

    def __init__(self, num_cameras, caplog=None):
        (self.buffers, self.stamps, self.locks, self.counters, _, _) = \
            create_camera_shared_ressources(num_cameras, SHAPE)
        self.now = 0.0
        self.reader = NewestFrames(self.counters, self.buffers, self.locks, self.stamps, SHAPE,
                                   logger=logging.getLogger("rig"), clock=lambda: self.now)

    def grab(self, i, value, when="1796983200.250000"):
        """Camera ``i`` publishes an image filled with ``value``."""
        with self.locks[i]:
            np.frombuffer(self.buffers[i], dtype=np.uint8)[:] = value
            self.stamps[i].value = when.encode()
            self.counters[i].value += 1


def test_a_set_waits_for_every_camera_and_holds_their_newest_frames():
    rig = Rig(2)
    rig.grab(0, 10)
    assert rig.reader.read() is None

    rig.grab(0, 11)
    rig.grab(1, 20, when="1796983200.500000")
    frames, stamps, counters, advance = rig.reader.read()

    assert [int(f[0, 0, 0]) for f in frames] == [11, 20]
    assert counters == [2, 1] and advance is None
    assert stamps[1] == 1796983200.5
    assert rig.reader.read() is None


def test_a_stamp_is_the_time_the_camera_wrote_in_seconds_since_the_epoch():
    # 02:30 the second time in Paris, 2026-10-25: a local time would read it as
    # the first 02:30, an hour earlier, in the CSV time columns and ROS headers.
    rig = Rig(1)
    rig.grab(0, 1, when="1792891800.250000")
    assert rig.reader.read()[1] == [1792891800.25]


def test_a_set_says_how_far_the_cameras_moved_on():
    rig = Rig(2)
    rig.grab(0, 1)
    rig.grab(1, 1)
    rig.reader.read()
    for _ in range(3):
        rig.grab(0, 2)
        rig.grab(1, 2)

    assert rig.reader.read().advance == 3


def test_a_set_goes_on_without_an_offline_camera_and_takes_it_back(caplog):
    rig = Rig(3)
    for i in range(3):
        rig.grab(i, 1)
    rig.reader.read()

    # Camera 2 stops; the others go on.
    rig.now = 0.1
    rig.grab(0, 2)
    rig.grab(1, 2)
    assert rig.reader.read() is None
    rig.now = 0.7
    rig.grab(0, 3)
    rig.grab(1, 3)
    with caplog.at_level(logging.WARNING, logger="rig"):
        frames, stamps, counters, _ = rig.reader.read()
    assert frames[2] is None and math.isnan(stamps[2]) and math.isnan(counters[2])
    assert [int(f[0, 0, 0]) for f in frames[:2]] == [3, 3]
    assert rig.reader.offline == (2,)
    assert "view_2: no new frame" in caplog.text

    # It sends again: the next set waits for it, and has it.
    rig.now = 0.8
    rig.grab(0, 4)
    rig.grab(1, 4)
    rig.grab(2, 4)
    with caplog.at_level(logging.WARNING, logger="rig"):
        frames, _, _, _ = rig.reader.read()
    assert [int(f[0, 0, 0]) for f in frames] == [4, 4, 4]
    assert rig.reader.offline == ()
    assert "view_2 is back" in caplog.text


def test_cameras_that_all_stop_are_not_offline():
    rig = Rig(2)
    rig.grab(0, 1)
    rig.grab(1, 1)
    rig.reader.read()

    rig.now = 5.0
    assert rig.reader.read() is None
    assert rig.reader.offline == ()
