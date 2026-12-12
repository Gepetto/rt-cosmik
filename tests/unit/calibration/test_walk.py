"""A walk captured live: every camera's landmarks and capture times, saved for the calibration.

The cameras are played by writing into real shared memory, as camera processes
do; the front end is a fake that reads back what each image was filled with.
"""
import logging
import os
import sys
from datetime import datetime

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../src")))

from rtcosmik.calibration.walk import WalkCapture, load_walk  # noqa: E402
from rtcosmik.config_loader import settings  # noqa: E402
from rtcosmik.front_end.nlf.estimator import Views  # noqa: E402
from rtcosmik.utils.mp_utils import create_camera_shared_ressources  # noqa: E402

SHAPE = (4, 6, 3)
K = np.array([[600.0, 0.0, 3.0], [0.0, 600.0, 2.0], [0.0, 0.0, 1.0]])


class Rig:
    """Two cameras' shared memory, and the frame sets they will publish."""

    def __init__(self, sets):
        (self.buffers, self.stamps, self.locks, self.counters, _, self.stop_event) = \
            create_camera_shared_ressources(2, SHAPE)
        self.sets = list(sets)

    def publish_next(self):
        """Each camera publishes its next image; True once there is none left."""
        if not self.sets:
            return True
        for camera, (value, when) in enumerate(self.sets.pop(0)):
            with self.locks[camera]:
                np.frombuffer(self.buffers[camera], dtype=np.uint8)[:] = value
                self.stamps[camera].value = when.encode()
                self.counters[camera].value += 1
        return False


def views_of(frames):
    """Each camera sees a body at the image's value in cm; nobody in an image of 21."""
    poses = [None if frame[0, 0, 0] == 21 else
             np.full((len(settings.marker_names), 3), frame[0, 0, 0] / 100.0)
             for frame in frames]
    return Views([None] * len(frames), poses, None,
                 [i for i, pose in enumerate(poses) if pose is not None])


def test_the_walk_keeps_every_cameras_landmarks_and_capture_times(tmp_path, caplog):
    rig = Rig([[(10, "2026-12-11 10:00:00.000000"), (11, "2026-12-11 10:00:00.012000")],
               [(20, "2026-12-11 10:00:00.025000"), (21, "2026-12-11 10:00:00.038000")],
               [(30, "2026-12-11 10:00:00.050000"), (31, "2026-12-11 10:00:00.061000")]])
    path = tmp_path / "walk.npz"
    walk = WalkCapture(settings, rig.counters, rig.buffers, rig.locks, rig.stamps,
                       rig.stop_event, [K, K], SHAPE, str(path))
    ticks = iter(range(100))

    with caplog.at_level(logging.INFO):
        walk.capture(views_of, rig.publish_next, clock=lambda: float(next(ticks)))
    walk.save()

    poses3d, stamps = load_walk(str(path))
    assert poses3d.shape == (3, 2, len(settings.marker_names), 3)
    assert np.allclose(poses3d[0, 1], 0.11) and np.allclose(poses3d[2, 0], 0.30)
    # The second camera saw nobody in the second set.
    assert np.isnan(poses3d[1, 1]).all() and np.allclose(poses3d[1, 0], 0.20)
    assert stamps[1, 1] == datetime(2026, 12, 11, 10, 0, 0, 38000).timestamp()
    # One progress line, after 2 s of the fake clock: the second set lacked a view.
    assert "[WALK] 2 s, 2 frame sets, 1 with the person in every view" in caplog.text


def test_a_walk_too_short_to_report_is_still_saved(tmp_path):
    rig = Rig([[(10, "2026-12-11 10:00:00.000000"), (11, "2026-12-11 10:00:00.012000")]])
    path = tmp_path / "walk.npz"
    walk = WalkCapture(settings, rig.counters, rig.buffers, rig.locks, rig.stamps,
                       rig.stop_event, [K, K], SHAPE, str(path))

    walk.capture(views_of, rig.publish_next)
    walk.save()

    poses3d, stamps = load_walk(str(path))
    assert poses3d.shape == (1, 2, len(settings.marker_names), 3) and stamps.shape == (1, 2)


def test_a_walk_with_no_frame_set_is_saved_empty(tmp_path):
    rig = Rig([])
    path = tmp_path / "walk.npz"
    walk = WalkCapture(settings, rig.counters, rig.buffers, rig.locks, rig.stamps,
                       rig.stop_event, [K, K], SHAPE, str(path))

    walk.capture(views_of, rig.publish_next)
    walk.save()

    poses3d, stamps = load_walk(str(path))
    assert poses3d.shape == (0, 2, len(settings.marker_names), 3) and stamps.shape == (0, 2)
