"""The bridge publishes the person's collision body, fitted to them.

Replaying every frame of the sample: nothing on the collision topics until the
body is fitted, 76 frames after calibration (20 samples of the surface, every
4th frame); then 14 capsules (cylinders, and their rounded ends in a namespace
of their own), the first three the right arm; the landmarks lie on the fitted
surface. A recalibration (/rtcosmik/recalibrate) clears the capsules, and the new
person's come 76 frames after the new calibration.

Opt-in, RTCOSMIK_ROS_TESTS=1: it needs ROS 2 sourced, the GPU, the models and the
sample (scripts/bash/fetch_sample.sh).
"""

import numpy as np
import pytest
from conftest import stamp_of

pytest.importorskip("rclpy", reason="ROS 2 is not sourced")

from diagnostic_msgs.msg import DiagnosticArray  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402
from visualization_msgs.msg import Marker, MarkerArray  # noqa: E402

SETTINGS = """from runpy import run_path
Base = run_path({settings!r})["Settings"]


class Settings(Base):
    def __post_init__(self):
        super().__post_init__()
        self.human_height, self.human_weight, self.human_gender = 1.77, 62.0, "f"
        self.SAVE_CSV = False
        self.SAVE_VID = False
"""
AFTER = 76   # frames from a calibration to the fit: 20 samples, every 4th frame
RIGHT_ARM = (("RSHO", "RELB"), ("RELB", "RWRI"), ("RWRI", "RMID"))


def _capsules(array):
    """(start, end, radius) of each cylinder of a collision MarkerArray, by id."""
    out = {}
    for m in array.markers:
        if m.ns != "rtcosmik_collision" or m.action != Marker.ADD:
            continue
        q = m.pose.orientation
        axis = np.array([2 * (q.x * q.z + q.w * q.y), 2 * (q.y * q.z - q.w * q.x), 1 - 2 * (q.x ** 2 + q.y ** 2)])
        centre = np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z])
        out[m.id] = (centre - axis * m.scale.z / 2, centre + axis * m.scale.z / 2, m.scale.x / 2)
    return out


def _outside(point, capsule):
    a, b, r = capsule
    ab = b - a
    t = np.clip((point - a) @ ab / max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(point - (a + t * ab)) - r


def test_the_person_s_collision_body_is_published_once_fitted(bridge, tmp_path):
    statuses, collisions, landmarks = [], [], {}
    with bridge(tmp_path, SETTINGS) as run:
        run.listen(DiagnosticArray, "/rtcosmik/status", statuses.append)
        run.listen(MarkerArray, "/rtcosmik/collision_markers", collisions.append)
        run.listen(MarkerArray, "/rtcosmik/markers", lambda msg: msg.markers and landmarks.__setitem__(
            stamp_of(msg.markers[0].header), {m.text: np.array([m.pose.position.x, m.pose.position.y,
                                                             m.pose.position.z]) for m in msg.markers}))
        client = run.node.create_client(Trigger, "/rtcosmik/recalibrate")
        run.replay_every_frame()
        run.until(lambda: len(collisions) >= 100, 600)
        answer = client.call_async(Trigger.Request())
        run.finish()
    assert "runtime loop crashed" not in run.log.read_text()
    assert answer.result().success

    words = [s.status[0].message for s in statuses]
    stamps = [stamp_of(s.header) for s in statuses]
    calibrations = [i for i, w in enumerate(words) if w == "calibrating"]
    assert len(calibrations) == 2, words[:5]
    cleared = [i for i, c in enumerate(collisions) if all(m.action == Marker.DELETEALL for m in c.markers)]
    drawn = [c for c in collisions if not all(m.action == Marker.DELETEALL for m in c.markers)]
    # Nothing until the body is fitted, 76 frames after calibration.
    assert stamp_of(collisions[0].markers[0].header) == stamps[calibrations[0] + AFTER]
    # The recalibration cleared the capsules; the new body comes 76 frames on.
    assert len(cleared) == 1 and cleared[0] >= 100
    assert stamp_of(collisions[cleared[0] + 1].markers[0].header) == stamps[calibrations[1] + AFTER]

    for array in drawn:
        assert sorted(m.id for m in array.markers if m.ns == "rtcosmik_collision") == list(range(14))
        assert sorted(m.id for m in array.markers if m.ns == "rtcosmik_collision_caps") == list(range(28))
        assert max(m.scale.x for m in array.markers) < 0.4          # none swollen
    # The first three: the right upper arm, forearm and hand (what robot adapters read).
    paired = [(_capsules(c), landmarks[stamp_of(c.markers[0].header)]) for c in drawn
              if stamp_of(c.markers[0].header) in landmarks]
    assert len(paired) > 300
    for capsules, points in paired[::25]:
        for k, (a, b) in enumerate(RIGHT_ARM):
            middle = (points[a] + points[b]) / 2
            # The axis nearest the middle of the segment's two landmarks.
            assert min(capsules, key=lambda i: _outside(middle, capsules[i]) + capsules[i][2]) == k
    # The landmarks, on the skin, lie on the fitted surface.
    distance = [abs(min(_outside(p, c) for c in capsules.values())) for capsules, points in paired
                for p in points.values()]
    assert np.median(distance) < 0.02, np.median(distance)
