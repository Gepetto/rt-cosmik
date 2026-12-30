"""With hands (hand_estimator = "fah"), the bridge publishes them: the fingers in
the URDF and in /rtcosmik/joint_states, each seen hand's measured joints on
/rtcosmik/hand_markers, and how the cameras see each hand in /rtcosmik/status.

Replaying every frame of the sample with recording on, what is published is what
is recorded. The right hand is hidden for ten frames: its measured joints go, and
its fingers stay in the joint states, or their TF would stay behind in the room.

Opt-in, RTCOSMIK_ROS_TESTS=1: it needs ROS 2 sourced, the GPU, the models, FAH
(scripts/bash/fetch_fah.sh) and the sample (scripts/bash/fetch_sample.sh).
"""
import math

import numpy as np
import pytest
from conftest import REPO, rows, stamp_of

pytest.importorskip("rclpy", reason="ROS 2 is not sourced")
if not (REPO / "weights" / "fah" / "weights").is_dir():
    pytest.skip("needs FAH (scripts/bash/fetch_fah.sh)", allow_module_level=True)

import pinocchio as pin  # noqa: E402
from diagnostic_msgs.msg import DiagnosticArray  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402
from visualization_msgs.msg import Marker, MarkerArray  # noqa: E402

from rtcosmik.hands.stream import HAND_MARKERS  # noqa: E402
from rtcosmik.human_model.hand_chain import FINGER_ANGLES, HAND_JOINTS  # noqa: E402

HIDDEN = range(300, 310)
# The settings file runs in the bridge's process: no view sees the right hand
# in the frames HIDDEN.
SETTINGS = """from runpy import run_path
import numpy as np
import rtcosmik.hands.stream as _stream
Base = run_path({settings!r})["Settings"]
_call = _stream.HandStream.__call__


def _right_hand_hidden(self, *args, _calls=[0], **kwargs):
    hands = _call(self, *args, **kwargs)
    _calls[0] += 1
    if _calls[0] - 1 in range({first}, {last}):
        points, views = hands.points.copy(), np.array(hands.views)
        points[:21], views[0] = np.nan, 0
        hands = hands._replace(points=points, views=views)
    return hands


_stream.HandStream.__call__ = _right_hand_hidden


class Settings(Base):
    preset = "budget"
    hand_estimator = "fah"

    def __post_init__(self):
        super().__post_init__()
        self.human_height, self.human_weight, self.human_gender = 1.77, 62.0, "f"
        self.SAVE_CSV = True
        self.SAVE_VID = False
        self.record_on_start = True
        self.SAVE_DIR = {save_dir!r}
"""


@pytest.fixture(scope="module")
def replay(bridge, tmp_path_factory):
    """Replay every frame of the sample; what the bridge published and recorded."""
    seen = {"joints": {}, "hands": {}, "base": {}, "status": []}
    with bridge(tmp_path_factory.mktemp("hands"), SETTINGS, first=HIDDEN.start, last=HIDDEN.stop) as run:
        run.listen(DiagnosticArray, "/rtcosmik/status", seen["status"].append)
        run.listen(JointState, "/rtcosmik/joint_states",
                   lambda msg: seen["joints"].update({stamp_of(msg.header): msg}))
        run.listen(MarkerArray, "/rtcosmik/hand_markers",
                   lambda msg: seen["hands"].update({stamp_of(msg.markers[0].header): msg}))
        run.listen(TFMessage, "/tf", lambda msg: seen["base"].update(
            {stamp_of(t.header): t.transform for t in msg.transforms}))
        run.replay_every_frame()
        run.finish()
    assert "runtime loop crashed" not in run.log.read_text(), run.log.read_text()[-3000:]
    for name in ("joint_angles", "markers"):
        seen[name] = rows(run.recording / f"{name}.csv")
    seen["stamps"] = [stamp_of(msg.header) for msg in seen["status"]]
    seen["urdf"] = run.ros_home / "rtcosmik_ros" / "human_scaled.urdf"
    assert len(seen["stamps"]) == len(seen["markers"]) > 700
    return seen


def test_the_fingers_follow_the_bodys_joints_and_are_the_recorded_ones(replay):
    messages = [replay["joints"][stamp] for stamp in replay["stamps"][1:]]     # the first calibrates
    for msg in messages:
        assert len(msg.name) == len(msg.position) == 36 + 40 and tuple(msg.name[36:]) == HAND_JOINTS
        assert all(map(math.isfinite, msg.position))
    recorded = np.array([[float(row[name]) for name in FINGER_ANGLES] for row in replay["joint_angles"][1:]])
    published = np.array([msg.position[36:] for msg in messages])
    fitted = np.isfinite(recorded)
    assert fitted.mean() > 0.5 and not fitted[HIDDEN.start - 1:HIDDEN.stop - 1, :20].any()
    np.testing.assert_allclose(published[fitted], recorded[fitted], atol=1e-6)


def test_each_seen_hands_measured_joints_are_published_and_a_lost_ones_deleted(replay):
    for k, stamp in enumerate(replay["stamps"][1:], start=1):
        markers = replay["hands"][stamp].markers
        assert [marker.id for marker in markers] == list(range(42))
        assert [marker.text for marker in markers] == list(HAND_MARKERS)
        for marker in markers:
            recorded = [float(replay["markers"][k][f"{marker.text}_{axis}"]) for axis in "xyz"]
            if math.isnan(recorded[0]):
                assert marker.action == Marker.DELETE
            else:
                assert marker.action == Marker.ADD
                position = marker.pose.position
                np.testing.assert_allclose([position.x, position.y, position.z], recorded, atol=1e-6)
        if k in HIDDEN:
            assert {marker.action for marker in markers[:21]} == {Marker.DELETE}


def test_the_status_tells_how_each_hand_is_seen(replay):
    for k, (msg, row) in enumerate(zip(replay["status"], replay["joint_angles"])):
        values = {value.key: value.value for value in msg.status[0].values}
        for key in ("hands_ms", "RHAND_views", "RHAND_err_px", "LHAND_views", "LHAND_err_px"):
            assert values[key] == row[key]
        if k in HIDDEN:
            assert values["RHAND_views"] == "0"


def test_the_urdfs_fingertips_are_at_the_measured_ones(replay):
    urdf = pin.buildModelFromUrdf(str(replay["urdf"]), pin.JointModelFreeFlyer())
    data, off = urdf.createData(), []
    for stamp in replay["stamps"][100:HIDDEN.start]:
        base, msg = replay["base"][stamp], replay["joints"][stamp]
        q = pin.neutral(urdf)
        q[:7] = [getattr(base.translation, axis) for axis in "xyz"] + [getattr(base.rotation, a) for a in "xyzw"]
        for name, angle in zip(msg.name, msg.position):
            q[urdf.joints[urdf.getJointId(name)].idx_q] = angle
        pin.framesForwardKinematics(urdf, data, q)
        for marker in replay["hands"][stamp].markers:
            if marker.action == Marker.ADD and marker.text.endswith("4"):
                position = marker.pose.position
                off.append(np.linalg.norm(data.oMf[urdf.getFrameId(marker.text)].translation
                                          - [position.x, position.y, position.z]))
    # The model's hand is the person's size, on the body's fitted wrist: near, not equal.
    assert len(off) > 500 and np.median(off) < 0.04
