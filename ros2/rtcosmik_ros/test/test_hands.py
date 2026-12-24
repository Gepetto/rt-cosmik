"""With hands (hand_estimator = "fah"), the bridge publishes them: the fingers in
the URDF and in /rtcosmik/joint_states, each seen hand's measured joints on
/rtcosmik/hand_markers, and how the cameras see each hand in /rtcosmik/status.

Replaying every frame of the sample with recording on, what is published is what
is recorded. The right hand is hidden for ten frames: its measured joints go, and
its fingers stay in the joint states, or their TF would stay behind in the room.

Opt-in, RTCOSMIK_ROS_TESTS=1: it needs ROS 2 sourced, the GPU, the models, FAH
(scripts/bash/fetch_fah.sh) and the sample (scripts/bash/fetch_sample.sh).
"""
import csv
import math
import os
import random
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
SAMPLE = REPO / "data" / "comfi_sample"
VIDEOS = SAMPLE / "videos" / "2112" / "RobotWelding"

if os.getenv("RTCOSMIK_ROS_TESTS") != "1":
    pytest.skip("the ROS replay test; set RTCOSMIK_ROS_TESTS=1 (ROS 2 sourced, the GPU, "
                "the models, FAH and the sample)", allow_module_level=True)
rclpy = pytest.importorskip("rclpy", reason="ROS 2 is not sourced")
if not VIDEOS.is_dir():
    pytest.skip(f"needs the sample in {SAMPLE} (scripts/bash/fetch_sample.sh)", allow_module_level=True)
if not (REPO / "weights" / "fah" / "weights").is_dir():
    pytest.skip("needs FAH (scripts/bash/fetch_fah.sh)", allow_module_level=True)

import pinocchio as pin  # noqa: E402
from diagnostic_msgs.msg import DiagnosticArray  # noqa: E402
from rclpy.qos import QoSProfile, ReliabilityPolicy  # noqa: E402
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
        self.record_hotkeys = False
        self.record_on_start = True
        self.SAVE_DIR = {save_dir!r}
"""


def _stamp(header):
    return header.stamp.sec, header.stamp.nanosec


@pytest.fixture(scope="module")
def replay(tmp_path_factory):
    """Build the bridge and replay every frame of the sample; what it published and recorded."""
    root = tmp_path_factory.mktemp("hands")
    workspace = root / "ws"
    workspace.mkdir()
    subprocess.run(["colcon", "build", "--base-paths", str(REPO / "ros2")], cwd=workspace, check=True,
                   capture_output=True)
    settings, log = root / "settings.py", root / "node.log"
    settings.write_text(SETTINGS.format(settings=str(REPO / "settings.py"), save_dir=str(root / "recording"),
                                        first=HIDDEN.start, last=HIDDEN.stop))
    domain = random.randint(20, 200)
    env = {**os.environ, "ROS_DOMAIN_ID": str(domain), "ROS_HOME": str(root / "ros_home"),
           "RTCOSMIK_SETTINGS_PATH": str(settings),
           "RTCOSMIK_CAM_CALIB_PATH": str(SAMPLE / "cam_params" / "2112"),
           "PYTHONPATH": f"{REPO / 'src'}:{os.environ.get('PYTHONPATH', '')}"}
    seen = {"joints": {}, "hands": {}, "base": {}, "status": []}
    rclpy.init(domain_id=domain)
    try:
        node = rclpy.create_node("rtcosmik_hands_check")
        qos = QoSProfile(depth=1000, reliability=ReliabilityPolicy.RELIABLE)
        node.create_subscription(DiagnosticArray, "/rtcosmik/status", seen["status"].append, qos)
        node.create_subscription(JointState, "/rtcosmik/joint_states",
                                 lambda msg: seen["joints"].update({_stamp(msg.header): msg}), qos)
        node.create_subscription(MarkerArray, "/rtcosmik/hand_markers",
                                 lambda msg: seen["hands"].update({_stamp(msg.markers[0].header): msg}), qos)
        node.create_subscription(TFMessage, "/tf", lambda msg: seen["base"].update(
            {_stamp(t.header): t.transform for t in msg.transforms}), qos)
        with open(log, "w") as out:
            bridge = subprocess.Popen(
                ["bash", "-c", f"source {workspace}/install/setup.bash && exec ros2 run rtcosmik_ros "
                 f"marker_bridge --ros-args -p replay_dir:={VIDEOS} -p replay_every_frame:=true"],
                cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 600
            while "Replay of every frame finished" not in log.read_text():
                assert bridge.poll() is None, log.read_text()[-3000:]
                assert time.monotonic() < deadline, log.read_text()[-3000:]
                rclpy.spin_once(node, timeout_sec=0.05)
            end = time.monotonic() + 2
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=0.05)
        finally:
            os.killpg(bridge.pid, signal.SIGINT)
            try:
                bridge.wait(timeout=40)
            except subprocess.TimeoutExpired:
                os.killpg(bridge.pid, signal.SIGKILL)
                bridge.wait()
    finally:
        rclpy.shutdown()
    assert "runtime loop crashed" not in log.read_text(), log.read_text()[-3000:]
    for name in ("joint_angles", "markers"):
        with open(root / "recording" / f"{name}.csv") as handle:
            seen[name] = list(csv.DictReader(handle))
    seen["stamps"] = [_stamp(msg.header) for msg in seen["status"]]
    seen["urdf"] = root / "ros_home" / "rtcosmik_ros" / "human_scaled.urdf"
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
