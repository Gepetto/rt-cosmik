"""The collision body covers the whole person.

On the sample replay, the bridge publishes one capsule per entry of the body's
table, and the lower body's landmarks (pelvis, knees, ankles, feet: skin markers)
lie inside the capsules, frame after frame.

Opt-in, RTCOSMIK_ROS_TESTS=1: it needs ROS 2 sourced, the GPU, the models and the
sample (scripts/bash/fetch_sample.sh).
"""
import os
import random
import signal
import subprocess
import sys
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
                "the models and the sample)", allow_module_level=True)
rclpy = pytest.importorskip("rclpy", reason="ROS 2 is not sourced")
if not VIDEOS.is_dir():
    pytest.skip(f"needs the sample in {SAMPLE} (scripts/bash/fetch_sample.sh)", allow_module_level=True)

from rclpy.qos import QoSProfile, ReliabilityPolicy  # noqa: E402
from visualization_msgs.msg import MarkerArray  # noqa: E402

sys.path.insert(0, str(PACKAGE))
from rtcosmik_ros.collision_body import BODY  # noqa: E402

SETTINGS = """from runpy import run_path
Base = run_path({settings!r})["Settings"]


class Settings(Base):
    def __post_init__(self):
        super().__post_init__()
        self.human_height, self.human_weight, self.human_gender = 1.77, 62.0, "f"
        self.SAVE_CSV = False
        self.SAVE_VID = False
"""
LOWER_BODY = ("RASI", "LASI", "RPSI", "LPSI", "RKNE", "LKNE", "RMKNE", "LMKNE",
              "RANK", "LANK", "RMANK", "LMANK", "R5MHD", "L5MHD", "RTOE", "LTOE", "RHEE", "LHEE")
FRAMES = 150


def _outside(point, capsule):
    """How far ``point`` lies outside a capsule drawn as a cylinder marker."""
    q = capsule.pose.orientation
    axis = np.array([2 * (q.x * q.z + q.w * q.y), 2 * (q.y * q.z - q.w * q.x), 1 - 2 * (q.x ** 2 + q.y ** 2)])
    center = np.array([capsule.pose.position.x, capsule.pose.position.y, capsule.pose.position.z])
    along = np.clip((point - center) @ axis, -capsule.scale.z / 2, capsule.scale.z / 2)
    return np.linalg.norm(point - (center + along * axis)) - capsule.scale.x / 2


def test_the_body_holds_the_lower_body_landmarks(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    subprocess.run(["colcon", "build", "--base-paths", str(REPO / "ros2")], cwd=workspace, check=True,
                   capture_output=True)
    settings = tmp_path / "settings.py"
    settings.write_text(SETTINGS.format(settings=str(REPO / "settings.py")))
    domain = random.randint(20, 200)
    env = {**os.environ, "ROS_DOMAIN_ID": str(domain), "ROS_HOME": str(tmp_path / "ros_home"),
           "RTCOSMIK_SETTINGS_PATH": str(settings),
           "RTCOSMIK_CAM_CALIB_PATH": str(SAMPLE / "cam_params" / "2112"),
           "PYTHONPATH": f"{REPO / 'src'}:{os.environ.get('PYTHONPATH', '')}"}
    log = tmp_path / "node.log"
    with open(log, "w") as out:
        bridge = subprocess.Popen(
            ["bash", "-c", f"source {workspace}/install/setup.bash && exec ros2 run rtcosmik_ros "
             f"marker_bridge --ros-args -p replay_dir:={VIDEOS} -p replay_every_frame:=true"],
            cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    landmarks, capsules = {}, {}
    rclpy.init(domain_id=domain)
    try:
        node = rclpy.create_node("rtcosmik_collision_check")
        qos = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)
        stamp = lambda msg: (msg.markers[0].header.stamp.sec, msg.markers[0].header.stamp.nanosec)
        node.create_subscription(MarkerArray, "/rtcosmik/markers", lambda msg: msg.markers and landmarks.__setitem__(
            stamp(msg), {m.text: np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z])
                         for m in msg.markers}), qos)
        node.create_subscription(MarkerArray, "/rtcosmik/collision_markers",
                                 lambda msg: msg.markers and capsules.__setitem__(stamp(msg), msg.markers), qos)
        deadline = time.monotonic() + 600
        while len(landmarks.keys() & capsules.keys()) < FRAMES:
            assert bridge.poll() is None, log.read_text()[-3000:]
            assert time.monotonic() < deadline, f"{len(capsules)} frames in 600 s:\n{log.read_text()[-3000:]}"
            rclpy.spin_once(node, timeout_sec=0.2)
    finally:
        rclpy.shutdown()
        os.killpg(bridge.pid, signal.SIGINT)
        try:
            bridge.wait(timeout=40)
        except subprocess.TimeoutExpired:
            os.killpg(bridge.pid, signal.SIGKILL)
            bridge.wait()

    frames = sorted(landmarks.keys() & capsules.keys())
    assert {len(capsules[f]) for f in frames} == {len(BODY)}
    inside = {name: np.mean([min(_outside(landmarks[f][name], c) for c in capsules[f]) <= 0.0
                             for f in frames if name in landmarks[f]])
              for name in LOWER_BODY}
    # On the sample, each is inside in 98-100 % of the frames.
    assert all(share >= 0.9 for share in inside.values()), inside
