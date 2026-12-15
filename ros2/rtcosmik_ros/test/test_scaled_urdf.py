"""The calibrated model's URDF is written under ROS's home, where the user can
write, and robot_state_publisher publishes that file: nothing is written into
the installed package or a source tree. A recalibration (/rtcosmik/recalibrate)
writes the new person's URDF and hands it to robot_state_publisher.
robot_state_publisher moves the model with every joint state.

Opt-in, RTCOSMIK_ROS_TESTS=1: it needs ROS 2 sourced, the GPU, the models and
the sample (scripts/bash/fetch_sample.sh).
"""
import os
import random
import signal
import subprocess
import time
from pathlib import Path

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

from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

SETTINGS = """from runpy import run_path
Base = run_path({settings!r})["Settings"]


class Settings(Base):
    def __post_init__(self):
        super().__post_init__()
        self.human_height, self.human_weight, self.human_gender = 1.77, 62.0, "f"
        self.SAVE_CSV = False
        self.SAVE_VID = False
        self.record_hotkeys = False
"""


def test_the_scaled_urdf_is_written_under_ros_home_and_published_again_on_recalibration(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    subprocess.run(["colcon", "build", "--base-paths", str(REPO / "ros2")], cwd=workspace, check=True,
                   capture_output=True)
    settings = tmp_path / "settings.py"
    settings.write_text(SETTINGS.format(settings=str(REPO / "settings.py")))
    ros_home = tmp_path / "ros_home"
    written = ros_home / "rtcosmik_ros" / "human_scaled.urdf"
    domain = random.randint(20, 200)
    env = {**os.environ, "ROS_DOMAIN_ID": str(domain), "ROS_HOME": str(ros_home),
           "RTCOSMIK_SETTINGS_PATH": str(settings),
           "PYTHONPATH": f"{REPO / 'src'}:{os.environ.get('PYTHONPATH', '')}"}
    log = tmp_path / "launch.log"
    with open(log, "w") as out:
        launch = subprocess.Popen(
            ["bash", "-c", f"source {workspace}/install/setup.bash && exec ros2 launch rtcosmik_ros "
             f"start.launch.py use_rviz:=false replay_dir:={VIDEOS} "
             f"cam_calib_path:={SAMPLE}/cam_params/2112"],
            cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.monotonic() + 240
        while "RTCOSMIK_INIT_DONE" not in log.read_text():
            assert launch.poll() is None, f"the launch ended:\n{log.read_text()[-3000:]}"
            assert time.monotonic() < deadline, log.read_text()[-3000:]
            time.sleep(1)
        rclpy.init(domain_id=domain)
        node = rclpy.create_node("rtcosmik_urdf_check")
        published = []
        node.create_subscription(String, "/rtcosmik/robot_description", published.append,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                            durability=DurabilityPolicy.TRANSIENT_LOCAL))
        end = time.monotonic() + 20
        while not published and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.2)
        assert published, log.read_text()[-3000:]
        first_written = written.read_text()

        # The joints' transforms, one message of them per joint state (the
        # bridge publishes the pelvis's alone).
        posed, joint_states = [], []
        node.create_subscription(TFMessage, "/tf", lambda message: posed.append(message)
                                 if len(message.transforms) > 1 else None, 100)
        node.create_subscription(JointState, "/rtcosmik/joint_states", joint_states.append, 100)
        end = time.monotonic() + 5
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.2)

        client = node.create_client(Trigger, "/rtcosmik/recalibrate")
        assert client.wait_for_service(timeout_sec=10)
        answer = client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node, answer, timeout_sec=10)
        end = time.monotonic() + 60
        while len(published) < 2 and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.2)
        node.destroy_node()
        rclpy.shutdown()
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(launch.pid, sig)
            except ProcessLookupError:
                break
            for _ in range(40):
                launch.poll()
                try:
                    os.killpg(launch.pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.5)
            else:
                continue
            break

    assert published[0].data == first_written
    assert "human_scaled" in published[0].data
    assert answer.result().success
    assert len(joint_states) > 100 and len(posed) > 0.9 * len(joint_states), (
        len(posed), len(joint_states))
    # Calibrated on another frame: other segment lengths, published again.
    assert len(published) == 2, log.read_text()[-3000:]
    assert published[1].data == written.read_text() != published[0].data
    share = workspace / "install" / "rtcosmik_ros" / "share" / "rtcosmik_ros" / "urdf"
    assert not (share / "human_scaled.urdf").exists()
    assert not (PACKAGE / "urdf" / "human_scaled.urdf").exists()
