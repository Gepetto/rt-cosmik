"""The calibrated model's URDF is written under ROS's home, where the user can
write, and robot_state_publisher publishes that file: nothing is written into
the installed package or a source tree. A recalibration (/rtcosmik/recalibrate)
writes the new person's URDF and hands it to robot_state_publisher.
robot_state_publisher moves the model with every joint state.

Opt-in, RTCOSMIK_ROS_TESTS=1: it needs ROS 2 sourced, the GPU, the models and
the sample (scripts/bash/fetch_sample.sh).
"""

import pytest
from conftest import PACKAGE

pytest.importorskip("rclpy", reason="ROS 2 is not sourced")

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
"""


def test_the_scaled_urdf_is_written_under_ros_home_and_published_again_on_recalibration(
        bridge, workspace, tmp_path):
    published, posed, joint_states = [], [], []
    with bridge(tmp_path, SETTINGS) as run:
        written = run.ros_home / "rtcosmik_ros" / "human_scaled.urdf"
        run.launch()
        run.until("RTCOSMIK_INIT_DONE", 240)
        run.listen(String, "/rtcosmik/robot_description", published.append, latched=True)
        run.until(lambda: published, 20)
        first_written = written.read_text()

        # The joints' transforms, one message of them per joint state (the
        # bridge publishes the pelvis's alone).
        run.listen(TFMessage, "/tf", lambda message: posed.append(message)
                   if len(message.transforms) > 1 else None)
        run.listen(JointState, "/rtcosmik/joint_states", joint_states.append)
        run.listen_for(5)

        client = run.node.create_client(Trigger, "/rtcosmik/recalibrate")
        assert client.wait_for_service(timeout_sec=10)
        answer = client.call_async(Trigger.Request())
        run.until(lambda: answer.done() and len(published) >= 2, 60)

    assert published[0].data == first_written
    assert "human_scaled" in published[0].data
    assert answer.result().success
    assert len(joint_states) > 100 and len(posed) > 0.9 * len(joint_states), (
        len(posed), len(joint_states))
    # Calibrated on another frame: other segment lengths, published again.
    assert len(published) == 2, run.log.read_text()[-3000:]
    assert published[1].data == written.read_text() != published[0].data
    share = workspace / "install" / "rtcosmik_ros" / "share" / "rtcosmik_ros" / "urdf"
    assert not (share / "human_scaled.urdf").exists()
    assert not (PACKAGE / "urdf" / "human_scaled.urdf").exists()
