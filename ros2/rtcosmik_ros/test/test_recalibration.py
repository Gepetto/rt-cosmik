"""After a gap, the bridge says the person may have changed, and recalibrates on request.

Replaying every frame of the sample with 4 s of black frames: nobody is tracked,
then someone is again. The bridge restarts the IK (the restart threshold is set
so that it does) and warns that the person may have changed, in its status
(``person_changed``, level WARN) as in its log; it neither crashes nor stops.
Asked on /rtcosmik/recalibrate, it calibrates the model anew on the next frame,
which clears the warning (user story 42).

Opt-in, RTCOSMIK_ROS_TESTS=1: it needs ROS 2 sourced, the GPU, the models and the
sample (scripts/bash/fetch_sample.sh).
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

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus  # noqa: E402
from rclpy.qos import QoSProfile, ReliabilityPolicy  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402

# The settings file runs in the bridge's process: frames 101 to 260 are black.
SETTINGS = """from runpy import run_path
import numpy as np
import rtcosmik.utils.VideoReader as _video_reader
Base = run_path({settings!r})["Settings"]
_read = _video_reader.OfflineVideoSource.read


def _dark(self, _calls=[0]):
    frames = _read(self)
    _calls[0] += 1
    if frames is not None and 100 < _calls[0] <= 260:
        frames = [np.zeros_like(frame) for frame in frames]
    return frames


_video_reader.OfflineVideoSource.read = _dark


class Settings(Base):
    def __post_init__(self):
        super().__post_init__()
        self.human_height, self.human_weight, self.human_gender = 1.77, 62.0, "f"
        self.SAVE_CSV = False
        self.SAVE_VID = False
        # Any fit residual restarts the IK after a gap.
        self.restart_residual = 1e-6
"""


def test_a_person_back_after_a_gap_is_flagged_until_recalibrated(tmp_path):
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
    statuses, answer = [], None
    rclpy.init(domain_id=domain)
    log = tmp_path / "node.log"
    try:
        node = rclpy.create_node("rtcosmik_recalibration_check")
        node.create_subscription(
            DiagnosticArray, "/rtcosmik/status",
            lambda msg: statuses.append((msg.status[0].message, msg.status[0].level,
                                         {v.key: v.value for v in msg.status[0].values})),
            QoSProfile(depth=1000, reliability=ReliabilityPolicy.RELIABLE))
        client = node.create_client(Trigger, "/rtcosmik/recalibrate")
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
                if answer is None and statuses and statuses[-1][2]["person_changed"]:
                    # Asked while the warning stands, some frames after it.
                    answer = client.call_async(Trigger.Request())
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

    text = log.read_text()
    assert "runtime loop crashed" not in text and "Traceback" not in text, text[-3000:]
    assert answer is not None and answer.result().success
    words = [word for word, _, _ in statuses]
    # The black frames are lost; the person comes back with the IK restarted.
    back = next(i for i in range(words.index("lost"), len(words)) if words[i] != "lost")
    assert back - words.index("lost") >= 120
    word, level, values = statuses[back]
    assert values["restarted"] == "1"
    assert values["person_changed"] == "nobody tracked for 4.0 s"
    assert "[IK] restarted after" in text and "the tracked person may have changed" in text
    # Flagged, at WARN, until the recalibration, which clears it.
    again = words.index("calibrating", back)
    flagged = statuses[back:again]
    assert all(v["person_changed"] for _, _, v in flagged)
    assert all(level == DiagnosticStatus.WARN for word, level, _ in flagged if word == "tracking")
    assert all(not v["person_changed"] and level == DiagnosticStatus.OK
               for word, level, v in statuses[again:] if word == "tracking")
    assert words[again + 1:].count("tracking") > 100
