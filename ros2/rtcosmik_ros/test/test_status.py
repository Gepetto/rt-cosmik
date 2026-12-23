"""The bridge publishes every processed frame's status on /rtcosmik/status.

Replaying every frame of the sample with recording on, and ten frames made lost,
the topic carries one status per recorded row, with the recording's status
columns as its values; a lost frame is published as lost, at level ERROR, and
publishes no markers.

Opt-in, RTCOSMIK_ROS_TESTS=1: it needs ROS 2 sourced, the GPU, the models and the
sample (scripts/bash/fetch_sample.sh).
"""
import csv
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
from visualization_msgs.msg import MarkerArray  # noqa: E402

# The settings file runs in the bridge's process: frames 31 to 40 are lost.
SETTINGS = """from runpy import run_path
import rtcosmik.pipeline.frame_pipeline as _frame_pipeline
Base = run_path({settings!r})["Settings"]
_process = _frame_pipeline.FramePipeline.process


def _ten_lost(self, frames, advance=1, _calls=[0]):
    _calls[0] += 1
    if 30 < _calls[0] <= 40:
        return _frame_pipeline.FrameResult(_frame_pipeline.FrameStatus.LOST,
                                           consecutive_lost=_calls[0] - 30)
    return _process(self, frames, advance)


_frame_pipeline.FramePipeline.process = _ten_lost


class Settings(Base):
    def __post_init__(self):
        super().__post_init__()
        self.human_height, self.human_weight, self.human_gender = 1.77, 62.0, "f"
        self.SAVE_CSV = True
        self.SAVE_VID = False
        self.record_hotkeys = False
        self.record_on_start = True
        self.SAVE_DIR = {save_dir!r}
"""


def test_every_processed_frame_has_its_status_published(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    subprocess.run(["colcon", "build", "--base-paths", str(REPO / "ros2")], cwd=workspace, check=True,
                   capture_output=True)
    settings = tmp_path / "settings.py"
    settings.write_text(SETTINGS.format(settings=str(REPO / "settings.py"),
                                        save_dir=str(tmp_path / "recording")))
    domain = random.randint(20, 200)
    env = {**os.environ, "ROS_DOMAIN_ID": str(domain), "ROS_HOME": str(tmp_path / "ros_home"),
           "RTCOSMIK_SETTINGS_PATH": str(settings),
           "RTCOSMIK_CAM_CALIB_PATH": str(SAMPLE / "cam_params" / "2112"),
           "PYTHONPATH": f"{REPO / 'src'}:{os.environ.get('PYTHONPATH', '')}"}
    statuses, marker_stamps = [], set()
    rclpy.init(domain_id=domain)
    log = tmp_path / "node.log"
    try:
        node = rclpy.create_node("rtcosmik_status_check")
        qos = QoSProfile(depth=1000, reliability=ReliabilityPolicy.RELIABLE)
        node.create_subscription(DiagnosticArray, "/rtcosmik/status", statuses.append, qos)
        node.create_subscription(MarkerArray, "/rtcosmik/markers", lambda msg: msg.markers and marker_stamps.add(
            (msg.markers[0].header.stamp.sec, msg.markers[0].header.stamp.nanosec)), qos)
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
    assert "runtime loop crashed" not in log.read_text()

    with open(tmp_path / "recording" / "joint_angles.csv") as handle:
        rows = list(csv.DictReader(handle))
    assert len(statuses) == len(rows) > 700
    for row, msg in zip(rows, statuses):
        (status,) = msg.status
        values = {value.key: value.value for value in status.values}
        # The recording's status columns, and since when the person may have changed.
        assert values.pop("person_changed") == ""
        assert values == {key: row[key] for key in values}
        assert status.message == values["status"]
    stamps = [(msg.header.stamp.sec, msg.header.stamp.nanosec) for msg in statuses]
    assert stamps == sorted(stamps) and len(set(stamps)) == len(stamps)

    words = [msg.status[0].message for msg in statuses]
    assert words[0] == "calibrating" and words[30:40] == ["lost"] * 10
    assert set(words[1:30] + words[40:]) == {"tracking"}
    lost = statuses[30:40]
    assert [msg.status[0].values[2].value for msg in lost] == [str(k) for k in range(1, 11)]
    assert {msg.status[0].level for msg in lost} == {DiagnosticStatus.ERROR}
    assert {msg.status[0].level for msg in statuses[40:]} == {DiagnosticStatus.OK}
    # Markers for the tracked frames, none for the lost ones.
    assert not marker_stamps & set(stamps[30:40])
    assert set(stamps[40:]) <= marker_stamps
