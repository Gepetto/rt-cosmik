"""The launch takes the cameras and the person as run_pipeline.py does, and the
recording starts and stops on /rtcosmik/record, as with the keys s and q there.

The sample replayed live through ``ros2 launch``, on two of its four cameras, with
its participant's file and the CSV files off at the start.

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

from diagnostic_msgs.msg import DiagnosticArray  # noqa: E402
from rclpy.qos import QoSProfile, ReliabilityPolicy  # noqa: E402
from std_srvs.srv import SetBool  # noqa: E402

# Another person and other cameras than the launch gives: the launch's are used.
SETTINGS = """from runpy import run_path
Base = run_path({settings!r})["Settings"]


class Settings(Base):
    def __post_init__(self):
        super().__post_init__()
        self.cameras = (0, 2, 4, 6)
        self.human_height, self.human_weight, self.human_gender = 1.60, 50.0, "m"
        self.SAVE_CSV = {save_csv}
        self.SAVE_VID = False
        self.record_on_start = False
        self.SAVE_DIR = {save_dir!r}
"""


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    workspace = tmp_path_factory.mktemp("ws")
    subprocess.run(["colcon", "build", "--base-paths", str(REPO / "ros2")], cwd=workspace, check=True,
                   capture_output=True)
    return workspace


@pytest.mark.parametrize("save_csv", [True, False])
def test_the_cameras_the_person_and_the_recording(tmp_path, workspace, save_csv):
    settings = tmp_path / "settings.py"
    settings.write_text(SETTINGS.format(settings=str(REPO / "settings.py"), save_csv=save_csv,
                                        save_dir=str(tmp_path / "recording")))
    domain = random.randint(20, 200)
    env = {**os.environ, "ROS_DOMAIN_ID": str(domain), "ROS_HOME": str(tmp_path / "ros_home"),
           "RTCOSMIK_SETTINGS_PATH": str(settings),
           "PYTHONPATH": f"{REPO / 'src'}:{os.environ.get('PYTHONPATH', '')}"}
    statuses, answers = [], []
    rclpy.init(domain_id=domain)
    log = tmp_path / "launch.log"
    try:
        node = rclpy.create_node("rtcosmik_options_check")
        node.create_subscription(
            DiagnosticArray, "/rtcosmik/status",
            lambda msg: statuses.append({v.key: v.value for v in msg.status[0].values}),
            QoSProfile(depth=1000, reliability=ReliabilityPolicy.RELIABLE))
        client = node.create_client(SetBool, "/rtcosmik/record")
        with open(log, "w") as out:
            launch = subprocess.Popen(
                ["bash", "-c", f"source {workspace}/install/setup.bash && exec ros2 launch rtcosmik_ros "
                 f"start.launch.py use_rviz:=false replay_dir:={VIDEOS} "
                 f"cam_calib_path:={SAMPLE}/cam_params/2112 cameras:='0 2' "
                 f"subject:={SAMPLE}/metadata/2112.yaml"],
                cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)

        def until(condition, seconds):
            deadline = time.monotonic() + seconds
            while not condition():
                assert launch.poll() is None, log.read_text()[-3000:]
                assert time.monotonic() < deadline, log.read_text()[-3000:]
                rclpy.spin_once(node, timeout_sec=0.05)

        def record(on):
            asked = client.call_async(SetBool.Request(data=on))
            until(asked.done, 5)
            answers.append(asked.result())
            return len(statuses)

        try:
            until(lambda: len(statuses) > 40, 240)
            started = record(True)
            until(lambda: len(statuses) > started + 40, 60)
            stopped = record(False)
            until(lambda: len(statuses) > stopped + 40, 60)
        finally:
            os.killpg(launch.pid, signal.SIGINT)
            try:
                launch.wait(timeout=40)
            except subprocess.TimeoutExpired:
                os.killpg(launch.pid, signal.SIGKILL)
                launch.wait()
    finally:
        rclpy.shutdown()

    text = log.read_text()
    assert "Traceback" not in text, text[-3000:]
    assert "Using calibrated cameras [0, 2]" in text and "height=1.77 m, weight=62.0 kg, gender=f" in text
    assert "view_1" in statuses[-1] and "view_2" not in statuses[-1]
    on, off = answers
    assert off.success and on.success == save_csv
    if not save_csv:
        assert "SAVE_CSV" in on.message
        return
    assert str(tmp_path / "recording") in on.message
    with open(tmp_path / "recording" / "joint_angles.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    # From the one request to the other, to within the frames under way.
    assert abs(len(rows) - (stopped - started)) <= 5
    assert "Frame_1" in rows[0] and "Frame_2" not in rows[0]
