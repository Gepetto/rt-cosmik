"""The bridge stops in order, and a failure is visible.

A Ctrl-C stops the processing first (which closes its recording), then the
cameras, then the node, and only then ROS: nothing publishes on a closed context,
and the recording ends on a complete row. A failure of the processing ends the
bridge with exit code 1, and the launch stops with it.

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
pytest.importorskip("rclpy", reason="ROS 2 is not sourced")
if not VIDEOS.is_dir():
    pytest.skip(f"needs the sample in {SAMPLE} (scripts/bash/fetch_sample.sh)", allow_module_level=True)

SETTINGS = """from runpy import run_path
Base = run_path({settings!r})["Settings"]
{inject}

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
# The settings file runs in the bridge's process: a failure after 30 frames.
FAILURE = """
import rtcosmik.pipeline.frame_pipeline as _frame_pipeline
_process = _frame_pipeline.FramePipeline.process


def _fails_later(self, frames, advance=1, _calls=[0]):
    _calls[0] += 1
    if _calls[0] > 30:
        raise RuntimeError("injected failure")
    return _process(self, frames, advance)


_frame_pipeline.FramePipeline.process = _fails_later
"""


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    ws = tmp_path_factory.mktemp("ws")
    subprocess.run(["colcon", "build", "--base-paths", str(REPO / "ros2")], cwd=ws, check=True,
                   capture_output=True)
    return ws


def _launch(workspace, tmp_path, inject=""):
    settings = tmp_path / "settings.py"
    settings.write_text(SETTINGS.format(settings=str(REPO / "settings.py"), inject=inject,
                                        save_dir=str(tmp_path / "recording")))
    env = {**os.environ, "ROS_DOMAIN_ID": str(random.randint(20, 200)),
           "ROS_HOME": str(tmp_path / "ros_home"), "RTCOSMIK_SETTINGS_PATH": str(settings),
           "PYTHONPATH": f"{REPO / 'src'}:{os.environ.get('PYTHONPATH', '')}"}
    log = tmp_path / "launch.log"
    with open(log, "w") as out:
        launch = subprocess.Popen(
            ["bash", "-c", f"source {workspace}/install/setup.bash && exec ros2 launch rtcosmik_ros "
             f"start.launch.py use_rviz:=false replay_dir:={VIDEOS} "
             f"cam_calib_path:={SAMPLE}/cam_params/2112"],
            cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    return launch, log


def _group_gone(launch):
    launch.poll()
    try:
        os.killpg(launch.pid, 0)
    except ProcessLookupError:
        return True
    return False


def _wait(condition, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.5)
    return condition()


def _kill(launch):
    if not _group_gone(launch):
        os.killpg(launch.pid, signal.SIGKILL)
        _wait(lambda: _group_gone(launch), 10)


def test_a_ctrl_c_stops_the_bridge_in_order(workspace, tmp_path):
    launch, log = _launch(workspace, tmp_path)
    try:
        assert _wait(lambda: "RTCOSMIK_INIT_DONE" in log.read_text() or launch.poll() is not None, 240)
        assert launch.poll() is None, log.read_text()[-3000:]
        time.sleep(5)
        os.killpg(launch.pid, signal.SIGINT)
        stopped = _wait(lambda: _group_gone(launch), 40)
    finally:
        _kill(launch)
    text = log.read_text()
    assert stopped, f"still running 40 s after Ctrl-C:\n{text[-3000:]}"
    assert "runtime loop crashed" not in text and "Traceback" not in text, text[-3000:]
    assert "RT-COSMIK runtime loop terminated" in text
    # The recording closed after the last frame: a complete last row (an empty
    # `missing` is a frame where every landmark was seen).
    recording = tmp_path / "recording" / "joint_angles.csv"
    assert recording.read_text().endswith("\n")
    with open(recording) as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) > 50
    assert None not in rows[-1].values() and None not in rows[-1]
    float(rows[-1]["Cervical_Flexion_Extension[rad]"])


def test_a_processing_failure_ends_the_bridge_and_the_launch(workspace, tmp_path):
    launch, log = _launch(workspace, tmp_path, inject=FAILURE)
    try:
        ended = _wait(lambda: launch.poll() is not None, 240)
        gone = _wait(lambda: _group_gone(launch), 20)
    finally:
        _kill(launch)
    text = log.read_text()
    assert ended, f"the launch kept running after the failure:\n{text[-3000:]}"
    assert "RT-COSMIK runtime loop crashed: injected failure" in text, text[-3000:]
    assert any("marker_bridge" in line and "process has died" in line and "exit code 1" in line
               for line in text.splitlines()), text[-3000:]
    assert gone, "robot_state_publisher or another process of the launch kept running"
