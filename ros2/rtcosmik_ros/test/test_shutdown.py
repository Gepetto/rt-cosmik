"""The bridge stops in order, and a failure is visible.

A Ctrl-C stops the processing first (which closes its recording), then the
cameras, then the node, and only then ROS: nothing publishes on a closed context,
and the recording ends on a complete row. A failure of the processing ends the
bridge with exit code 1, and the launch stops with it.

Opt-in, RTCOSMIK_ROS_TESTS=1: it needs ROS 2 sourced, the GPU, the models and the
sample (scripts/bash/fetch_sample.sh).
"""
import os
import signal
import time

import pytest
from conftest import rows

pytest.importorskip("rclpy", reason="ROS 2 is not sourced")

SETTINGS = """from runpy import run_path
Base = run_path({settings!r})["Settings"]
{inject}

class Settings(Base):
    def __post_init__(self):
        super().__post_init__()
        self.human_height, self.human_weight, self.human_gender = 1.77, 62.0, "f"
        self.SAVE_CSV = True
        self.SAVE_VID = False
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


def _wait(condition, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.5)
    return condition()


def test_a_ctrl_c_stops_the_bridge_in_order(bridge, tmp_path):
    with bridge(tmp_path, SETTINGS, inject="") as run:
        run.launch()
        run.until("RTCOSMIK_INIT_DONE", 240)
        time.sleep(5)
        os.killpg(run.process.pid, signal.SIGINT)
        stopped = _wait(run.gone, 40)
    text = run.log.read_text()
    assert stopped, f"still running 40 s after Ctrl-C:\n{text[-3000:]}"
    assert "runtime loop crashed" not in text and "Traceback" not in text, text[-3000:]
    assert "RT-COSMIK runtime loop terminated" in text
    # The recording closed after the last frame: a complete last row (an empty
    # `missing` is a frame where every landmark was seen).
    recording = run.recording / "joint_angles.csv"
    assert recording.read_text().endswith("\n")
    recorded = rows(recording)
    assert len(recorded) > 50
    assert None not in recorded[-1].values() and None not in recorded[-1]
    float(recorded[-1]["Cervical_Flexion_Extension[rad]"])


def test_a_processing_failure_ends_the_bridge_and_the_launch(bridge, tmp_path):
    with bridge(tmp_path, SETTINGS, inject=FAILURE) as run:
        run.launch()
        ended = _wait(lambda: run.process.poll() is not None, 240)
        gone = _wait(run.gone, 20)
    text = run.log.read_text()
    assert ended, f"the launch kept running after the failure:\n{text[-3000:]}"
    assert "RT-COSMIK runtime loop crashed: injected failure" in text, text[-3000:]
    assert any("marker_bridge" in line and "process has died" in line and "exit code 1" in line
               for line in text.splitlines()), text[-3000:]
    assert gone, "robot_state_publisher or another process of the launch kept running"
