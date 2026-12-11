"""The bridge runs the per-frame chain run_pipeline.py runs (FramePipeline).

Replaying every frame of the sample (the node's ``replay_every_frame``), it records
the same joint angles, markers and statuses as ``run_pipeline.py`` offline, row
for row. Replaying live with recording on, as the settings default, it records
every processed frame with its status.

Opt-in, RTCOSMIK_ROS_TESTS=1: it needs ROS 2 sourced, the GPU, the models
(scripts/bash/fetch_models.sh) and the sample (scripts/bash/fetch_sample.sh). A few
minutes.
"""
import csv
import math
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
SAMPLE = REPO / "data" / "comfi_sample"
VIDEOS = SAMPLE / "videos" / "2112" / "RobotWelding"
CAM_PARAMS = SAMPLE / "cam_params" / "2112"

if os.getenv("RTCOSMIK_ROS_TESTS") != "1":
    pytest.skip("the ROS replay test; set RTCOSMIK_ROS_TESTS=1 (ROS 2 sourced, the GPU, "
                "the models and the sample)", allow_module_level=True)
pytest.importorskip("rclpy", reason="ROS 2 is not sourced")
if not VIDEOS.is_dir():
    pytest.skip(f"needs the sample in {SAMPLE} (scripts/bash/fetch_sample.sh)", allow_module_level=True)

SETTINGS = """from runpy import run_path
Base = run_path({settings!r})["Settings"]


class Settings(Base):
    def __post_init__(self):
        super().__post_init__()
        # The sample's subject; CSV recording only, into the test's folder.
        self.human_height, self.human_weight, self.human_gender = 1.77, 62.0, "f"
        self.SAVE_CSV = True
        self.SAVE_VID = False
        self.record_hotkeys = False
        self.record_on_start = True
        self.SAVE_DIR = {save_dir!r}
"""
# Times change from run to run; the camera counters differ by construction.
NOT_COMPARED = ("_ms", "time_", "Frame")


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    """The bridge, built from this repository."""
    ws = tmp_path_factory.mktemp("ws")
    subprocess.run(["colcon", "build", "--base-paths", str(REPO / "ros2")], cwd=ws, check=True,
                   capture_output=True)
    return ws


def _settings(folder, save_dir):
    path = folder / "settings.py"
    path.write_text(SETTINGS.format(settings=str(REPO / "settings.py"), save_dir=str(save_dir)))
    return path


def _env(settings):
    return {**os.environ, "ROS_DOMAIN_ID": str(random.randint(20, 200)),
            "ROS_HOME": str(Path(settings).parent / "ros_home"),
            "RTCOSMIK_SETTINGS_PATH": str(settings), "RTCOSMIK_CAM_CALIB_PATH": str(CAM_PARAMS),
            "PYTHONPATH": f"{REPO / 'src'}:{os.environ.get('PYTHONPATH', '')}"}


def _run_until(workspace, command, env, log, text, timeout, then=0.0):
    """Run ``command`` (after sourcing the workspace) in its own process group
    until ``text`` appears in its output, ``then`` seconds more, and stop the group."""
    with open(log, "w") as out:
        process = subprocess.Popen(["bash", "-c", f"source {workspace}/install/setup.bash && exec {command}"],
                                   cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    try:
        deadline = time.monotonic() + timeout
        while text not in log.read_text():
            assert process.poll() is None, f"ended early:\n{log.read_text()[-3000:]}"
            assert time.monotonic() < deadline, f"no {text!r} in {timeout} s:\n{log.read_text()[-3000:]}"
            time.sleep(1)
        time.sleep(then)
    finally:
        for sig, wait in ((signal.SIGINT, 30), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                break
            end = time.monotonic() + wait
            while time.monotonic() < end:
                process.poll()
                try:
                    os.killpg(process.pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.5)
            else:
                continue
            break
    return log.read_text()


def _rows(path):
    with open(path) as handle:
        return list(csv.DictReader(handle))


def _same(a, b):
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    return math.isnan(x) and math.isnan(y)


def test_replaying_every_frame_records_what_run_pipeline_records(workspace, tmp_path):
    offline, node = tmp_path / "offline", tmp_path / "node"
    settings = _settings(tmp_path, node)
    subprocess.run([sys.executable, "scripts/python/core/run_pipeline.py", "--dataset", str(SAMPLE),
                    "--participant", "2112", "--task", "RobotWelding", "--out", str(offline)],
                   cwd=REPO, env={**_env(settings), "BROWSER": "true"}, check=True,
                   capture_output=True, timeout=900)
    log = _run_until(workspace, f"ros2 run rtcosmik_ros marker_bridge --ros-args -p replay_dir:={VIDEOS} "
                     "-p replay_every_frame:=true", _env(settings), tmp_path / "node.log",
                     "Replay of every frame finished", timeout=900)
    assert "runtime loop crashed" not in log

    for name in ("joint_angles.csv", "markers.csv"):
        ours, theirs = _rows(node / name), _rows(offline / name)
        assert len(ours) == len(theirs) == 800, name
        columns = [c for c in theirs[0] if c in ours[0] and not any(k in c for k in NOT_COMPARED)]
        assert len(columns) > 40, (name, columns)
        differing = [(i, c, ours[i][c], theirs[i][c]) for i in range(len(ours)) for c in columns
                     if not _same(ours[i][c], theirs[i][c])]
        assert not differing, f"{name}: {len(differing)} values differ, first {differing[:5]}"


def test_a_live_replay_records_every_processed_frame_with_its_status(workspace, tmp_path):
    live = tmp_path / "live"
    settings = _settings(tmp_path, live)
    log = _run_until(workspace, f"ros2 launch rtcosmik_ros start.launch.py use_rviz:=false "
                     f"replay_dir:={VIDEOS} cam_calib_path:={CAM_PARAMS}", _env(settings),
                     tmp_path / "live.log", "RTCOSMIK_INIT_DONE", timeout=240, then=10.0)
    assert "runtime loop crashed" not in log
    rows = _rows(live / "joint_angles.csv")
    assert len(rows) > 50
    assert rows[0]["status"] == "calibrating"
    assert {r["status"] for r in rows} <= {"calibrating", "tracking", "degraded", "lost"}
