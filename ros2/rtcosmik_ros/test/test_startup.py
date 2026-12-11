"""The bridge loads its calibration as run_pipeline.py does: a world pose file that
cannot be read stops it at startup, with the error; it does not go on in the
reference camera's frame, which would put every published position there.

Opt-in, RTCOSMIK_ROS_TESTS=1: it needs ROS 2 sourced and the sample
(scripts/bash/fetch_sample.sh).
"""
import os
import random
import shutil
import signal
import subprocess
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
SAMPLE = REPO / "data" / "comfi_sample"
VIDEOS = SAMPLE / "videos" / "2112" / "RobotWelding"
CAM_PARAMS = SAMPLE / "cam_params" / "2112"

if os.getenv("RTCOSMIK_ROS_TESTS") != "1":
    pytest.skip("the ROS startup test; set RTCOSMIK_ROS_TESTS=1 (ROS 2 sourced, the sample)",
                allow_module_level=True)
pytest.importorskip("rclpy", reason="ROS 2 is not sourced")
if not VIDEOS.is_dir():
    pytest.skip(f"needs the sample in {SAMPLE} (scripts/bash/fetch_sample.sh)", allow_module_level=True)


def test_an_unreadable_world_pose_stops_the_bridge_at_startup(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    subprocess.run(["colcon", "build", "--base-paths", str(REPO / "ros2")], cwd=workspace, check=True,
                   capture_output=True)
    # The cameras chained from camera 0 (camera 2 has no world pose, so the
    # cam-to-cam files are used), and camera 0's world pose unreadable: only the
    # world transform reads it.
    calibration = tmp_path / "cam_params"
    shutil.copytree(CAM_PARAMS, calibration)
    world = calibration / "extrinsics" / "cam_to_world"
    shutil.rmtree(world / "camera_2")
    (world / "camera_0" / "camera_0_extrinsics.yaml").write_text("{{{ not a pose")
    env = {**os.environ, "ROS_DOMAIN_ID": str(random.randint(20, 200)),
           "RTCOSMIK_CAM_CALIB_PATH": str(calibration),
           "PYTHONPATH": f"{REPO / 'src'}:{os.environ.get('PYTHONPATH', '')}"}
    bridge = subprocess.Popen(
        ["bash", "-c", f"source {workspace}/install/setup.bash && exec ros2 run rtcosmik_ros marker_bridge "
         f"--ros-args -p replay_dir:={VIDEOS} -p replay_every_frame:=true"],
        cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        start_new_session=True)
    try:
        output, _ = bridge.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        os.killpg(bridge.pid, signal.SIGKILL)
        output, _ = bridge.communicate()
        pytest.fail(f"the bridge kept running on an unreadable world pose:\n{output[-3000:]}")
    assert bridge.returncode != 0, output[-3000:]
    assert "load_world_transformation" in output, output[-3000:]
