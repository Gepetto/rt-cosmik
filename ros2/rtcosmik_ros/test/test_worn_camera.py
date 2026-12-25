"""With a camera the person wears (worn_camera), the bridge sees the hands by it too,
publishes where it is on TF and what locates it in /rtcosmik/status; the fixed
cameras alone make the recording and the rest of the status.

Every frame of the sample, whose camera 6 stands for the worn one: its calibrated
pose is given in the place of the one the scene would give, but for ten frames.

Opt-in, RTCOSMIK_ROS_TESTS=1: it needs ROS 2 sourced, the GPU, the models, FAH
(scripts/bash/fetch_fah.sh) and the sample (scripts/bash/fetch_sample.sh).
"""
import csv
import os
import random
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
SAMPLE = REPO / "data" / "comfi_sample"
VIDEOS = SAMPLE / "videos" / "2112" / "RobotWelding"
CALIBRATION = SAMPLE / "cam_params" / "2112"

if os.getenv("RTCOSMIK_ROS_TESTS") != "1":
    pytest.skip("the ROS replay test; set RTCOSMIK_ROS_TESTS=1 (ROS 2 sourced, the GPU, "
                "the models, FAH and the sample)", allow_module_level=True)
rclpy = pytest.importorskip("rclpy", reason="ROS 2 is not sourced")
if not VIDEOS.is_dir():
    pytest.skip(f"needs the sample in {SAMPLE} (scripts/bash/fetch_sample.sh)", allow_module_level=True)
if not (REPO / "weights" / "fah" / "weights").is_dir():
    pytest.skip("needs FAH (scripts/bash/fetch_fah.sh)", allow_module_level=True)

import pinocchio as pin  # noqa: E402
from diagnostic_msgs.msg import DiagnosticArray  # noqa: E402
from rclpy.qos import QoSProfile, ReliabilityPolicy  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

FRAME = "worn_camera_optical_frame"
HIDDEN = range(300, 310)
# The settings file runs in the bridge's process: the worn camera's process is the real
# one, but its answers (no marker lies in the sample) are replaced.
SETTINGS = """from runpy import run_path
import numpy as np
import rtcosmik.pipeline.frame_pipeline as _frame_pipeline
Base = run_path({settings!r})["Settings"]
_init = _frame_pipeline.FramePipeline.__init__


def _with_a_known_worn_camera(self, *args, **kwargs):
    from rtcosmik.pipeline.worn_process import WornProcess
    start, view, calls = WornProcess.start, WornProcess.view, [0]

    def started(self, *args):
        calls[0] += 1
        self._placed = True
        return start(self, *args)

    def seen(self):
        found = view(self)
        self.marker = "placed"
        located = calls[0] - 1 not in range({first}, {last})
        return found and found._replace(pose=np.array({pose}) if located else None,
                                        by="scene" if located else None)
    WornProcess.start, WornProcess.view = started, seen
    _init(self, *args, **kwargs)


_frame_pipeline.FramePipeline.__init__ = _with_a_known_worn_camera


class Settings(Base):
    preset = "budget"
    hand_estimator = "fah"
    cameras = (0, 2, 4)
    worn_camera = 6

    def __post_init__(self):
        super().__post_init__()
        self.human_height, self.human_weight, self.human_gender = 1.77, 62.0, "f"
        self.SAVE_CSV = True
        self.SAVE_VID = False
        self.record_hotkeys = False
        self.record_on_start = True
        self.SAVE_DIR = {save_dir!r}
"""


def _stamp(header):
    return header.stamp.sec, header.stamp.nanosec


def _camera_6():
    """The sample's camera 6: (4, 4), world to camera."""
    from rtcosmik.calibration import Calibration
    rig = Calibration.load(str(CALIBRATION), (0, 2, 4, 6))
    world = np.eye(4)                                                # the reference camera to the world
    world[:3, :3], world[:3, 3] = rig.world_R, np.ravel(rig.world_T)
    return np.vstack([rig.projections[rig.cameras.index(6)], [0, 0, 0, 1]]) @ np.linalg.inv(world)


@pytest.fixture(scope="module")
def replay(tmp_path_factory):
    """Build the bridge and replay every frame of the sample; what it published and recorded."""
    root = tmp_path_factory.mktemp("worn")
    workspace = root / "ws"
    workspace.mkdir()
    subprocess.run(["colcon", "build", "--base-paths", str(REPO / "ros2")], cwd=workspace, check=True,
                   capture_output=True)
    settings, log = root / "settings.py", root / "node.log"
    settings.write_text(SETTINGS.format(settings=str(REPO / "settings.py"), save_dir=str(root / "recording"),
                                        first=HIDDEN.start, last=HIDDEN.stop,
                                        pose=_camera_6()[:3].tolist()))
    domain = random.randint(20, 200)
    env = {**os.environ, "ROS_DOMAIN_ID": str(domain), "ROS_HOME": str(root / "ros_home"),
           "RTCOSMIK_SETTINGS_PATH": str(settings), "RTCOSMIK_CAM_CALIB_PATH": str(CALIBRATION),
           "PYTHONPATH": f"{REPO / 'src'}:{os.environ.get('PYTHONPATH', '')}"}
    seen = {"status": [], "worn": {}}
    rclpy.init(domain_id=domain)
    try:
        node = rclpy.create_node("rtcosmik_worn_check")
        qos = QoSProfile(depth=1000, reliability=ReliabilityPolicy.RELIABLE)
        node.create_subscription(DiagnosticArray, "/rtcosmik/status", seen["status"].append, qos)
        node.create_subscription(TFMessage, "/tf", lambda msg: seen["worn"].update(
            {_stamp(t.header): t for t in msg.transforms if t.child_frame_id == FRAME}), qos)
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
    text = log.read_text()
    assert "runtime loop crashed" not in text and "Traceback" not in text, text[-3000:]
    with open(root / "recording" / "joint_angles.csv") as handle:
        seen["rows"] = list(csv.DictReader(handle))
    seen["values"] = [{value.key: value.value for value in msg.status[0].values} for msg in seen["status"]]
    assert len(seen["status"]) == len(seen["rows"]) > 700
    return seen


def test_its_place_is_on_tf_while_it_is_located(replay):
    expected = pin.SE3(_camera_6()).inverse()
    stamps = [_stamp(msg.header) for msg in replay["status"]]
    assert set(replay["worn"]) == {stamp for k, stamp in enumerate(stamps) if k not in HIDDEN}
    for transform in replay["worn"].values():
        assert transform.header.frame_id == "world"
        t, r = transform.transform.translation, transform.transform.rotation
        np.testing.assert_allclose([t.x, t.y, t.z], expected.translation, atol=1e-6)
        np.testing.assert_allclose(pin.Quaternion(r.w, r.x, r.y, r.z).matrix(), expected.rotation, atol=1e-6)


def test_the_status_says_what_locates_it(replay):
    assert [values["worn_camera"] for values in replay["values"]] == [
        "lost" if k in HIDDEN else "scene" for k in range(len(replay["values"]))]


def test_the_fixed_cameras_alone_make_the_rest(replay):
    for values, row in zip(replay["values"], replay["rows"]):
        assert "view_2" in values and "view_3" not in values and "Frame_3" not in row
        assert {key: values[key] for key in values if key in row} == {
            key: row[key] for key in values if key in row}
    # It sees the hands: more views see one than the fixed cameras are.
    assert max(int(values["RHAND_views"]) for values in replay["values"]) == 4
