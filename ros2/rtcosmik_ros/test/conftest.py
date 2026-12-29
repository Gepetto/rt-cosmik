"""The bridge replaying the sample, for this folder's tests.

``bridge`` starts it on a test's settings, in its own ROS domain and process
group, with a node that listens to it, and stops all of it::

    with bridge(tmp_path, SETTINGS) as run:
        run.listen(DiagnosticArray, "/rtcosmik/status", statuses.append)
        run.replay_every_frame()
        run.finish()

Opt-in, RTCOSMIK_ROS_TESTS=1: it needs ROS 2 sourced, the GPU, the models
(scripts/bash/fetch_models.sh) and the sample (scripts/bash/fetch_sample.sh).
"""
import csv
import os
import random
import signal
import subprocess
import time
from functools import partial
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
SAMPLE = REPO / "data" / "comfi_sample"
VIDEOS = SAMPLE / "videos" / "2112" / "RobotWelding"
CAM_PARAMS = SAMPLE / "cam_params" / "2112"


@pytest.fixture(scope="session")
def workspace(tmp_path_factory):
    """The package, built once from this repository."""
    if os.getenv("RTCOSMIK_ROS_TESTS") != "1":
        pytest.skip("a ROS replay test; set RTCOSMIK_ROS_TESTS=1 (ROS 2 sourced, the GPU, "
                    "the models and the sample)")
    if not VIDEOS.is_dir():
        pytest.skip(f"needs the sample in {SAMPLE} (scripts/bash/fetch_sample.sh)")
    folder = tmp_path_factory.mktemp("ws")
    subprocess.run(["colcon", "build", "--base-paths", str(REPO / "ros2")], cwd=folder, check=True,
                   capture_output=True)
    return folder


@pytest.fixture(scope="session")
def bridge(workspace):
    """``bridge(folder, settings, **values)``: a :class:`Bridge` that writes in ``folder``."""
    return partial(Bridge, workspace)


class Bridge:
    """One run of the bridge.

    ``settings`` is the text of its settings file, where ``{settings!r}`` stands
    for the repository's, ``{save_dir!r}`` for the folder ``recording`` and any
    other name for the one of ``values``. The file runs in the bridge's process.
    """

    def __init__(self, workspace, folder, settings, **values):
        self.workspace = workspace
        self.log = folder / "bridge.log"
        self.recording = folder / "recording"
        self.ros_home = folder / "ros_home"
        self.process = None
        path = folder / "settings.py"
        path.write_text(settings.format(settings=str(REPO / "tests" / "body_alone.py"),
                                        save_dir=str(self.recording), **values))
        self.domain = random.randint(20, 200)
        self.env = {**os.environ, "ROS_DOMAIN_ID": str(self.domain), "ROS_HOME": str(self.ros_home),
                    "RTCOSMIK_SETTINGS_PATH": str(path),
                    "PYTHONPATH": f"{REPO / 'src'}:{os.environ.get('PYTHONPATH', '')}"}

    def __enter__(self):
        import rclpy
        rclpy.init(domain_id=self.domain)
        self.node = rclpy.create_node("rtcosmik_check")
        return self

    def __exit__(self, *_):
        import rclpy
        try:
            self._stop()
        finally:
            rclpy.shutdown()

    def listen(self, kind, topic, callback, latched=False):
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        self.node.create_subscription(kind, topic, callback, QoSProfile(
            depth=1000, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL if latched else DurabilityPolicy.VOLATILE))

    def replay_every_frame(self):
        """Start the node alone, on every frame of the sample."""
        self._start(f"ros2 run rtcosmik_ros marker_bridge --ros-args -p replay_dir:={VIDEOS} "
                    "-p replay_every_frame:=true", RTCOSMIK_CAM_CALIB_PATH=str(CAM_PARAMS))

    def replay_live(self, videos=VIDEOS):
        """Start the node alone, on recordings that play as cameras."""
        self._start(f"ros2 run rtcosmik_ros marker_bridge --ros-args -p replay_dir:={videos}",
                    RTCOSMIK_CAM_CALIB_PATH=str(CAM_PARAMS))

    def launch(self, arguments=""):
        """Start the launch file without RViz, the sample playing as cameras."""
        self._start("ros2 launch rtcosmik_ros start.launch.py use_rviz:=false "
                    f"replay_dir:={VIDEOS} cam_calib_path:={CAM_PARAMS} {arguments}")

    def _start(self, command, **env):
        with open(self.log, "w") as out:
            self.process = subprocess.Popen(
                ["bash", "-c", f"source {self.workspace}/install/setup.bash && exec {command}"],
                cwd=REPO, env={**self.env, **env}, stdout=out, stderr=subprocess.STDOUT,
                start_new_session=True)

    def until(self, condition, seconds):
        """Listen until ``condition()``, or until the log says it when it is a text;
        fail if the bridge ends first or after ``seconds``."""
        met = condition if callable(condition) else lambda: condition in self.log.read_text()
        deadline = time.monotonic() + seconds
        while not met():
            assert self.process.poll() is None, f"the bridge ended:\n{self.log.read_text()[-3000:]}"
            assert time.monotonic() < deadline, f"not in {seconds} s:\n{self.log.read_text()[-3000:]}"
            self.listen_for(0.05)

    def finish(self):
        """Listen to the end of :meth:`replay_every_frame`, and to the last messages."""
        self.until("Replay of every frame finished", 600)
        self.listen_for(2)

    def listen_for(self, seconds):
        import rclpy
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)

    def gone(self):
        """Whether everything the bridge started has ended: its whole process group."""
        self.process.poll()               # reaped: a zombie still counts in its group
        try:
            os.killpg(self.process.pid, 0)
        except ProcessLookupError:
            return True
        return False

    def _stop(self):
        for sig, seconds in ((signal.SIGINT, 40), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
            if self.process is None or self.gone():
                return
            if sig != signal.SIGINT:
                print(f"[bridge] still running, {sig.name}:\n{self.log.read_text()[-3000:]}")
            os.killpg(self.process.pid, sig)
            end = time.monotonic() + seconds
            while not self.gone() and time.monotonic() < end:
                time.sleep(0.2)
        assert self.gone(), "the bridge's process group survived SIGKILL"


def rows(path):
    """A recorded CSV file, one dict a row."""
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def stamp_of(header):
    return header.stamp.sec, header.stamp.nanosec
