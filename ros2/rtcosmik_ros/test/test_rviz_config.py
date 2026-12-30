"""RViz, with the package's config, subscribes to what the bridge draws.

The config's marker displays named their topic "Marker Topic", which RViz 2
does not read: it never subscribed, and showed neither the landmarks nor the
collision capsules, only the body's meshes. Run with the config on a virtual
screen (Xvfb), RViz must subscribe to both marker topics.

Opt-in, RTCOSMIK_ROS_TESTS=1: it needs ROS 2 sourced and Xvfb (no GPU, no bridge).
"""
import os
import random
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

CONFIG = Path(__file__).resolve().parents[1] / "rviz" / "markers.rviz"

if os.getenv("RTCOSMIK_ROS_TESTS") != "1":
    pytest.skip("a ROS test; set RTCOSMIK_ROS_TESTS=1 (ROS 2 sourced, Xvfb)", allow_module_level=True)
rclpy = pytest.importorskip("rclpy", reason="ROS 2 is not sourced")
if not (shutil.which("Xvfb") and shutil.which("rviz2")):
    pytest.skip("needs Xvfb and rviz2", allow_module_level=True)

TOPICS = ("/rtcosmik/markers", "/rtcosmik/hand_markers", "/rtcosmik/collision_markers")


def _free_display():
    return next(n for n in range(90, 200) if not Path(f"/tmp/.X11-unix/X{n}").exists()
                and not Path(f"/tmp/.X{n}-lock").exists())


def test_rviz_subscribes_to_the_landmarks_and_the_capsules(tmp_path):
    display, domain = _free_display(), random.randint(20, 200)
    env = {**os.environ, "DISPLAY": f":{display}", "ROS_DOMAIN_ID": str(domain),
           "LIBGL_ALWAYS_SOFTWARE": "1", "ROS_HOME": str(tmp_path)}
    xvfb = subprocess.Popen(["Xvfb", f":{display}", "-screen", "0", "1400x900x24", "-nolisten", "tcp"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rviz = None
    rclpy.init(domain_id=domain)
    try:
        time.sleep(1)
        with open(tmp_path / "rviz.log", "w") as out:
            rviz = subprocess.Popen(["rviz2", "-d", str(CONFIG)], env=env, stdout=out,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        node = rclpy.create_node("rtcosmik_rviz_check")
        subscribed = {}
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            subscribed = {topic: [info.node_name for info in node.get_subscriptions_info_by_topic(topic)]
                          for topic in TOPICS}
            if all(subscribed.values()) or rviz.poll() is not None:
                break
            time.sleep(0.5)
        node.destroy_node()
    finally:
        rclpy.shutdown()
        if rviz is not None:
            os.killpg(rviz.pid, signal.SIGINT)
            try:
                rviz.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(rviz.pid, signal.SIGKILL)
                rviz.wait()
        xvfb.terminate()
        xvfb.wait(timeout=10)

    assert all(subscribed.values()), (subscribed, (tmp_path / "rviz.log").read_text()[-2000:])
    assert all("rviz" in name for names in subscribed.values() for name in names)
