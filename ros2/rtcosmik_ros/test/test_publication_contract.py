"""What the bridge publishes, pinned in publication_contract.json: each topic's type
and its publishers' node, reliability and durability; the services; the launch arguments and
their defaults; the frame IDs and the TF frames; the joint names and their order;
the markers' landmark names and the collision capsules' order. Downstream nodes
rely on all of it, so a change must be deliberate: record the contract again with
RTCOSMIK_ROS_RECORD=1, and review the difference.

The replay of the sample recording through ``ros2 launch``, without RViz, in its
own ROS domain and process group. Opt-in, RTCOSMIK_ROS_TESTS=1: it needs ROS 2
sourced, the GPU, the models (scripts/bash/fetch_models.sh) and the sample
(scripts/bash/fetch_sample.sh). About two minutes.
"""
import json
import math
import os
import random
import re
import signal
import subprocess
import time
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
CONTRACT = Path(__file__).with_name("publication_contract.json")
SAMPLE = REPO / "data" / "comfi_sample"
LISTEN_S = 10.0

if os.getenv("RTCOSMIK_ROS_TESTS") != "1":
    pytest.skip("the ROS replay test; set RTCOSMIK_ROS_TESTS=1 (ROS 2 sourced, the GPU, "
                "the models and the sample)", allow_module_level=True)
rclpy = pytest.importorskip("rclpy", reason="ROS 2 is not sourced")
if not (SAMPLE / "videos" / "2112" / "RobotWelding").is_dir():
    pytest.skip(f"needs the sample in {SAMPLE} (scripts/bash/fetch_sample.sh)", allow_module_level=True)

from geometry_msgs.msg import PoseArray  # noqa: E402
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import Float64MultiArray  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402
from visualization_msgs.msg import MarkerArray  # noqa: E402

SETTINGS = """from runpy import run_path
Base = run_path({settings!r})["Settings"]


class Settings(Base):
    def __post_init__(self):
        super().__post_init__()
        # The sample's subject; no recording.
        self.human_height, self.human_weight, self.human_gender = 1.77, 62.0, "f"
        self.SAVE_CSV = False
        self.SAVE_VID = False
"""


def _run(command, **kwargs):
    return subprocess.run(["bash", "-c", command], check=True, capture_output=True, text=True, **kwargs)


def _launch_arguments(workspace):
    """Each launch argument and its default, from ``--show-args``."""
    shown = _run(f"source {workspace}/install/setup.bash && "
                 "ros2 launch rtcosmik_ros start.launch.py --show-args").stdout
    names = re.findall(r"^\s+'([^']+)':", shown, re.M)
    defaults = re.findall(r"\(default: '([^']*)'\)", shown)
    assert len(names) == len(defaults), shown
    return dict(zip(names, defaults))


@pytest.fixture(scope="module")
def replay(tmp_path_factory):
    """Build the bridge, replay the sample, listen; what was published."""
    root = tmp_path_factory.mktemp("ros")
    workspace = root / "ws"
    workspace.mkdir()
    _run(f"colcon build --base-paths {REPO / 'ros2'}", cwd=workspace)
    settings = root / "settings.py"
    settings.write_text(SETTINGS.format(settings=str(REPO / "settings.py")))
    domain = random.randint(20, 200)
    env = {**os.environ, "ROS_DOMAIN_ID": str(domain), "RTCOSMIK_SETTINGS_PATH": str(settings),
           "ROS_HOME": str(root / "ros_home"),
           "PYTHONPATH": f"{REPO / 'src'}:{os.environ.get('PYTHONPATH', '')}"}
    log = root / "launch.log"
    with open(log, "w") as out:
        launch = subprocess.Popen(
            ["bash", "-c", f"source {workspace}/install/setup.bash && exec ros2 launch rtcosmik_ros "
             f"start.launch.py use_rviz:=false replay_dir:={SAMPLE}/videos/2112/RobotWelding "
             f"cam_calib_path:={SAMPLE}/cam_params/2112"],
            cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    seen = {"stopped_by": None}
    try:
        deadline = time.monotonic() + 240
        while "RTCOSMIK_INIT_DONE" not in log.read_text():
            assert launch.poll() is None, f"the launch ended:\n{log.read_text()[-3000:]}"
            assert time.monotonic() < deadline, f"no RTCOSMIK_INIT_DONE in 240 s:\n{log.read_text()[-3000:]}"
            time.sleep(1)
        seen.update(_listen(domain))
        seen["launch_arguments"] = _launch_arguments(workspace)
    finally:
        seen["stopped_by"] = _stop(launch)
        print(f"[contract] the launch stopped on {seen['stopped_by']}")
    return seen


def _stop(launch):
    """Stop the launch and everything it started: its whole process group."""
    for sig, wait in ((signal.SIGINT, 30), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        try:
            os.killpg(launch.pid, sig)
        except ProcessLookupError:
            return sig.name
        end = time.monotonic() + wait
        while time.monotonic() < end:
            launch.poll()               # reaped: a zombie still counts in its group
            try:
                os.killpg(launch.pid, 0)
            except ProcessLookupError:
                return sig.name
            time.sleep(0.5)
    raise AssertionError("the launch's process group survived SIGKILL")


def _listen(domain):
    """What the graph shows and what arrives, over LISTEN_S seconds."""
    rclpy.init(domain_id=domain)
    node = rclpy.create_node("rtcosmik_contract_check")
    got = {"q": [], "joint_states": [], "markers": [], "collision_poses": [], "collision_markers": [],
           "tf": [], "tf_static": []}
    reliable = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
    latched = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)
    for key, kind, topic, qos in (
            ("q", Float64MultiArray, "/rtcosmik/q", reliable),
            ("joint_states", JointState, "/rtcosmik/joint_states", reliable),
            ("markers", MarkerArray, "/rtcosmik/markers", reliable),
            ("collision_poses", PoseArray, "/rtcosmik/collision_poses", reliable),
            ("collision_markers", MarkerArray, "/rtcosmik/collision_markers", reliable),
            ("tf", TFMessage, "/tf", reliable),
            ("tf_static", TFMessage, "/tf_static", latched)):
        node.create_subscription(kind, topic, got[key].append, qos)
    end = time.monotonic() + LISTEN_S
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    topics = {}
    for name, types in node.get_topic_names_and_types():
        if not (name.startswith("/rtcosmik") or name in ("/tf", "/tf_static")):
            continue
        publishers = sorted(
            ({"node": f"{info.node_namespace.rstrip('/')}/{info.node_name}",
              "reliability": info.qos_profile.reliability.name,
              "durability": info.qos_profile.durability.name}
             for info in node.get_publishers_info_by_topic(name)),
            key=lambda p: (p["node"], p["reliability"], p["durability"]))
        if publishers:
            topics[name] = {"type": types[0], "publishers": publishers}
    services = {name: types[0] for name, types in node.get_service_names_and_types()
                if name.startswith("/rtcosmik/")}
    node.destroy_node()
    rclpy.shutdown()
    return {"topics": topics, "services": services, "messages": got}


def _contract(seen):
    """The pinned part of what was published."""
    m = seen["messages"]
    markers = max(m["markers"], key=lambda a: len(a.markers))
    capsules = m["collision_markers"][-1]
    return {
        "launch_arguments": seen["launch_arguments"],
        "topics": seen["topics"],
        "services": seen["services"],
        "frame_ids": {topic: sorted({msg.header.frame_id for msg in m[key]})
                      for topic, key in (("/rtcosmik/joint_states", "joint_states"),
                                         ("/rtcosmik/collision_poses", "collision_poses"))}
        | {topic: sorted({marker.header.frame_id for array in m[key] for marker in array.markers})
           for topic, key in (("/rtcosmik/markers", "markers"),
                              ("/rtcosmik/collision_markers", "collision_markers"))},
        "tf": sorted({(t.header.frame_id, t.child_frame_id) for msg in m["tf"] for t in msg.transforms}),
        "tf_static": sorted({(t.header.frame_id, t.child_frame_id) for msg in m["tf_static"] for t in msg.transforms}),
        "joint_names": list(m["joint_states"][0].name),
        "markers": {"namespaces": sorted({k.ns for k in markers.markers}),
                    "texts": [k.text for k in sorted(markers.markers, key=lambda k: k.id)]},
        "capsules": {"namespaces": sorted({k.ns for k in capsules.markers}),
                     "ids": [k.id for k in capsules.markers],
                     "types": [k.type for k in capsules.markers]},
    }


def _as_json(value):
    return json.loads(json.dumps(value))


def test_what_the_bridge_publishes_is_the_pinned_contract(replay):
    observed = _as_json(_contract(replay))
    if os.getenv("RTCOSMIK_ROS_RECORD") == "1":
        CONTRACT.write_text(json.dumps(observed, indent=1) + "\n")
        pytest.skip(f"contract recorded in {CONTRACT}: review the difference before committing it")
    pinned = json.loads(CONTRACT.read_text())
    for key in pinned:
        assert observed[key] == pinned[key], key
    assert set(observed) == set(pinned)


def test_the_published_values_are_finite_and_their_stamps_advance(replay):
    m = replay["messages"]
    assert len(m["joint_states"]) > 1 and len(m["q"]) > 1
    for msg in m["joint_states"]:
        assert msg.name and len(msg.name) == len(msg.position)
        assert all(map(math.isfinite, msg.position))
    stamps = [(s.header.stamp.sec, s.header.stamp.nanosec) for s in m["joint_states"]]
    assert stamps == sorted(stamps) and len(set(stamps)) > 1
    # The free-flyer's 7 values (position, quaternion), then one per joint.
    names = len(m["joint_states"][0].name)
    assert all(len(q.data) == 7 + names and all(map(math.isfinite, q.data)) for q in m["q"])
    # The person's collision body, fitted 2 s after calibration: 14 capsules.
    assert m["collision_poses"] and all(len(p.poses) == 14 for p in m["collision_poses"])


def test_every_landmark_is_published_as_a_marker(replay):
    from rtcosmik.config_loader import settings
    markers = max(replay["messages"]["markers"], key=lambda a: len(a.markers))
    assert len(markers.markers) == len(settings.marker_names) == 43
