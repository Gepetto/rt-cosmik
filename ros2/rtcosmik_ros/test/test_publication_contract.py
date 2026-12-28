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
import re
import subprocess
from pathlib import Path

import pytest

CONTRACT = Path(__file__).with_name("publication_contract.json")
LISTEN_S = 10.0

pytest.importorskip("rclpy", reason="ROS 2 is not sourced")

from geometry_msgs.msg import PoseArray  # noqa: E402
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


def _launch_arguments(workspace):
    """Each launch argument and its default, from ``--show-args``."""
    shown = subprocess.run(["bash", "-c", f"source {workspace}/install/setup.bash && "
                            "ros2 launch rtcosmik_ros start.launch.py --show-args"],
                           check=True, capture_output=True, text=True).stdout
    names = re.findall(r"^\s+'([^']+)':", shown, re.M)
    defaults = re.findall(r"\(default: '([^']*)'\)", shown)
    assert len(names) == len(defaults), shown
    return dict(zip(names, defaults))


@pytest.fixture(scope="module")
def replay(bridge, workspace, tmp_path_factory):
    """Replay the sample and listen; what was published."""
    with bridge(tmp_path_factory.mktemp("contract"), SETTINGS) as run:
        run.launch()
        run.until("RTCOSMIK_INIT_DONE", 240)
        return {**_listen(run), "launch_arguments": _launch_arguments(workspace)}


def _listen(run):
    """What the graph shows and what arrives, over LISTEN_S seconds."""
    node = run.node
    got = {"q": [], "joint_states": [], "markers": [], "collision_poses": [], "collision_markers": [],
           "tf": [], "tf_static": []}
    for key, kind, topic in (
            ("q", Float64MultiArray, "/rtcosmik/q"),
            ("joint_states", JointState, "/rtcosmik/joint_states"),
            ("markers", MarkerArray, "/rtcosmik/markers"),
            ("collision_poses", PoseArray, "/rtcosmik/collision_poses"),
            ("collision_markers", MarkerArray, "/rtcosmik/collision_markers"),
            ("tf", TFMessage, "/tf"),
            ("tf_static", TFMessage, "/tf_static")):
        run.listen(kind, topic, got[key].append, latched=key == "tf_static")
    run.listen_for(LISTEN_S)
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
