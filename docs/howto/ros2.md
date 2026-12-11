# Publish to ROS 2

`rtcosmik_ros`, in this repository's `ros2/rtcosmik_ros`, is a ROS 2 node that
runs RT-COSMIK's live pipeline and publishes its results for RViz and for the
rest of a robot's software. It is a thin wrapper: cameras, calibration,
inverse kinematics and recording are RT-COSMIK's own, configured by the same
`settings.py`. Its [README](https://github.com/Gepetto/rt-cosmik/tree/main/ros2/rtcosmik_ros#readme)
has the details; this page is the short version.

## Build and run

RT-COSMIK's Docker image has ROS 2 Humble. In the container:

```bash
cd /root/workspace/ros_ws
colcon build --base-paths /root/workspace/rt-cosmik/ros2
source install/setup.bash
ros2 launch rtcosmik_ros start.launch.py
```

`--base-paths` points colcon at `ros2/` alone: over the whole checkout it would
stop at RT-COSMIK's own `setup.py` and never find the bridge. Outside Docker,
build from any colcon workspace the same way, with the path of your checkout's
`ros2/`.

The node opens the cameras of `settings.cameras`, as `run_pipeline.py --online`
does (see [Live capture](../live.md#which-cameras-are-used)), and starts RViz
once the model is calibrated on the person in front of the cameras.

## Published topics

| Topic | Type | Contents |
|---|---|---|
| `/rtcosmik/q` | `Float64MultiArray` | The model's configuration, as the columns of `joint_angles.csv` |
| `/rtcosmik/joint_states` | `JointState` | The joint angles, for `robot_state_publisher` |
| `/rtcosmik/markers` | `MarkerArray` | The fused landmarks |
| `/rtcosmik/collision_poses` | `PoseArray` | Poses of the body's collision capsules |
| `/rtcosmik/collision_markers` | `MarkerArray` | The same capsules, drawable |
| `/rtcosmik/collision_pose/<segment>` | `Pose` | One capsule's pose, for `right_upperarm`, `right_lowerarm`, `right_hand`, `left_upperarm`, `left_lowerarm`, `left_hand`, `middle_thorax`, `middle_thorax_2` (a second capsule for the thorax's shape) and `head` |

The node also writes a URDF of the model scaled to the person and hands it to
`robot_state_publisher`, so RViz shows a body of the right size.

## Without cameras

Recordings replay through the node as if they were cameras. The
[sample trial](../getting-started.md) works as is, with the default `cameras`:

```bash
ros2 launch rtcosmik_ros start.launch.py \
    replay_dir:=/root/workspace/rt-cosmik/data/comfi_sample/videos/2112/RobotWelding \
    cam_calib_path:=/root/workspace/rt-cosmik/data/comfi_sample/cam_params/2112
```

The person's height, mass and sex come from `settings.py`; set them to 1.77 m,
62 kg and `'f'` to match the sample's participant.

## Checking what the bridge publishes

What the bridge publishes is pinned in
`ros2/rtcosmik_ros/test/publication_contract.json`: each topic's type and QoS, the
launch arguments, the frame IDs and TF frames, the joint names and their order,
the landmark markers and the collision capsules' order. A test replays the sample
through the bridge and compares; it needs ROS 2 sourced, the GPU, the models and
the sample, and takes about a minute:

```bash
RTCOSMIK_ROS_TESTS=1 python3 -m pytest ros2/rtcosmik_ros/test
```

`docker/check.sh` runs it. After a deliberate change to what the bridge
publishes, record the contract again with `RTCOSMIK_ROS_RECORD=1` and review the
difference before committing it.
