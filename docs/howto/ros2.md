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
| `/rtcosmik/collision_pose/<capsule>` | `Pose` | One capsule's pose, for each capsule of the collision body below |
| `/rtcosmik/status` | `diagnostic_msgs/DiagnosticArray` | Every processed frame's status, lost frames too (below) |

The node also writes a URDF of the model scaled to the person and hands it to
`robot_state_publisher`, so RViz shows a body of the right size.

## The status

Every processed frame publishes its status on `/rtcosmik/status`, stamped like
that frame's markers, lost frames included: they publish nothing else. The
message holds one `DiagnosticStatus`, named `rtcosmik: person tracking`:

- `message`: the frame's status, `calibrating`, `tracking`, `degraded` or
  `lost`, as the recordings' `status` column ([Frame status](../outputs.md#frame-status)).
- `level`: `OK` for calibrating and tracking, `WARN` for degraded, `ERROR` for
  lost, for monitoring tools such as `rqt_runtime_monitor`. Tracking is `WARN`
  too while `person_changed` is set.
- `values`: the recordings' status columns, by name, as text: `valid_views`,
  `consecutive_lost`, `restarted`, `missing`, each camera's `view_<i>`
  (`fresh`, `held`, `none` or `offline`), the timings and capture times. Then
  `person_changed`: empty, or why the tracked person may have changed since the
  model was calibrated (below).

A person lost is a `lost` status. A pipeline that stalled, stopped or crashed
publishes no status at all: while tracking, one arrives every 17-40 ms (on the
sample, 24 ms median, 39 ms at the 99th percentile), and the frame the model is
calibrated on takes about 1 s. So no status for more than about 2 s means the
pipeline is not running; diagnostics tools call that STALE.

## Cameras and a change of person

The bridge runs live as [Live capture](../live.md) does:

- **A camera that stops** (unplugged, frozen, or its recording ended) is
  offline once the others have gone on for 0.5 s: the frames are processed
  without it, `degraded`, its `view_<i>` `offline`, and it rejoins when it
  sends again ([When a camera stops](../live.md#when-a-camera-stops)).
- **A change of person** is warned about, in the log and as the status's
  `person_changed`, when someone is tracked after 3 s with nobody, or when the
  body proportions drift from the calibrated ones
  ([When the person changes](../live.md#when-the-person-changes)). To calibrate
  the model on the new person, while they stand still in full view:

  ```bash
  ros2 service call /rtcosmik/recalibrate std_srvs/srv/Trigger
  ```

  The next frame they are tracked in is `calibrating` again; the bridge writes
  their URDF and hands it to `robot_state_publisher`, which publishes it again.

## The collision body

Sixteen capsules cover the person, each fixed on one segment of the model
scaled to them. A capsule's pose is the middle of its axis, with z along the
axis; `collision_markers` draws each as a cylinder whose `scale.x` is twice the
radius and `scale.z` the axis's length. Both arrays list the capsules in the
order of the table `BODY` (below), the upper body's nine first, as before; the
markers' `id` is the place in it. Each capsule has its pose topic too.

| Capsule | Axis | Radius |
|---|---|---|
| `right_upperarm`, `left_upperarm` | shoulder to elbow, 95 % of it | 4.5 cm |
| `right_lowerarm`, `left_lowerarm` | elbow to wrist, 95 % of it | 3.5 cm |
| `right_hand`, `left_hand` | 12 cm from the wrist | 3 cm |
| `middle_thorax` | 40 cm down from the thoracic joint | 12 cm |
| `middle_thorax_2` | 24 cm up from the thoracic joint, for the thorax's shape | 14 cm |
| `head` | 25 cm up from the neck | 9 cm |
| `middle_pelvis` | hip to hip | 14 cm |
| `right_upperleg`, `left_upperleg` | hip to knee | 8 cm |
| `right_lowerleg`, `left_lowerleg` | knee to ankle | 6 cm |
| `right_foot`, `left_foot` | heel to the middle of the toe and fifth metatarsal | 5 cm |

The lengths follow the person's model; the radii are fixed. The upper body's
sizes are those the bridge always had. The lower body's hold its skin landmarks
(pelvis, knees, ankles, feet): on the sample replay each lies inside the body
in at least 98 % of the frames, and the feet reach about 2 cm below the floor.
On the same replay the shoulders, the medial elbows, the thumbs and the little
fingers lie up to 2-3 cm outside, and the nose 4 cm. The table is `BODY`, in
`ros2/rtcosmik_ros/rtcosmik_ros/collision_body.py`. The capsules approximate
the person: they are not a safety-rated body.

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
