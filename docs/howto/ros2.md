# Publish to ROS 2

`rtcosmik_ros`, in this repository's `ros2/rtcosmik_ros`, is a ROS 2 node that
runs RT-COSMIK's live pipeline and publishes its results for RViz and for the
rest of a robot's software. It is a thin wrapper: cameras, calibration,
inverse kinematics and recording are RT-COSMIK's own, configured by the same
`settings.py`. Its [README](https://github.com/Gepetto/rt-cosmik/tree/main/ros2/rtcosmik_ros#readme)
has the details; this page is the short version. The node runs only when you
ask for it, in place of the run in the browser, not beside it: see
[Ways to run RT-COSMIK](../running.md).

## Build and run

RT-COSMIK's Docker image has ROS 2 Jazzy. In the container:

```bash
./rtcosmik live --ros
```

This builds the package, in about a second, and launches the node with what
`settings.py` says. To build and launch it yourself, for instance from another
launch file:

```bash
cd /root/workspace/ros_ws
colcon build --base-paths /root/workspace/rt-cosmik/ros2
source install/setup.bash
ros2 launch rtcosmik_ros start.launch.py
```

`--base-paths` points colcon at `ros2/` alone: over the whole checkout it would
stop at RT-COSMIK's own `setup.py` and never find the bridge. The build is
local to the container: rebuild it in each new container. Outside Docker, build
from any colcon workspace the same way, with the path of your checkout's
`ros2/`.

The node opens the cameras of `settings.cameras`, as a run in the browser
does (see [Live capture](../live.md#which-cameras-are-used)), and starts RViz
once the model is calibrated on the person in front of the cameras. Other cameras,
and the person's file (`height`, `weight`, `gender`) in place of the settings':

```bash
./rtcosmik live --ros --cameras 0 2 --subject /path/to/person.yaml
# or
ros2 launch rtcosmik_ros start.launch.py cameras:='0 2' subject:=/path/to/person.yaml
```

## What RViz shows

<video controls preload="metadata" width="100%" src="../assets/hands/rviz.mp4"></video>

([Download the video](../assets/hands/rviz.mp4) if it does not play here. A recording
of two webcams replayed through the node, with the hands on, and RViz filmed at real
speed: its 3D view only, turned towards the person. Left, all that is drawn; right, a
second RViz close to the hands, the capsules unticked.)

- **The model**: the URDF scaled to the person, right side red, left side green, trunk and head
  dark blue, with its fingers when the hands are on.
- **Red points**: the landmarks (`/rtcosmik/markers`).
- **Yellow points**: the hands' joints as the cameras see them
  (`/rtcosmik/hand_markers`). They are on the model's fingers when it follows them well.
- **Light blue shapes**: the collision capsules (`/rtcosmik/collision_markers`), which appear
  a few seconds after the person is calibrated. They hide most of the model: untick
  `Collision Capsules` in the `Displays` panel to see it.

RViz opens looking at the world's origin. Turn the view with the left button, move it with
the middle one and zoom with the wheel; to follow the person, set the view's
`Target Frame` to `middle_pelvis` in the `Views` panel, or to `right_hand` for a hand.

## Published topics

| Topic | Type | Contents |
|---|---|---|
| `/rtcosmik/q` | `Float64MultiArray` | The model's configuration, as the columns of `joint_angles.csv` |
| `/rtcosmik/joint_states` | `JointState` | The joint angles, for `robot_state_publisher` |
| `/rtcosmik/markers` | `MarkerArray` | The fused landmarks |
| `/rtcosmik/hand_markers` | `MarkerArray` | With hands only: each hand's measured joints (below) |
| `/rtcosmik/collision_poses` | `PoseArray` | Poses of the body's collision capsules |
| `/rtcosmik/collision_markers` | `MarkerArray` | The same capsules, drawable |
| `/rtcosmik/collision_pose/<capsule>` | `Pose` | One capsule's pose, for each capsule of the collision body below |
| `/rtcosmik/status` | `diagnostic_msgs/DiagnosticArray` | Every processed frame's status, lost frames too (below) |

The node also writes a URDF of the model scaled to the person and hands it to
`robot_state_publisher`, so RViz shows a body of the right size.

## The hands

With `hand_estimator = "fah"` ([configuration](../configuration.md)), the bridge
publishes the hands too; without it, nothing below exists and the other topics
are unchanged.

- **The fingers** are in the URDF and in `/rtcosmik/joint_states`, whose 40
  finger joints (`right_index_pip_Z`, ...: Z flexes, X abducts) follow the
  body's 36. TF then has every bone (`right_index_middle`, ...) and every hand
  joint by its name in `markers.csv`: `RINDEX4` is the
  right index's tip. A hand no camera sees keeps its last finger angles.
- **The measured joints**, 21 a hand, are on `/rtcosmik/hand_markers` (namespace
  `rtcosmik_hand_markers`, `text` the joint's name, ids 0 to 20 the right hand,
  21 to 41 the left), low-passed as the landmarks are. Those of a hand no camera
  sees come with the action `DELETE`: read the position of `ADD` markers only.
- **The status** has the recordings' hand columns: `RHAND_views` and
  `LHAND_views`, how many cameras saw each hand, 0 for none, and
  `RHAND_err_px`, `LHAND_err_px`, how well they agree, in pixels.

TF gives the fitted model, `hand_markers` what the cameras measured: the
fingertips of the two are 4 mm apart (median; 9 mm at the 90th percentile) on
the sample, and 5 mm (15 mm) on a two-camera recording. `/rtcosmik/q` stays the body's
configuration, without the fingers, and the collision body its fourteen capsules.

## The worn camera

With `worn_camera` ([A worn camera](../live.md#a-worn-camera)), the bridge opens it
after the fixed ones, and the hands are seen by it too. Without it, nothing below
exists.

- **Where it is** is on TF, `world` to `worn_camera_optical_frame` (x right, y down, z
  forward), stamped like the frame's markers. Nothing is sent in a frame it is not
  located in: TF then keeps the last one, whose stamp tells its age.
- **What locates it** ends the status's values, as `worn_camera`: `marker`, `scene`,
  `lost`, `not placed` (the marker, by the fixed cameras) or `no image`. The level
  does not depend on it, nor does the body. A slow drift still reads `scene`.

The other status columns and the recorded CSV files are the fixed cameras'; the hands'
`RHAND_views` and `LHAND_views` count the worn one too.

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
  (`fresh`, `held`, `none` or `offline`), the timings and capture times, and
  `person_changed`: empty, or why the tracked person may have changed since the
  model was calibrated (below).

A person lost is a `lost` status. A pipeline that stalled, stopped or crashed
publishes no status at all: while tracking, one arrives every 17-40 ms (on the
sample, 24 ms median, 39 ms at the 99th percentile), and the frame the model is
calibrated on takes 1.3 to 1.6 s. So no status for more than about 2 s means the
pipeline is not running; diagnostics tools call that STALE.

## Cameras and a change of person

The bridge runs live as [Live capture](../live.md) does:

- **A camera that stops** (unplugged, frozen, or its recording ended) is
  offline once the others have gone on for 0.5 s: the frames are processed
  without it, `degraded`, its `view_<i>` `offline`, and it rejoins when it
  sends again ([When a camera stops](../live.md#when-a-camera-stops)).
- **A change of person** is warned about, in the log and as the status's
  `person_changed`, when someone is tracked after 3 s with nobody, or when the
  body proportions drift from the calibrated ones, or when the model misses the
  landmarks by more than 45 mm over a second, as after a bad calibration
  ([When the person changes](../live.md#when-the-person-changes)). To calibrate
  the model on the new person, while they stand still in full view:

  ```bash
  ros2 service call /rtcosmik/recalibrate std_srvs/srv/Trigger
  ```

  The next frame they are tracked in is `calibrating` again; the bridge writes
  their URDF and hands it to `robot_state_publisher`, which publishes it again.

## Recording

The node writes the same files as a browser run ([Recording](../live.md#recording)),
from the start by default. With `record_on_start = False`, or to leave a part out,
start and stop the CSV files with a service; the videos cover the whole session:

```bash
ros2 service call /rtcosmik/record std_srvs/srv/SetBool "{data: true}"     # false to stop
```

It answers `success: false` when there is nothing to write, `SAVE_CSV` being `False`.

## The collision body

Fourteen capsules cover the person, fitted to them: each moves with one segment
of their model, and its axis, radius and length are fitted to their own
surface, which the pose estimator locates at 1,024 points of the SMPL-X template over the 2 s
after calibration (one frame in four, 20 frames). Until then, and from a
recalibration until the new person's body is fitted, nothing is published on
the collision topics, and a recalibration clears the previous person's
capsules from `collision_markers`.

A capsule's pose is the middle of its axis, with z along the axis;
`collision_markers` draws its straight part as a cylinder (namespace
`rtcosmik_collision`, `id` its place below, `scale.x` twice the radius,
`scale.z` the straight part's length, 0 for a sphere) and its two rounded ends
as spheres (namespace `rtcosmik_collision_caps`, ids `2 id` and `2 id + 1`).
That is the capsule robot collision checkers take: the radius and the straight
part's length, both in the markers. Each capsule has its pose topic too.

| `id` | Capsule | Starts from (fitted from there) |
|---|---|---|
| 0, 1, 2 | `right_upperarm`, `right_lowerarm`, `right_hand` | shoulder to elbow, elbow to wrist, wrist to the middle and little fingers |
| 3, 4, 5 | `left_upperarm`, `left_lowerarm`, `left_hand` | the same, left |
| 6 | `trunk` | the pelvis to the base of the neck; it moves with the thorax |
| 7 | `head` | the neck to the top of the head |
| 8, 9, 10 | `right_upperleg`, `right_lowerleg`, `right_foot` | hip to knee, knee to ankle, heel to the forefoot |
| 11, 12, 13 | `left_upperleg`, `left_lowerleg`, `left_foot` | the same, left |

Which capsule each surface point belongs to is fixed, from six COMFI
participants (51 to 95 kg) lifting:
`src/rtcosmik/human_model/surface_table.py`, derived by
`scripts/python/eval/derive_surface_table.py`. On five COMFI trials (standing work,
lifting and squatting, four cameras) the capsules lie 17 to 21 mm (RMS) from the
person's surface points over the rest of the trial, and 5 % of those points stick
out of them by 33 to 40 mm or more: leave a margin. With a single camera and the
person half out of its image, 22 to 27 mm, and 43 to 51. On the sample replay the
landmarks lie within 2 cm of the fitted surface (median). The surface costs the
bridge 1.7 s more to start and 315 MiB of GPU memory (NLF's TorchScript
model), and each of the 20 frames that sample it about 10 to 60 ms. The
capsules approximate the person: they are not a safety-rated body.

## Without cameras

Recordings replay through the node as if they were cameras. The
[sample trial](../getting-started.md) works as is, with the default `cameras`:

```bash
./rtcosmik live --ros \
    --replay data/comfi_sample/videos/2112/RobotWelding \
    --cam-params data/comfi_sample/cam_params/2112 \
    --subject data/comfi_sample/metadata/2112.yaml
```

Without `--subject`, the person's height, mass and sex come from `settings.py`.

## Checking what the bridge publishes

What the bridge publishes is pinned in
`ros2/rtcosmik_ros/test/publication_contract.json`: each topic's type and QoS, the
services, the launch arguments, the frame IDs and TF frames, the joint names and their order,
the landmark markers and the collision capsules' order. A test replays the sample
through the bridge and compares; it needs ROS 2 sourced, the GPU, the models and
the sample. The bridge's tests, that one included, take about five minutes:

```bash
RTCOSMIK_ROS_TESTS=1 python3 -m pytest ros2/rtcosmik_ros/test
```

`docker/check.sh` runs it. After a deliberate change to what the bridge
publishes, record the contract again with `RTCOSMIK_ROS_RECORD=1` and review the
difference before committing it.
