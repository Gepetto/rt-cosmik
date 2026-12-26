# rtcosmik_ros

ROS 2 overlay for [RT-COSMIK](https://github.com/Gepetto/rt-cosmik): runs the
live pipeline and publishes the result for RViz and for control.

The node is a thin wrapper: it runs RT-COSMIK's per-frame chain,
`rtcosmik.pipeline.frame_pipeline.FramePipeline`, the one `run_pipeline.py`
runs (front end, fusion, filter, inverse kinematics and each frame's status),
with the same `settings.py`, and capture from `rtcosmik.camera`. So this package
tracks changes to the toolbox without being edited.

## Build and run

This package lives in RT-COSMIK's repository, in `ros2/rtcosmik_ros`. Build it
from any colcon workspace `<ws>`:

```bash
cd <ws> && colcon build --base-paths <rt-cosmik>/ros2
source install/setup.bash
ros2 launch rtcosmik_ros start.launch.py
```

`--base-paths` points colcon at `ros2/` alone: over the whole checkout it would
stop at RT-COSMIK's own `setup.py` and never find this package.

RT-COSMIK must be importable by ROS's Python (`scripts/bash/setup_env.sh`, as
root, in the rt-cosmik checkout: ROS's setuptools is too old for `pip install -e .`), its
models fetched (`scripts/bash/fetch_models.sh`), and — for `ik_type = "mhe"` —
its OCP generated (`scripts/python/core/run_ocp_codegen.py`). `ffmpeg` must be on
`PATH`: cameras are opened through it, not OpenCV.

RT-COSMIK's Docker image has all of this, and ROS 2 Humble: there, `<ws>` is
`/root/workspace/ros_ws` and `<rt-cosmik>` is `/root/workspace/rt-cosmik`. See
RT-COSMIK's [installation guide](../../docs/installation.md).

With the acados backend, `ACADOS_SOURCE_DIR` and the acados `lib/` directory
must be visible to the node. `ros2 launch` inherits the shell environment, so a
normal session is fine; a service started by systemd is not, and will fail at
solver construction.

## Launch arguments

| argument | default | |
|---|---|---|
| `cameras` | *(settings)* | the calibrated cameras to use, as `cameras:='0 2'` |
| `subject` | *(settings)* | the person's YAML file: `height`, `weight`, `gender` |
| `use_rviz` | `true` | start RViz alongside the bridge |
| `cam_calib_path` | *(settings)* | camera calibration directory, COMFI layout |
| `replay_dir` | *(none)* | replay recordings instead of opening cameras |
| `robot_description_topic` | `/rtcosmik/robot_description` | topic for the scaled URDF |

Everything else is configuration and lives in RT-COSMIK's `settings.py` --
backend, solver profile, recording.

Once the model is calibrated, the bridge writes it, scaled to the person, to
`$ROS_HOME/rtcosmik_ros/human_scaled.urdf` (`~/.ros/...` by default), and
robot_state_publisher publishes it on `robot_description_topic`. Nothing is
written into the installed package or a source tree.

Ctrl-C (or SIGTERM) stops the processing first, which closes the recording on a
complete row, then the cameras, then the node. If the processing fails, the
bridge exits with code 1 and the launch stops robot_state_publisher and RViz
with it, so the failure shows in `ros2 launch`'s output.

## Cameras

The node opens the cameras of `settings.cameras`, or of the launch argument
`cameras`, which are calibrated camera ids: the `camera_<id>` of the
calibration files. Each attached device is recognised by its USB port when the
calibration has a `cameras.yaml` (as
`scripts/python/calibration/calibrate_cameras.py` writes), so a recabled rig
keeps its calibration; anything else plugged in, such as a laptop webcam, stays
closed. A requested camera that is not attached stops the node with the list of
what is attached. If the first camera has no world pose, a requested camera
that has one becomes the reference, so positions stay in room coordinates.
Recordings are named after the calibrated ids. This is RT-COSMIK's own
selection (`rtcosmik.camera.cam_utils.select_live_cameras`), the same as
`run_pipeline.py --online`.

## Published topics

| topic | type | |
|---|---|---|
| `/rtcosmik/q` | `Float64MultiArray` | full configuration vector |
| `/rtcosmik/joint_states` | `JointState` | for `robot_state_publisher` |
| `/rtcosmik/markers` | `MarkerArray` | estimated markers |
| `/rtcosmik/hand_markers` | `MarkerArray` | with `hand_estimator` only: each hand's measured joints |
| `/rtcosmik/collision_poses` | `PoseArray` | collision capsule poses |
| `/rtcosmik/collision_markers` | `MarkerArray` | the same, drawable |
| `/rtcosmik/collision_pose/<capsule>` | `Pose` | one capsule's pose |
| `/rtcosmik/status` | `DiagnosticArray` | every processed frame's status, lost frames too |

The node also writes a scaled URDF for the calibrated subject and hands it to
`robot_state_publisher`, so RViz shows a body the right size rather than the
default one.

With `hand_estimator`, the URDF, the joint states and TF have the fingers:
`docs/howto/ros2.md`, "The hands". With `worn_camera`, TF also has where that camera
is, and the status what locates it: `docs/howto/ros2.md`, "The worn camera".

The collision body is fourteen capsules fitted to the person's own surface, 2 s
after calibration (nothing is published on the collision topics until then):
`docs/howto/ros2.md`, "The collision body".

`/rtcosmik/status` tells a person lost (a `lost` status) from a pipeline that
stopped (no status for more than about 2 s): `docs/howto/ros2.md`, "The status".

A camera that stops leaves the bridge running on the others. When the tracked
person may have changed, the status says so (`person_changed`); the service
`/rtcosmik/recalibrate` (`std_srvs/srv/Trigger`) calibrates the model on the new
person: `docs/howto/ros2.md`, "Cameras and a change of person".

## Testing without a rig

Recordings can be replayed through the live path, paced at their own frame rate:

```bash
ros2 launch rtcosmik_ros start.launch.py \
    replay_dir:=<dataset>/videos/<participant>/<task> \
    cam_calib_path:=<dataset>/cam_params/<participant>
```

Files stand in for `/dev/video*`; the camera processes, barrier, shared buffers
and pipeline are the real ones. The sources hold their first frame until the
model is calibrated, matching a subject who stands still for it -- otherwise the
trial runs on during calibration and the model is scaled from whatever pose it
lands on.

This exercises the software path, not the capture hardware: every file source is
always ready, so the barrier never waits and real inter-camera skew is invisible.

RT-COSMIK's sample trial (`scripts/bash/fetch_sample.sh` in rt-cosmik) replays as
is with the default `settings.cameras = (0, 2, 4, 6)`. The subject comes from
`settings.py`, or from the participant's own file, as here.

```bash
ros2 launch rtcosmik_ros start.launch.py \
    replay_dir:=<rt-cosmik>/data/comfi_sample/videos/2112/RobotWelding \
    cam_calib_path:=<rt-cosmik>/data/comfi_sample/cam_params/2112 \
    subject:=<rt-cosmik>/data/comfi_sample/metadata/2112.yaml
```

A live replay skips frames whenever the processing falls behind, as with cameras.
To process every frame of the recordings in order instead, at processing speed,
set the node's `replay_every_frame` parameter: it then records and publishes
exactly what `run_pipeline.py` computes offline for the same trial and settings.
It is a parameter of the node, run without the launch file:

```bash
RTCOSMIK_CAM_CALIB_PATH=<rt-cosmik>/data/comfi_sample/cam_params/2112 \
ros2 run rtcosmik_ros marker_bridge --ros-args \
    -p replay_dir:=<rt-cosmik>/data/comfi_sample/videos/2112/RobotWelding \
    -p replay_every_frame:=true
```

The node logs `Replay of every frame finished` at the end of the recordings.
`ros2/rtcosmik_ros/test/test_replay_parity.py` checks it against
`run_pipeline.py` on the sample (with `RTCOSMIK_ROS_TESTS=1`).

## Recording

Driven by RT-COSMIK's `settings.py`, not by launch arguments:

- `SAVE_CSV` -- markers, joint angles and the posture REBA, with a frame
  counter per camera
- `SAVE_VID` -- one `camera_<id>.mkv` per camera, a stream copy of the camera's
  own MJPEG, so no decode and no re-encode
- `record_on_start` -- write the CSV files from the start (the default); the
  videos cover the whole session either way
- `SAVE_DIR` -- where they go

The service `/rtcosmik/record` (`std_srvs/srv/SetBool`) starts and stops the CSV
files meanwhile, as the keys `s` and `q` do in `run_pipeline.py --online`.
