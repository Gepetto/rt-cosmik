<p align="center">
  <img src="docs/assets/logo.png" alt="COSMIK logo" width="150">
</p>

<h1 align="center">RT-COSMIK</h1>

<p align="center">
  <b>Real-time, markerless, whole-body biomechanics from ordinary cameras.</b><br>
  Joint angles of an anatomical human model, from one to four webcams, at 40&nbsp;Hz.
</p>

> [!IMPORTANT]
> **For the reviewers.** This is the anonymous code of the paper *RT-COSMIK: a
> Real-Time low-Cost and Open-Source toolbox for Markerless Inverse Kinematics*,
> submitted to IEEE Transactions on Industrial Informatics. The whole repository is
> the toolbox; [`paper/`](paper/README.md) reproduces the paper's results: which
> command gives which table, figure and number, from the public COMFI and OpenCap
> datasets, and how long each takes. Every table and statistic of the paper comes
> back from the published per-trial scores in seconds, without a GPU:
>
> ```bash
> python3 paper/scripts/tables.py --results paper/results/table1
> ```
>
> The runs behind them are redone on the CPU from the recorded pose estimates;
> those of one participant are included, so that the published per-trial scores
> can be checked without a GPU ([`paper/README.md`](paper/README.md)).

RT-COSMIK estimates the joint angles and the global pose of a whole-body
biomechanical model from synchronized RGB cameras, live, at the camera rate. It
was built for the workplace: continuous ergonomic monitoring of operators, and
human–robot collaboration, where the robot needs to know where the operator's
body is.

- **Real time.** 40 Hz with four 720p webcams on a single workstation, from
  images to joint angles.
- **Biomechanical.** Joint angles defined as the International Society of
  Biomechanics recommends, on the
  [human model of example-robot-data](https://github.com/Gepetto/example-robot-data/tree/devel/robots/human_description),
  scaled to each person from their height, mass and sex. Every run also scores
  each frame's posture with REBA, from the angles measured from the person's
  neutral posture.
- **One to four cameras.** A single camera already gives usable joint angles;
  more cameras mainly locate the body better in the room.
- **Moving-horizon inverse kinematics.** Each estimate is fitted over the last
  few frames, under joint limits. The solver is generated once: a new person is
  a parameter update, not a recompilation.
- **Works with your robot.** Cameras are calibrated in the robot's frame, and a
  ROS 2 node publishes joint states, markers and collision capsules.
- **Open to other pose estimators.** Any network that returns 3D or 2D body
  landmarks per view can replace the default one, including slower foundation
  models for offline processing.

RT-COSMIK builds on
[Pinocchio](https://github.com/stack-of-tasks/pinocchio),
[CasADi](https://web.casadi.org), [acados](https://github.com/acados/acados) and
[fatrop](https://github.com/meco-group/fatrop), with
[NLF](https://github.com/isarandi/nlf) as its default pose estimator.

## How it works

For every set of synchronized images:

1. **Estimate landmarks in each view.** A person detector (YOLO) finds the
   operator and [NLF](https://github.com/isarandi/nlf) regresses 3D anatomical
   landmarks (pelvis, spine, limbs, hands, feet, head) in each camera's frame,
   with an uncertainty for each.
2. **Fuse the views.** The landmarks of all cameras are brought into one frame,
   averaged with weights from their uncertainty, then low-pass filtered.
3. **Fit the model to the person, once.** On the first frame, while the person
   stands still, the model is scaled to them.
4. **Solve the inverse kinematics.** The model is fitted to the landmarks of the
   last few frames, and the newest pose is returned: the pelvis position and
   orientation, and 36 joint angles.

## Quick start

No cameras needed: this runs RT-COSMIK on a recording of the
[COMFI dataset](https://doi.org/10.5281/zenodo.17223909), someone welding with a
Franka robot, filmed by four cameras.

> [!NOTE]
> You need Linux, an NVIDIA GPU, [Docker](https://docs.docker.com/engine/install/)
> and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
> The Docker image holds everything else. To install without Docker, see
> [docs/installation.md](docs/installation.md).

**1. Get the code and start the container.**

```bash
# download this repository and enter its folder, then:
docker/run.sh
```

The first run builds the image, which can take around an hour: it compiles
CasADi, Pinocchio and acados. After that, `docker/run.sh` opens a shell in the container
within seconds, with your checkout at `/root/workspace/rt-cosmik`. VS Code users
can use **Dev Containers: Reopen in Container** instead.

**2. Download the models and generate the solver.** Once, inside the container:

```bash
# the pose estimator and the person detector
scripts/bash/fetch_models.sh
# the inverse kinematics solver
python3 scripts/python/core/run_ocp_codegen.py --backend acados --profile realtime
```

The first downloads the network weights and builds the TensorRT engines for
this GPU: the detector's, for each camera count and for tiled detection, and
NLF's. The second generates and compiles the solver, one per preset, in about
two minutes.

**3. Run the sample.**

```bash
python3 scripts/python/core/run_pipeline.py \
    --dataset /path/to/COMFI --participant 2112 --task RobotWelding
```

(It reads COMFI's `metadata/`, `cam_params/`, `videos/`, `robot/` and `mocap/`
folders for participant 2112. The 20 s sample that `scripts/bash/fetch_sample.sh`
downloads is not available in this anonymous copy.)

Open the URL it prints, <http://127.0.0.1:9090/?url=...>, to watch the
reconstruction: the body in 3D, in the room it was recorded in, with the
cameras and their images, the table, and the robot moving as it was recorded;
the joint angles and the REBA score plotted; a timeline to go back through the
run. Run from a terminal, the viewer stays open at the end until Enter. From
another computer, forward the two ports it prints over SSH:
`ssh -L 9090:localhost:9090 -L 9876:localhost:9876 <this computer>`. The results are written to
`output/2112/RobotWelding/4cam_mhe_acados/`.

**4. Compare with motion capture** (optional). COMFI includes the
marker-based reference of the same trial:

```bash
python3 scripts/python/eval/compare_to_mocap.py \
    --reference /path/to/COMFI/mocap/aligned/2112/RobotWelding \
    rt-cosmik=output/2112/RobotWelding/4cam_mhe_acados \
    --plots output/2112/eval
```

It prints the error of every joint angle and marker and draws them in
`output/2112/eval/`.

## What you get

| File | Contents |
|---|---|
| `joint_angles.csv` | One row per frame: pelvis position (m) and orientation (quaternion), then the 36 joint angles (rad), with names such as `Right_Knee_Flexion_Extension[rad]` |
| `markers.csv` | The fused 3D landmarks (m), in the world frame |
| `reba.csv` | One row per frame: the posture REBA score and its parts |
| `run_info.json` | Offline runs only: the configuration of the run and the person's calibrated model |
| `camera_<id>.mkv` | Live runs only: each camera's video, recorded as the camera streamed it |

The joint names, their order and the model are described in
[docs/outputs.md](docs/outputs.md).

## Use your own cameras

**What you need**

- **A computer** running Linux, with an NVIDIA GPU. 40 Hz with four cameras was
  measured with an RTX 4500 Ada and an Intel i9-14900K.
- **One to four USB webcams** streaming 1280×720 MJPEG at 40 fps. Other
  resolutions and rates work after setting `width`, `height` and `fs` in
  `settings.py`.
- **For calibration**, a printed checkerboard, and a wand (an ArUco marker on a
  stick) to set the world frame.

**1. Place the cameras.** Frame the whole working area in every view. Then
place them for what you measure (from the paper's evaluation; see
[the paper's evaluation](paper/README.md)):

- **Joint angles only**, for ergonomics: one camera is almost as accurate as four.
- **Positions in the room**, for distances to a robot: put cameras on opposite
  sides of the workspace. Two facing cameras come close to four, whereas two
  cameras side by side double the position error.

**2. Calibrate them.** Set the checkerboard and wand dimensions in
`settings.py`. Then, in the container:

```bash
# checkerboard: each camera, then the camera pairs
python3 scripts/python/calibration/calibrate_cameras.py --cameras 0 2 4 6
# wand: the world frame on the floor (add --robot to put it at the robot base)
python3 scripts/python/calibration/set_world_frame.py --cameras 0 2 4 6
```

The calibration is written to `config/cam_params/`, where RT-COSMIK reads it
(see [Your own cameras](docs/own-cameras.md)). Camera ids are the
`/dev/video<id>` numbers when you calibrate; the calibration records which USB
port each camera is on, so a recabled rig is recognised later.

**3. Say who is in front of the cameras.** Set `human_height` (m),
`human_weight` (kg) and `human_gender` (`'m'` or `'f'`) in `settings.py`.

**4. Run live.**

```bash
python3 scripts/python/core/run_pipeline.py --online --cameras 0 2 4 6
```

Stand still and fully in view for a second when it starts: the model is fitted
to the person on the first frame. The viewer is at the URL the session prints,
<http://127.0.0.1:9090/?url=...>: the cameras' images, the person once
calibrated, and the joint angles and REBA score, on a timeline. From another
computer, forward its two ports over SSH.

**5. Record.** Live runs record the videos and the results to
`output/<no_trial>/`. Name each recording with `no_trial` in `settings.py`.
The results are written from the start; with `record_on_start = False`, press
`s` in the terminal to start them and `q` to stop. The videos cover the whole
session either way.

To publish the results to other robot software, use the ROS 2 node in
[`ros2/rtcosmik_ros`](ros2/rtcosmik_ros), which runs this same pipeline.

## Configuration

All configuration lives in [`settings.py`](settings.py), which lists every
setting with what it does and its default: to change one, remove the `# ` in
front of its line and edit the value. Command-line arguments only say which data
to process. The settings you are most likely to change:

| Setting | Default | What it does |
|---|---|---|
| `preset` | `"standard"` | `"budget"` for a GPU or CPU that cannot keep up: twice the throughput, the same joint angles ([Throughput](docs/throughput.md#presets)). |
| `cameras` | `(0, 2, 4, 6)` | The calibrated cameras to use, by calibration id. The first with a world pose is the reference. |
| `human_height`, `human_weight`, `human_gender` | `1.80`, `70.0`, `'m'` | The person, for live runs. Offline runs read it from the dataset. |
| `no_trial` | `"test"` | Name of the live recording: `output/<no_trial>/`. |
| `SAVE_VID`, `SAVE_CSV`, `record_on_start` | `True`, `True`, `True` | What a live run records, and whether it starts at once. |
| `cutoff_freq` | `10` | Low-pass filter on the landmarks (Hz): lower is smoother, higher reacts faster. |
| `ik_type` | `"mhe"` | Moving-horizon inverse kinematics, or `"sbs"` to solve each frame on its own. |
| `mhe_backend`, `mhe_profile` | `"acados"`, `"realtime"` | Solver, and its speed/accuracy trade-off. Regenerate the solver after changing them. |
| `yolo_model` | `"yolov10n"` | Person detector. Run `fetch_models.sh` again after changing it. |

The solver has to be regenerated after a change to what it is built from (the
time step `fs`, the horizon `N`, the estimated landmarks): `run_ocp_codegen.py
--check` says whether it is up to date, and the pipeline refuses a stale one.

## Accuracy

RT-COSMIK is evaluated on [COMFI](https://doi.org/10.5281/zenodo.17223909), a
dataset of industrial tasks recorded with cameras and marker-based motion
capture at once. This release's defaults (the full model, four cameras), run on
36 COMFI trials of 6 participants, are off motion capture by 10.7° over the
joint angles, 26 mm at the pelvis and 56 mm over the markers, on average; their
posture REBA is within 0.71 points of motion capture's, at the same risk level
on 71 % of frames. Details in [docs/accuracy.md](docs/accuracy.md).

### Published evaluation (paper, 29-DoF model)

The paper evaluated an earlier configuration on 18 participants performing six
demanding industrial tasks (two of them with a collaborative robot), against
motion capture processed through the same model, with the thoracic and wrist joints
frozen (29 degrees of freedom). Its figures compare camera layouts and methods;
they do not validate this release's defaults. Its numbers are those of the paper,
and [`paper/`](paper/README.md) reproduces them.

## Documentation

The guides and how-tos (the RT-COSMIK book, built from `docs/`):

- [Quick start](docs/getting-started.md): the sample trial, from the install to the comparison with motion capture
- [Your own cameras](docs/own-cameras.md): placing, calibrating and running a rig
- [Installation](docs/installation.md): the Docker image, the VS Code dev container, a native install
- [Overview](docs/overview.md): how the pipeline works, and where each stage lives in the code
- [Configuration](docs/configuration.md): every setting of `settings.py`
- [Throughput](docs/throughput.md): what each front-end setting and preset costs, and which to choose
- [Outputs and the human model](docs/outputs.md): files, joint names, units and frames
- [Data format and camera conventions](docs/data-format.md): running on your own recordings
- [Recorded data and evaluation](docs/offline.md): batch processing and comparison with motion capture
- [Live capture](docs/live.md): cameras, recording, replays and timings
- [Inverse kinematics](docs/inverse-kinematics.md): solvers, profiles and code generation
- [Accuracy](docs/accuracy.md): this release against motion capture, and the paper's evaluation
- How-to: [use your own pose estimator](docs/howto/pose-estimator.md),
  [run the IK on your own markers](docs/howto/ik-from-markers.md),
  [publish to ROS 2](docs/howto/ros2.md)

## License

RT-COSMIK is released under the [BSD 2-Clause license](LICENSE).
