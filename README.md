<p align="center">
  <img src="docs/assets/logo.png" alt="COSMIK logo" width="150">
</p>

<h1 align="center">RT-COSMIK</h1>

<p align="center">
  <b>Real-time, markerless, whole-body biomechanics from ordinary cameras.</b><br>
  Joint angles of an anatomical human model, from one to four webcams, at 40&nbsp;Hz.
</p>

<p align="center">
  <a href="https://gepetto.github.io/rt-cosmik/"><img src="https://img.shields.io/badge/docs-book-D53920" alt="Documentation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-BSD--2--Clause-D53920" alt="License: BSD-2-Clause"></a>
  <img src="https://img.shields.io/badge/python-3.12-D53920" alt="Python 3.12">
  <img src="https://img.shields.io/badge/ROS%202-Jazzy-D53920" alt="ROS 2 Jazzy">
  <img src="https://img.shields.io/badge/runs%20on-Linux%20%2B%20NVIDIA%20GPU-D53920" alt="Runs on Linux with an NVIDIA GPU">
  <a href="https://doi.org/10.5281/zenodo.17223909"><img src="https://img.shields.io/badge/evaluated%20on-COMFI-D53920" alt="Evaluated on the COMFI dataset"></a>
</p>

<p align="center">
  <a href="https://cosmik-gepetto.github.io/">Project page</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#use-your-own-cameras">Your own cameras</a> ·
  <a href="#accuracy">Accuracy</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="#citing-rt-cosmik">Cite</a>
</p>

<p align="center">
  <img src="docs/assets/hero.gif" width="100%" alt="Left: a webcam's view of a person raising their arms, counting on their fingers and working with a screwdriver, with RT-COSMIK's estimated body and hand model drawn over them. Right: the same model in 3D, seen from the side.">
</p>

RT-COSMIK estimates the joint angles and the global pose of a whole-body
biomechanical model, down to the fingers, from synchronized RGB cameras, live,
at the camera rate. It was built for the workplace: continuous ergonomic
monitoring of operators, and human–robot collaboration, where the robot needs to
know where the operator's body is.

- **Real time.** 40 Hz on a single workstation, from the images of 720p webcams to
  joint angles: with two of them, hands included, or with four for the body alone.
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
- **The hands too, as an option.** 20 more joint angles a hand, from the same cameras
  or with one more webcam worn by the person ([Hands and fingers](#hands-and-fingers)).
- **Works with your robot.** Cameras are calibrated in the robot's frame, and a
  ROS 2 node publishes joint states, markers and collision capsules.
- **Open to other pose estimators.** Any network that returns 3D or 2D body
  landmarks per view can replace the default one, including slower foundation
  models for offline processing.

RT-COSMIK is developed in collaboration between [LAAS-CNRS](https://www.laas.fr) and [NUS](https://www.nus.edu.sg) and builds on
[Pinocchio](https://github.com/stack-of-tasks/pinocchio),
[CasADi](https://web.casadi.org), [acados](https://github.com/acados/acados) and
[fatrop](https://github.com/meco-group/fatrop), with
[NLF](https://github.com/isarandi/nlf) as its default pose estimator.

## How it works

<p align="center">
  <img src="docs/assets/pipeline.jpg" width="100%" alt="The RT-COSMIK pipeline: synchronized camera images, 3D landmarks estimated in each view, landmarks fused over a sliding window, and the biomechanical model fitted to them.">
</p>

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

With the hands on, [FAH](https://github.com/noahcao/FAH) also finds each hand's 21
joints in every view, and the fingers are fitted with the body: 20 more joint angles a
hand.

## Quick start

No cameras needed: this runs RT-COSMIK on a 20-second recording from the
[COMFI dataset](https://doi.org/10.5281/zenodo.17223909), someone welding with a
Franka robot, filmed by four cameras.

> [!NOTE]
> You need Linux, an NVIDIA GPU, [Docker](https://docs.docker.com/engine/install/)
> and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
> The Docker image holds everything else. To install without Docker, see
> [docs/installation.md](docs/installation.md).

**1. Get the code and start the container.**

```bash
git clone https://github.com/Gepetto/rt-cosmik.git
cd rt-cosmik
docker/run.sh
```

The first run builds the image, which can take around an hour: it compiles
CasADi, Pinocchio and acados. After that, `docker/run.sh` opens a shell in the container
within seconds, with your checkout at `/root/workspace/rt-cosmik`. VS Code users
can use **Dev Containers: Reopen in Container** instead.

**2. Download the models and generate the solver.** Once, inside the container:

```bash
./rtcosmik setup
```

It prepares what [`settings.py`](settings.py) selects, here the defaults. It
downloads the network weights and builds the TensorRT engines for
this GPU: the detector's, for each camera count and for tiled detection, and
NLF's. For the hands it downloads FAH, whose weights are for non-commercial use only,
and the sample, and builds FAH's engines, in a few minutes (`hand_estimator = None` in
`settings.py` skips them). It then generates and compiles the inverse kinematics solver. Run it again after changing `settings.py`: what is
ready is kept.

**3. Run the sample.**

```bash
./rtcosmik sample
./rtcosmik offline \
    --dataset data/comfi_sample --participant 2112 --task RobotWelding
```

Open the URL it prints, <http://127.0.0.1:8080>, to watch the
reconstruction: the body in 3D, in the room it was recorded in, with the
cameras and their images, the table, and the robot moving as it was recorded;
the joint angles and the REBA score plotted; a slider and a play button to go
back through the run. Run from a terminal, the viewer stays open at the end
until Enter. From another computer, forward its port over SSH:
`ssh -L 8080:127.0.0.1:8080 <this computer>`. The results are written to
`output/2112/RobotWelding/4cam_mhe_acados/`.

**4. Compare with motion capture** (optional). The sample includes the
marker-based reference of the same trial:

```bash
./rtcosmik compare \
    --reference data/comfi_sample/mocap/aligned/2112/RobotWelding \
    rt-cosmik=output/2112/RobotWelding/4cam_mhe_acados \
    --plots output/2112/eval
```

It prints the error of every joint angle and marker (about 9° and 43 mm on
average on this trial) and draws them in `output/2112/eval/`.

## What you get

| File | Contents |
|---|---|
| `joint_angles.csv` | One row per frame: pelvis position (m) and orientation (quaternion), then the 36 joint angles (rad), with names such as `Right_Knee_Flexion_Extension[rad]`; with hands, 40 finger angles more |
| `markers.csv` | The fused 3D landmarks (m), in the world frame; with hands, each hand's 21 joints too |
| `reba.csv` | One row per frame: the posture REBA score and its parts |
| `run_info.json` | Offline runs only: the configuration of the run and the person's calibrated model |
| `camera_<id>.mkv` | Live runs only: each camera's video, recorded as the camera streamed it |

The joint names, their order and the model are described in
[docs/outputs.md](docs/outputs.md).

## Use your own cameras

**What you need**

- **A computer** running Linux, with an NVIDIA GPU. 40 Hz with two cameras, or four
  without the hands, was measured with an RTX 4500 Ada and an Intel i9-14900K.
- **One to four USB webcams** streaming 1280×720 MJPEG at 40 fps. Other
  resolutions and rates work after setting `width`, `height` and `fs` in
  `settings.py`.
- **For calibration**, a printed checkerboard, and a wand (an ArUco marker on a
  stick) to set the world frame.

**1. Place the cameras.** Frame the whole working area in every view. Then
place them for what you measure (from the paper's evaluation; see
[Published evaluation](#published-evaluation-paper-29-dof-model)):

- **Joint angles only**, for ergonomics: one camera is almost as accurate as four.
- **Positions in the room**, for distances to a robot: put cameras on opposite
  sides of the workspace. Two facing cameras come close to four, whereas two
  cameras side by side double the position error.

**2. Calibrate them.** [Calibration](docs/calibration.md) has the checkerboard
and the wand to print, and shows how to use them. In `settings.py`, set their dimensions, and
`cameras` to your cameras' ids: the `/dev/video<id>` numbers, for instance
`(0, 2)`. Then, in the container:

```bash
# checkerboard: each camera, then the camera pairs
./rtcosmik calibrate cameras
# wand: the world frame on the floor (add --robot to put it at the robot base)
./rtcosmik calibrate world
```

The calibration is written to `config/cam_params/`, where RT-COSMIK reads it
(see [Your own cameras](docs/own-cameras.md)). It records which USB port each
camera is on, so a recabled rig is recognised later.

**3. Say who is in front of the cameras.** Set `human_height` (m),
`human_weight` (kg) and `human_gender` (`'m'` or `'f'`) in `settings.py`.

**4. Run live.**

```bash
./rtcosmik live
```

Stand still and fully in view for a second when it starts: the model is fitted
to the person on the first frame. The viewer is at the URL the session prints,
<http://127.0.0.1:8080>: the person, in real time, with the cameras' images and
the REBA score. From another computer, forward its port over SSH:
`ssh -L 8080:127.0.0.1:8080 <this computer>`.

**5. Record.** Live runs record the videos and the results to
`output/<no_trial>/`. Name each recording with `no_trial` in `settings.py`.
The results are written from the start; with `record_on_start = False`, press
`s` in the terminal to start them and `q` to stop. The videos cover the whole
session either way.

None of this uses ROS. To publish the results to other robot software, run
`./rtcosmik live --ros` instead: this same pipeline, in the ROS 2 node of
[`ros2/rtcosmik_ros`](ros2/rtcosmik_ros).
[Ways to run RT-COSMIK](docs/running.md) compares the two.

## Hands and fingers

<p align="center">
  <img src="docs/assets/hands/hands.gif" width="100%" alt="Left: the image of a webcam worn on the chest, two hands bringing the thumb to one finger after another. Right: RT-COSMIK's model seen from the same place, its thumbs meeting the same fingers.">
</p>
<p align="center"><sub>
One fixed webcam and one worn on the chest; a recording, replayed at real speed. Left, the
worn camera's image. Right, the model from the same place, the joints seen in blue.
</sub></p>

RT-COSMIK can fit the fingers with the body, 20 joint angles a hand, from the fixed
cameras alone or with one more webcam worn on the head or the chest. On by default; to
go without, set `hand_estimator = None`.
[Hands and fingers](docs/hands.md) shows what to expect. For
research and non-commercial use only: FAH's weights come under
[their own licence](docs/installation.md#fah-hands).

## Configuration

All configuration lives in [`settings.py`](settings.py), which lists every
setting with what it does and its default: to change one, remove the `# ` in
front of its line and edit the value, then run `./rtcosmik setup`, which prepares
what the settings need. Command-line arguments only say which data
to process. The settings you are most likely to change:

| Setting | Default | Values | What it does |
|---|---|---|---|
| `preset` | `"budget"` | `"budget"`, `"standard"` | `"budget"` keeps up with the hands; `"standard"` has less jitter at half the throughput, for runs without them ([Throughput](docs/throughput.md#presets)). |
| `cameras` | `(0, 2, 4, 6)` | Ids of calibrated cameras: `(0,)`, `(0, 2)`, ... | The calibrated cameras to use, by calibration id. The first with a world pose is the reference. |
| `human_height`, `human_weight`, `human_gender` | `1.80`, `70.0`, `'m'` | 0.5 to 2.5 m; kg; `'m'` or `'f'` | The person, for live runs. Offline runs read it from the dataset. |
| `no_trial` | `"test"` | A folder name | Name of the live recording: `output/<no_trial>/`. |
| `SAVE_VID`, `SAVE_CSV`, `record_on_start` | `True`, `True`, `True` | `True`, `False` | What a live run records, and whether it starts at once. |
| `filter_type` | `"one_euro"` | `"one_euro"`, `"lowpass"` | The landmarks' filter: One-Euro, 1 Hz at rest and faster with speed; or `"lowpass"`, a 10 Hz Butterworth (`cutoff_freq`). |
| `ik_type` | `"mhe"` | `"mhe"`, `"sbs"` | Moving-horizon inverse kinematics, or `"sbs"` to solve each frame on its own. |
| `mhe_backend`, `mhe_profile` | `"acados"`, `"realtime"` | `"acados"`, `"fatrop"`; `"realtime"`, `"accurate"` | Solver, and its speed/accuracy trade-off. Run `./rtcosmik setup` after changing them. |
| `hand_estimator` | `"fah"` | `"fah"`, `None` | The fingers, with FAH ([Hands and fingers](docs/hands.md)), for non-commercial use only; `None` goes without. Run `./rtcosmik setup` after changing it. |
| `yolo_model` | `"yolov10n"` | `"yolov10n"`, `"yolo11n"`, `"yolo26n"` | Person detector. Run `./rtcosmik setup` after changing it. |

The solver has to be regenerated after a change to what it is built from (the
time step `fs`, the horizon `N`, the estimated landmarks): `./rtcosmik setup`
does it when needed, and the pipeline refuses a stale one.

## Accuracy

RT-COSMIK is evaluated on [COMFI](https://doi.org/10.5281/zenodo.17223909), a
dataset of industrial tasks recorded with cameras and marker-based motion
capture at once. This release's defaults (the full model, four cameras), run on
36 COMFI trials of 6 participants, are off motion capture by 10.2° over the
joint angles, 27 mm at the pelvis and 58 mm over the markers, on average; their
posture REBA is within 0.76 points of motion capture's, at the same risk level
on 70 % of frames. Details in [docs/accuracy.md](docs/accuracy.md).

### Published evaluation (paper, 29-DoF model)

The paper evaluated an earlier configuration on 18 participants performing six
demanding industrial tasks (two of them with a collaborative robot), against
motion capture processed through the same model. These figures compare camera
layouts and methods; they do not validate this release's defaults.

<p align="center">
  <img src="docs/assets/tasks.jpg" width="100%" alt="The six tasks of the evaluation. Top: RT-COSMIK's estimate drawn over a camera image. Bottom: the same instant in 3D, with the motion capture reference in black, RT-COSMIK in green, and a 2D-keypoint baseline in yellow.">
</p>
<p align="center"><sub>
Top: RT-COSMIK's estimate (NLF-3D) drawn over one camera image. Bottom: the same
instant in 3D, with the motion capture reference in black and a 2D-keypoint
baseline (RTMPose+LSTM) in yellow.
</sub></p>

| Cameras | Joint angles (RMSE) | Position (marker error) | Hand–robot distance (RMSE) | Processing rate |
|---|---|---|---|---|
| 4 | **9.7°** | **53 mm** | **24 mm** | 43 Hz |
| 2, facing each other | 10.0° | 61 mm | 32 mm | 58 Hz |
| 2, side by side | 10.0° | 111 mm | 43 mm | 58 Hz |
| 1 | 10.5° | 124 mm | 58 mm | 73 Hz |

Means across participants, whole body, on an RTX 4500 Ada GPU and an Intel
i9-14900K. On the same data, a 2D-keypoint baseline (RTMPose with OpenCap's
marker augmenter) reached 13.1° with four cameras. Errors are lowest on the
trunk and legs (3 to 4° for lumbar and knee flexion) and highest on elbow
pronation–supination and ankle inversion–eversion. The evaluation's model had
the thoracic and wrist joints frozen (29 degrees of freedom), with a 7-frame
horizon and a 5 Hz filter (the defaults are the full model, 2 frames and
the One-Euro filter); details are in the paper.

## Related repositories

| Repository | What it is for |
|---|---|
| [COMFI](https://doi.org/10.5281/zenodo.17223909) | Multimodal industrial dataset used for the evaluation: videos, motion capture, robot states, forces |
| [comfi-examples](https://github.com/Gepetto/comfi-examples) | Scripts to download and visualize COMFI |

## Documentation

The [RT-COSMIK book](https://gepetto.github.io/rt-cosmik/) gathers the guides,
how-tos and the API reference generated from the code. Its pages can also be
read here:

- [Changelog](CHANGELOG.md): what changed in each version, and what to do when upgrading
- [Quick start](docs/getting-started.md): the sample trial, from the install to the comparison with motion capture
- [Your own cameras](docs/own-cameras.md): placing, calibrating and running a rig
- [Installation](docs/installation.md): the Docker image, the VS Code dev container, a native install
- [Overview](docs/overview.md): how the pipeline works, and where each stage lives in the code
- [Ways to run RT-COSMIK](docs/running.md): recorded or live, in the browser or on ROS 2
- [Configuration](docs/configuration.md): every setting of `settings.py`
- [Throughput](docs/throughput.md): what each front-end setting and preset costs, and which to choose
- [Outputs and the human model](docs/outputs.md): files, joint names, units and frames
- [Data format and camera conventions](docs/data-format.md): running on your own recordings
- [Recorded data and evaluation](docs/offline.md): batch processing and comparison with motion capture
- [Live capture](docs/live.md): cameras, recording, replays and timings
- [Hands and fingers](docs/hands.md): turning them on, a worn camera, what to expect
- [Inverse kinematics](docs/inverse-kinematics.md): solvers, profiles and code generation
- [Accuracy](docs/accuracy.md): this release against motion capture, and the paper's evaluation
- How-to: [use your own pose estimator](docs/howto/pose-estimator.md),
  [run the IK on your own markers](docs/howto/ik-from-markers.md),
  [publish to ROS 2](docs/howto/ros2.md)

## Citing RT-COSMIK

If you use RT-COSMIK in your work, please cite:

> Maxime Sabbah\*, Kahina Chalabi\*, Mohamed Adjel, Mathilde Lalanne, Leslie
> Zhuye Lu, Harold Soh, Guilhem Saurel, Bruno Watier and Vincent Bonnet,
> "RT-COSMIK: a Real-Time low-Cost and Open-Source toolbox for Markerless Inverse
> Kinematics," *IEEE Transactions on Industrial Informatics*, under review.
>
> <sub>\*Equal contribution.</sub>

```bibtex
@article{rtcosmik2026,
  title   = {{RT-COSMIK}: a Real-Time low-Cost and Open-Source toolbox for Markerless Inverse Kinematics},
  author  = {Sabbah, Maxime and Chalabi, Kahina and Adjel, Mohamed and Lalanne, Mathilde and
             Lu, Leslie Zhuye and Soh, Harold and Saurel, Guilhem and Watier, Bruno and
             Bonnet, Vincent},
  journal = {IEEE Transactions on Industrial Informatics},
  year    = {2026},
  note    = {Under review}
}
```

If you use the sample data or COMFI, please also cite:

```bibtex
@article{chalabi2026comfi,
  title   = {{COMFI}: A multimodal industrial human motion dataset for markerless motion capture and collaborative robotics},
  author  = {Chalabi, K. and others},
  journal = {The International Journal of Robotics Research},
  year    = {2026},
  doi     = {10.1177/02783649261468361}
}
```

## Acknowledgments

This work was supported by the French ANR-23-CE33-0010 HERCULES project. We
thank Dr Ajay Sathya (Inria Willow) and Dr Lander Vanroye (KU Leuven) for their
help on the CasADi and fatrop integrations, and Dr István Sárándi (Real Virtual
Humans) for his insights on integrating NLF.

## License

RT-COSMIK is released under the [BSD 2-Clause license](LICENSE). The finger
estimation, on by default, relies on
[FAH](https://github.com/noahcao/FAH), whose weights are for research and
[non-commercial use only](docs/installation.md#fah-hands): for any other use, set
`hand_estimator = None` before `./rtcosmik setup`, and nothing of FAH is downloaded.
Questions, bug
reports and contributions are welcome through
[GitHub issues](https://github.com/Gepetto/rt-cosmik/issues).
