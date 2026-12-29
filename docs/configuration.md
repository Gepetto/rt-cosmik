# Configuration

All configuration lives in [`settings.py`](https://github.com/Gepetto/rt-cosmik/blob/main/settings.py),
at the root of the repository. It lists every setting with what it does and its
default, as a commented line. To change one, remove the `# ` in front of it and
edit the value:

```python
class Settings(DefaultSettings):
    ...
    # The cameras to use, by calibration id (camera_<id>: the /dev/video number
    # each was calibrated as, found again by USB port), in order; ...
    cameras = (0, 2)
```

Then run `./rtcosmik setup`: it prepares the models and the solver the settings
select, and keeps what is ready. Every command reads this file.

The lines left commented keep their default. The defaults are in effect from
`rtcosmik.config_loader.DefaultSettings`; the tests check that `settings.py` and
the tables below show them. Command-line arguments only say which data to
process: which trial, which calibration, which cameras. Another settings file,
written the same way, can be used for a run by pointing `RTCOSMIK_SETTINGS_PATH`
at it.

At startup, RT-COSMIK prints which settings file it loaded and every setting
that differs from its default:

```
RT-COSMIK settings from /home/me/rt-cosmik/settings.py: the defaults, except:
  cameras = (0, 2) (default (0, 2, 4, 6))
```

A settings file that cannot be loaded stops RT-COSMIK at startup with the cause:
a `RTCOSMIK_SETTINGS_PATH` that names no file, an error in the file, no
`Settings` class, or a `Settings()` that raises. It is never replaced by
defaults. Only when there is no settings file at all, as when the package is
used outside a checkout, does RT-COSMIK log a warning and use the defaults.

The settings are also checked as they load: an unknown setting (a misspelled
name), a value outside those listed below or that no run can use (a height in
centimetres, a camera listed twice, a negative rate), a `dt` that is not
`1 / fs`, or landmark lists that disagree (`nlf_indices`, `marker_names` and
`keys_to_track_list`) stop RT-COSMIK at startup, listing every problem.

Settings marked *computed* (`None` in `settings.py`) are derived from the others
when the settings are loaded, and follow them: with `yolo_model = "yolo11n"`,
`yolo_path` names that detector's engine. A line can set a computed path too,
such as `cam_calib_path = "/data/rig/calibration"`.

## Preset

| Setting | Default | Meaning |
|---|---|---|
| `preset` | `"standard"` | Settings chosen together for a machine: `"standard"`, the defaults; or `"budget"`, the fastest, which sets `detection_trigger = "when_lost"`, `N = 2` and, for the hands, `hand_boxes = "body"`. A line of `settings.py` still wins over the preset; the startup message says what the preset set. Measured cost of each: [Throughput](throughput.md#presets). |

## Cameras

| Setting | Default | Meaning |
|---|---|---|
| `cameras` | `(0, 2, 4, 6)` | Calibrated cameras to use, by calibration id, in order; the first with a world pose is the reference. `--cameras` overrides it. |
| `worn_camera` | `None` | A camera the person wears on the head, by its calibration id, beside `cameras`: one more view of the hands, in live runs ([A worn camera](live.md#a-worn-camera)). Needs `hand_estimator`. |
| `fs` | `40` | Camera frame rate (Hz). The acados solver bakes its time step from it: regenerate it after a change. |
| `width`, `height` | `1280`, `720` | Image size the cameras stream. The cameras are calibrated at this size: a run refuses a calibration made at another one. |
| `fourcc` | `"MJPG"` | Camera stream format: `"MJPG"`, or raw `"YUYV"`. |
| `cam_calib_path` | *computed*: `config/cam_params` | Calibration of live runs. `--cam-params` overrides it. |

## Calibration

Dimensions of the hardware used by the
[calibration scripts](calibration.md), which has both to print.

| Setting | Default | Meaning |
|---|---|---|
| `checkerboard_rows`, `checkerboard_columns` | `6`, `7` | Inner corners of the checkerboard: squares minus one, each way; at least 3. |
| `checkerboard_square_size` | `0.108` | Side of a square, in metres (under 1). |
| `wand_marker_size` | `0.176` | Side of the wand's ArUco marker, from the 4x4 dictionary, in metres (under 1). |
| `wand_tip_offset` | `(0.0, 0.271, 0.0)` | Wand tip in the marker's frame, in metres (under 2 m away): x to the marker's right, y up, z out of it. |
| `wand_marker_id` | `20` | The id of the wand's marker in the 4x4 dictionary, 0 to 49; any other marker in view is ignored. `None`: the wand is the only 4x4 marker in view, whatever its id, and while several are, none is taken for it (`set_world_frame.py` names their ids). |

## Person

| Setting | Default | Meaning |
|---|---|---|
| `human_height` | `1.80` | Height (m) of the person in front of the cameras, for live runs. |
| `human_weight` | `70.0` | Mass (kg). |
| `human_gender` | `'m'` | `'m'` or `'f'`: selects the anthropometric tables used to scale the model. |

Offline runs of a dataset read the person from the dataset's metadata instead
(see [Data format](data-format.md)).

## Recording

| Setting | Default | Meaning |
|---|---|---|
| `no_trial` | `"test"` | Name of the live recording: results go to `output/<no_trial>/`. |
| `SAVE_CSV` | `True` | Live runs save the landmarks, the joint angles and the posture REBA. |
| `SAVE_VID` | `True` | Live runs save each camera's video, as the camera streamed it. |
| `record_on_start` | `True` | Write the CSV files from the start; otherwise `s` starts and `q` stops them ([with ROS](running.md#what-differs-between-the-two-live-runs), a service). The videos cover the whole session. |
| `output_dir` | *computed*: `output` | Where every run's results go. |
| `SAVE_DIR` | *computed*: `output_dir/<no_trial>` | The live recording's folder. |

## Pose estimation

What the NLF backend, the detection mode and the detection trigger cost and
save per frame: [Throughput](throughput.md).

| Setting | Default | Meaning |
|---|---|---|
| `yolo_model` | `"yolov10n"` | Person detector. Run `./rtcosmik setup` after changing it. |
| `yolo_conf` | `0.2` | Minimum detection confidence. |
| `yolo_imgsz` | `640` | Detector input size (pixels), a multiple of 32. The detector engines are built at this size: run `./rtcosmik setup` after changing it. |
| `detection_mode` | `"tiled"` | How the detector sees the views: `"tiled"`, all the views shrunk into one image, in one call; or `"per_view"`, one image per view. Tiled detection applies to 2 to 4 cameras; 1, 5 or 6 are detected per view, which the log says at startup. |
| `yolo_tiled_imgsz` | `(736, 1280)` | (height, width) of the tiled detector image, multiples of 32. Up to four 1280 x 720 views, 736 x 1280 keeps each at the scale per-view detection gives it. Run `./rtcosmik setup` after changing it. |
| `detection_trigger` | `"every_frame"` | When the detector runs: `"every_frame"`; or `"when_lost"`, on the first frame and when a view loses the person. In between, each view's box follows NLF's keypoints of the previous frame, enlarged to the size the detector's boxes have (a relation fitted on COMFI), so most frames skip the detector. When a view loses the person (its box leaves the image, or NLF's uncertainty says the box holds nobody, a view then reported as `none` with either trigger), the detector runs on the next frames until it finds the person again. InstantHMR (`pose_estimator`) cannot tell when a view loses the person: with it the detector runs on every frame, and the startup message says so. |
| `nlf_indices` | 43 vertex indices | Points of the SMPL-X template NLF is queried at, one per landmark of `marker_names`. |
| `nlf_backend` | `"tensorrt"` | How NLF runs: `"tensorrt"`, its crop network as a TensorRT engine at `nlf_engine_path`, which `fetch_models.sh` builds for this GPU ([installation](installation.md#nlf-engine)); or `"torchscript"`, the released model, the reference. The TensorRT backend takes at most 8 cameras. |
| `nlf_path`, `cano_path`, `yolo_path` | *computed* | Model files under `weights/`. |
| `nlf_engine_path` | *computed* | The NLF engine: `nlf_path` with the extension `.engine`. |
| `device` | *computed* | `"cuda:0"` when a GPU is available, else `"cpu"`. |
| `pose_estimator` | `"nlf"` | What estimates the landmarks in each view, after the same detection: `"nlf"`; or `"instanthmr"`, [InstantHMR](https://github.com/Naturalpad-studio/InstantHMR), whose files `scripts/bash/fetch_instanthmr.sh` downloads ([installation](installation.md#instanthmr)). InstantHMR gives no uncertainties, so the views are averaged, a view holding nobody is not dropped, and the detector runs on every frame whatever `detection_trigger` asks. The live pipeline, offline runs and the ROS 2 node all follow it; placing the cameras from a walking person uses NLF. |
| `instanthmr_model` | `"medium-commercial"` | InstantHMR's model: `"medium-commercial"`; or `"medium"`, for non-commercial use only. |
| `instanthmr_dir` | *computed*: `weights/instanthmr` | InstantHMR's files. |
| `hand_estimator` | `None` | The hands ([on video, with what it does badly](hands.md)): `None`, no hands; or `"fah"`, each hand's 21 joints from [FAH](https://github.com/noahcao/FAH) (FAH-S, on TensorRT engines built for this GPU, about 5 ms an image), in the cameras the person was fused from. They are written after the landmarks in `markers.csv` ([Outputs](outputs.md#markerscsv)), and the inverse kinematics fits each hand's fingers with the body: 20 more angles a hand in `joint_angles.csv` ([Outputs](outputs.md#joint_anglescsv)), the fingers drawn in the viewer. The body's landmarks are moved onto the hands that two or more cameras see, and its wrist and forearm angles are fitted to the hands too ([Inverse kinematics](inverse-kinematics.md#hands)). The hands need their own generated solver (`run_ocp_codegen.py` makes it when `hand_estimator` is set), and a long horizon is not advised: with hands the IK takes about 38 ms a frame at `N = 10`, 4 ms at 2 (the `"budget"` preset). FAH's weights are for non-commercial research only. |
| `fah_dir` | *computed*: `weights/fah` | FAH's files, from `scripts/bash/fetch_fah.sh` ([installation](installation.md#fah-hands)): `weights/`, with its TensorRT engines in `weights/trt/`, and `sam-3d-body-dinov3/`. |
| `hand_boxes` | `"detector"` | Where FAH looks for the hands: `"detector"`, with its hand detector on each image; or `"body"` (the `"budget"` preset), in a box at the end of each forearm, by FAH's own rule from a body (a square 0.75 forearm wide, centred 0.35 forearm beyond the wrist), without the detector. The hand step then takes about half the time, and the cameras that see a hand agree on it slightly less ([Throughput](throughput.md#presets)). FAH finds a hand in any box it is given, so a view where NLF is unsure of a hand (hidden, out of the image) is not given its forearm. InstantHMR gives no uncertainty: with it FAH uses its detector whatever `hand_boxes` asks, and the startup message says so. |

## Fusion

| Setting | Default | Meaning |
|---|---|---|
| `fusion` | `"invvar"` | How the views' 3D landmarks are combined: `"invvar"` weights each view's landmark by NLF's inverse variance; `"mean"` is their unweighted mean; `"median"` their unweighted median per axis, which resists one outlying view out of three or more. Any other value stops the pipeline at startup. |

## Filtering

| Setting | Default | Meaning |
|---|---|---|
| `order` | `4` | Order of the Butterworth filter (`filter_type = "lowpass"`). |
| `cutoff_freq` | `10` | Cutoff frequency (Hz) of the Butterworth filter: lower is smoother, higher reacts faster. |
| `filter_type` | `"one_euro"` | `"one_euro"`: the One-Euro filter; `"lowpass"`: the Butterworth filter of `order` and `cutoff_freq`, which the One-Euro filter ignores. |
| `one_euro_min_cutoff` | `1.0` | One-Euro cutoff (Hz) at rest; must be positive. |
| `one_euro_beta` | `5.0` | How fast the One-Euro cutoff rises with speed (Hz per m/s); zero or positive. |

The One-Euro filter (Casiez et al., CHI 2012) low-passes each coordinate at a
cutoff that rises with its speed, `one_euro_min_cutoff + one_euro_beta × |speed|`:
a still body is smoothed hard, a fast one followed with little lag. With
`one_euro_beta = 0` it is a first-order low-pass at `one_euro_min_cutoff`. To
tune it, start with `one_euro_beta = 0` and lower `one_euro_min_cutoff` until a
still person stops jittering, then raise `one_euro_beta` until fast movements
stop lagging.

The default, 1 Hz and beta 5, replaced the Butterworth at 10 Hz. On the 36
COMFI trials of [Accuracy](accuracy.md) it gave the same joint angles against
motion capture (10.7° RMSE either way), 42 % less jitter from frame to frame,
and the same alignment in time to the motion capture. Behind the fused
landmarks it lags about 15 ms, the Butterworth about 35 ms. With
`one_euro_beta = 0` instead, the person lagged three frames more. The hands
(`hand_estimator`) take the same filter as the body; with the One-Euro filter,
all of a hand's joints get the cutoff of the fastest, with twice `one_euro_beta`,
since fingers move fast over short distances.

Both filters step once per camera frame, at `fs`. When a live run falls behind
the cameras and processes only one frame in two or three, they still step
through the frames it missed, taking each one on the straight line between the
frames around it. Their cutoff and lag stay as set: the 10 Hz Butterworth lags
about 33 ms at 16 Hz as at 40 Hz, where stepping only on the processed frames
lagged 80 ms. Motion faster than half the processed rate (8 Hz at 16 Hz) is
lost when the frames are skipped, whichever filter runs.

## Inverse kinematics

| Setting | Default | Meaning |
|---|---|---|
| `ik_type` | `"mhe"` | `"mhe"`: moving-horizon estimation; `"sbs"`: one frame at a time. See [Inverse kinematics](inverse-kinematics.md). |
| `mhe_backend` | `"acados"` | Solver of the moving-horizon problem: `"acados"` or `"fatrop"`. |
| `mhe_profile` | `"realtime"` | Speed/accuracy trade-off: `"realtime"` or `"accurate"`. |
| `N` | `10` | Horizon: number of frames the moving-horizon problem fits at once (2 with the `"budget"` preset). |
| `cost_weights` | `[1, 1e-3, 1e-5]` | Weights of the landmark, state and acceleration costs. |
| `ik_code` | `"c"` | fatrop only: `"c"` loads the generated, compiled solver; `"python"` runs the CasADi function directly. |
| `shoulder_reseed` | `True` | Move a shoulder pinned on a joint limit to its equivalent angle triple. See [Inverse kinematics](inverse-kinematics.md#shoulder-branch). |
| `locked_joints` | `[]` | Joints held at zero, for a marker set that cannot observe them. Names from `rtcosmik.config_loader.MODEL_JOINTS`. See [Inverse kinematics](inverse-kinematics.md#locking-joints). |
| `restart_residual` | `0.020` | After a gap, restart the inverse kinematics when stepping on misses the tracked landmarks by more than this root-mean-square distance (m); `None` never restarts. See [Inverse kinematics](inverse-kinematics.md#recovery-after-a-gap). |
| `restart_interval` | `1.0` | Minimum time (s) between two such restarts. |
| `acados_export_dir` | `None` | Where generated solvers are kept; `None` means `ocp/` in the repository. `RTCOSMIK_OCP_DIR` overrides both. |
| `acados_source_dir` | `None` | acados installation; `None` reads `ACADOS_SOURCE_DIR`. |

The solver must be regenerated after a change to what it is built from: `fs`,
`N` or the `preset` that sets it, the profile, the estimated landmarks
(`marker_names`), or `hand_estimator`, whose hands have a solver of their own.
`./rtcosmik setup` does it when needed, and the pipeline refuses a stale one.

## Landmarks and outputs

| Setting | Meaning |
|---|---|
| `marker_names` | The 43 landmarks, in the order the pose estimator returns them. |
| `keys_to_track_list` | The landmarks the inverse kinematics fits; all of them by default. A subset needs no regeneration: see [Tracking fewer landmarks](inverse-kinematics.md#tracking-fewer-landmarks), with examples. |
| `joint_angles_names` | Column names of `joint_angles.csv`, in the order of the model's configuration. |

## Viewer

| Setting | Default | Meaning |
|---|---|---|
| `viewer_scene` | `True` | Offline replays of a dataset trial draw the room around the body: floor, cameras, and for COMFI's robot tasks the table and the robot in its recorded state. |
