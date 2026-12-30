# Overview

RT-COSMIK turns synchronized camera images into the motion of a biomechanical
model. For every frame, it returns the configuration of a whole-body human
model: the position and orientation of the pelvis in the world, and 36 joint
angles defined as the International Society of Biomechanics recommends. It also
returns the 43 3D landmarks the model was fitted to. Both are produced at the
camera rate, 40 Hz on one workstation with two 720p webcams, or four without the
hands ([Throughput](throughput.md)).

It can follow the fingers too: with `hand_estimator = "fah"`, each hand's 21 joints
are estimated in the same images and fitted with the body, 20 more joint angles a
hand. A webcam worn by the person can join the fixed ones, to see the hands from close
by. The hands are on by default, and for research and non-commercial use only:
[Hands and fingers](hands.md) shows them on video.

![The RT-COSMIK pipeline: synchronized camera images, 3D landmarks estimated in each view, landmarks fused over a sliding window, and the biomechanical model fitted to them.](assets/pipeline.jpg)

## The pipeline

| Stage | The body | With the hands |
|---|---|---|
| 1. In each view | YOLO finds the person, NLF gives 43 landmarks | FAH gives each hand's 21 joints |
| 2. Across the views | The landmarks are fused | Each hand is fused and placed, and the body moved onto its hands |
| 3. Filtering | One-Euro filter | The same, one cutoff for a whole hand |
| 4. Once | The model is fitted to the person | The hands are sized from the person's height and sex |
| 5. Inverse kinematics | 36 joint angles | 76 joint angles, 40 of them the fingers' |

### 1. Landmarks in each view

A person detector (YOLO, as a TensorRT engine) finds the operator in every image,
in one image holding all the views shrunk, with 2 to 4 cameras, or else in one
batch over all cameras (`detection_mode`), and keeps tracking the same person in
each view from frame to frame. With `detection_trigger = "when_lost"` it runs only on the first frame
and when a view loses the person (NLF's uncertainty then says the box holds
nobody); in between, each view's box follows the person's keypoints, and most
frames skip the detector. When it misses that person in a view, the view's last
box is held for up to ten frames; the view is then flagged as held, and the
frame reported as degraded. A held view is fused like the others while another
view still sees the person, and while NLF still sees the person in it: a box
that NLF's uncertainty says holds nobody, held or not, is dropped, and its view
reported as not seeing the person. After ten such frames in a row on boxes the
detector gives, the view leaves that box for the other people detected: the
detector can take a robot arm for a person. A frame whose every view is held is reported
as lost: the person may have left every view, and the held boxes would show
only background. When part of the person is hidden, say their legs behind a
bench, the detector boxes only what it sees; NLF is then given the box of their
whole body instead, from their keypoints in the previous frame: given only the
visible part, it estimates the whole body much worse.
[NLF](https://github.com/isarandi/nlf) (Neural Localizer Fields), run as a
TensorRT engine of its crop network (or as the released TorchScript model,
`nlf_backend`), then regresses, for each view, the 3D position of 43 landmarks: points of the SMPL-X body
template placed where anatomical markers sit, on the pelvis,
the spine, the limbs, the hands, the feet and the head. Positions are metric,
in metres, in that camera's own frame, and each comes with an uncertainty. The
landmarks are listed in [Outputs](outputs.md#markerscsv); the template points
they correspond to are the setting `nlf_indices`.

**With the hands**, [FAH](https://github.com/noahcao/FAH) then looks for the person's
hands in the same images, with its own detector or at the end of each forearm NLF found
(`hand_boxes`). It gives each hand's 21 joints: where they are in the image, and the
hand's shape in 3D. A hand is the tracked person's when it is near one of their wrists.

### 2. Fusion of the views

The landmarks of every view are brought into the frame of the reference camera,
the first of `cameras` with a world pose, and averaged, each view weighted by the inverse of its
variance:

$$
\mathbf{y}_i = \frac{\sum_{c} w_{c,i}\, \mathbf{R}_c^\top (\mathbf{p}_{c,i} - \mathbf{t}_c)}{\sum_{c} w_{c,i}},
\qquad w_{c,i} = \sigma_{c,i}^{-2}
$$

where $\mathbf{p}_{c,i}$ is landmark $i$ in camera $c$, $\sigma_{c,i}$ its
uncertainty, and $(\mathbf{R}_c, \mathbf{t}_c)$ maps the reference frame to
camera $c$. A landmark a view is unsure of, typically an occluded one, counts
less in that view only. The result is then expressed in the world frame.
Inverse-variance weighting is the default; the `fusion` setting also offers the
unweighted `mean` or `median` of the views, the median resisting one outlying
view out of three or more (see [Configuration](configuration.md#fusion)).

Each view's landmarks form a coherent body, so averaging them keeps segment
lengths stable and cancels the depth error a single view has. With one camera,
the fusion returns that camera's estimate. Triangulation of 2D keypoints is
also available, for pose estimators that only give 2D points (see
[Use your own pose estimator](howto/pose-estimator.md)), but it is less
accurate, and ill-conditioned when cameras face each other.

**With the hands**, each hand keeps the 3D shape FAH gave it, averaged over the cameras
that saw it, and is placed where they saw its wrist. A hand that two or more cameras see
is located better than the body, so the body's landmarks are moved for its wrists to be
there ([Inverse kinematics](inverse-kinematics.md#hands)). A
[worn camera](live.md#a-worn-camera) takes part in this for the hands only. It moves, so
it is located at each image, from the calibration's wand lying in the scene, then from
the scene itself.

### 3. Filtering

The fused landmarks are low-pass filtered, one frame at a time, by the
One-Euro filter by default, whose cutoff rises with speed: each coordinate is
filtered at $f_c = f_{\min} + \beta\,|\dot{x}|$, 1 Hz plus 5 Hz per m/s by default
(`one_euro_min_cutoff`, `one_euro_beta`), the speed itself smoothed at 1 Hz, so
a still body is smoothed hard and a fast one followed with little lag.
`filter_type = "lowpass"` selects a causal Butterworth filter instead: fourth
order, 10 Hz cutoff (`order`, `cutoff_freq`); a lower cutoff is smoother and
lags more (see [Configuration](configuration.md#filtering)). The hands' joints take the
same filter.

### 4. Fitting the model to the person, once

On the first frame, the human model of
[example-robot-data](https://github.com/Gepetto/example-robot-data/tree/devel/robots/human_description)
is scaled from the person's height, mass and sex with anthropometric tables,
then its segment lengths and the positions of the landmarks on its segments are
set from the measured landmarks. The posture of that first frame is then fitted
by the moving-horizon problem on that frame alone, pulled toward the zero
posture, and each landmark is moved onto its measurement in that posture. Both
types of inverse kinematics start from this fit. The person should stand still
and fully in view for this. The hands are not measured: their size follows the
person's height and sex. The model is described in
[Outputs](outputs.md#the-human-model), its hands in
[The hand model](outputs.md#the-hand-model).

### 5. Inverse kinematics

Every following frame, the model is fitted to the landmarks of the last `N`
frames at once (2 by default), under joint limits, with a cost that favours
smooth motion: a moving-horizon estimation, solved by acados in a few
milliseconds. The newest pose of the window is the result. The solver is
generated once for everybody; a new person only changes its parameters. See
[Inverse kinematics](inverse-kinematics.md).

**With the hands**, the fingers are fitted in the same problem as the body, and the
hands also tell how the wrists and the forearms turn. That problem is larger: keep the
default preset, `"budget"`, whose window is of 2 frames
([Throughput](throughput.md#presets)).

## Live and offline

**Live** (`./rtcosmik live`, in the browser or with `--ros`), the work is split
across processes. One process per camera reads it through ffmpeg into shared
memory, keeping only its newest frame, and records its stream as is when
recording is on. A single pipeline
process runs the detector, the pose estimator and the hands on the GPU and the inverse
kinematics on the CPU; one more process locates a worn camera. It always takes the latest image of every camera: when
processing falls behind, frames are skipped rather than queued, so the delay
does not grow. The results show in a 3D viewer in the browser or, with ROS 2, in
RViz. See [Live capture](live.md).

**Offline** (`./rtcosmik offline --dataset ...`), the same stages run one after
the other over recorded videos, every frame is processed, and results are
written per trial, ready to be compared with motion capture. The hands work there too,
from the fixed cameras. See
[Recorded data and evaluation](offline.md).

## Frames and units

- **World**: the frame the calibration defines, on the floor or at a robot's
  base, z up. Without a world pose, positions stay in the reference camera's
  frame.
- **Cameras**: OpenCV's convention, x right, y down, z forward. Calibrations
  store each camera's pose in the world; see
  [Data format and camera conventions](data-format.md).
- **Model**: segments built y up, as the ISB recommends, under a fixed rotation
  of the root joint; see [Outputs](outputs.md#frames).
- **Units**: metres and radians throughout; time is counted in frames at `fs`.

## Where it lives in the code

| Stage | Module | Main entry points |
|---|---|---|
| Cameras | [`rtcosmik.camera`](https://gepetto.github.io/rt-cosmik/api/camera.html) | `CameraRig`, `select_live_cameras`, `Camera` |
| Calibration | [`rtcosmik.calibration`](https://gepetto.github.io/rt-cosmik/api/calibration.html) | `Calibration.load` |
| Landmarks in each view | [`rtcosmik.front_end`](https://gepetto.github.io/rt-cosmik/api/front_end.html) | `EstimatorFrontEnd`, `PoseEstimator`, `NLFEstimator`; `Views`, `extract_views`, `PrecomputedFrontEnd` |
| Hands: in each view, across the views, the body moved onto them | [`rtcosmik.hands`](https://gepetto.github.io/rt-cosmik/api/hands.html) | `FAHEstimator`, `HandStream`, `BodyPlacement` |
| Worn camera | [`rtcosmik.calibration.worn_camera`](https://gepetto.github.io/rt-cosmik/api/calibration.html) | `WornTracker`, `WornCamera` |
| Fusion | [`rtcosmik.fusion`](https://gepetto.github.io/rt-cosmik/api/fusion.html) | `Fusion`, `triangulate_points` |
| Filtering | [`rtcosmik.filtering`](https://gepetto.github.io/rt-cosmik/api/filtering.html) | `MarkerFilter` |
| Model and inverse kinematics | [`rtcosmik.pipeline.solver`](https://gepetto.github.io/rt-cosmik/api/pipeline.html), [`rtcosmik.ik`](https://gepetto.github.io/rt-cosmik/api/ik.html), [`rtcosmik.human_model`](https://gepetto.github.io/rt-cosmik/api/human_model.html) | `HumanSolver` |
| The hands' model and their fit | [`rtcosmik.human_model.hand_chain`](https://gepetto.github.io/rt-cosmik/api/human_model.html), [`rtcosmik.pipeline.hand_fit`](https://gepetto.github.io/rt-cosmik/api/pipeline.html) | `with_hands`, `HandFit` |
| One frame, from the views to the joint angles | [`rtcosmik.pipeline.frame_pipeline`](https://gepetto.github.io/rt-cosmik/api/pipeline.html) | `FramePipeline` |
| Ergonomics | [`rtcosmik.ergonomics`](https://gepetto.github.io/rt-cosmik/api/ergonomics.html) | `PostureReba` |
| A live run | [`rtcosmik.pipeline.live_session`](https://gepetto.github.io/rt-cosmik/api/pipeline.html) | `LiveSession` |
| An offline run | [`rtcosmik.pipeline.offline_run`](https://gepetto.github.io/rt-cosmik/api/pipeline.html) | `OfflineRun` |
| Recording | [`rtcosmik.saver`](https://gepetto.github.io/rt-cosmik/api/saver.html) | `Recorder` |
| Viewer | [`rtcosmik.viewer`](https://gepetto.github.io/rt-cosmik/api/viewer.html) | `Page`, `LiveView`, `RunView`, `Timeline`, `Room` |
