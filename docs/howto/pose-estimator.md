# Use your own pose estimator

The reconstruction does not depend on NLF. Any estimator that returns, for each
camera, the 3D position of RT-COSMIK's 43 landmarks can feed the same fusion,
filter and inverse kinematics: a faster network for live use, or a slower
foundation model for offline processing. The paper evaluated Fast SAM 3D Body
this way.

## What the estimator must return

For each camera and each frame:

- **The landmarks**: a `(43, 3)` array, in metres, in that camera's frame
  (OpenCV axes: x right, y down, z forward), one row per landmark in the order
  of `settings.marker_names`. `None` when the camera saw nobody.
- **Optionally, their uncertainty**: one value per camera and landmark, as a
  `(cameras, 43)` array. Views are weighted by the inverse of its square, so an
  occluded landmark in one view counts less in that view only. Without
  uncertainties, the views are simply averaged.

The landmarks are anatomical points, listed in
[Outputs](../outputs.md#markerscsv). An estimator built on a body model gives
them as vertices of its mesh: NLF is queried at the SMPL-X vertices of
`settings.nlf_indices`. Another body model needs those vertices on its own
mesh. For MHR, the mesh of InstantHMR and SAM 3D Body, MHR's own SMPL-X
mapping gives them (`rtcosmik.front_end.mhr`), with the thumb, middle-finger
and little-finger landmarks taken at the knuckles: they are fingertips, and the
model's rigid hand would read curled fingers as a flexed wrist. InstantHMR is
built in this way: `pose_estimator = "instanthmr"` in `settings.py`
([Configuration](../configuration.md#pose-estimation)).

## The loop

A complete loop, from your estimator's output to joint angles, using
RT-COSMIK's own fusion, filter and solver. `synchronized_images` and
`my_estimator` stand for your acquisition and your estimator. The
[pipeline](#using-it-in-the-pipeline) runs the same chain and also recovers
after a gap and flags held views: prefer it when you can.

```python
from rtcosmik.camera.cam_utils import load_camera_parameters, load_world_transformation
from rtcosmik.config_loader import settings
from rtcosmik.filtering.iir import MarkerFilter
from rtcosmik.front_end import Views
from rtcosmik.fusion import Fusion
from rtcosmik.pipeline.frame_pipeline import Calibration
from rtcosmik.pipeline.solver import HumanSolver

cameras = [0, 2, 4, 6]
calibration = "data/comfi_sample/cam_params/2112"
mtxs, dists, projections, _, _ = load_camera_parameters(calibration, cameras)
world_R, world_T = load_world_transformation(calibration, cameras[0])
rig = Calibration(intrinsics=mtxs, projections=projections, world_R=world_R, world_T=world_T)
fusion = Fusion(rig, len(settings.marker_names), settings.fusion)

marker_filter = MarkerFilter(len(settings.marker_names), settings)
solver = HumanSolver(settings, height=1.77, weight=62.0, gender="f")

for images in synchronized_images():           # one image per camera
    poses3d, sigma = my_estimator(images)      # see "What the estimator must return"
    views = Views(keypoints=[None] * len(cameras), poses3d=poses3d,
                  uncertainties=sigma,
                  valid_cam_ids=[c for c, p in enumerate(poses3d) if p is not None])
    fused = fusion(views)                       # (43, 3), world frame, NaN where unseen
    if fused.missing.any():
        continue                                # nobody, or a landmark no view saw
    landmarks = marker_filter(fused.points)     # filtered
    q = solver.solve(dict(zip(settings.marker_names, landmarks)))
```

`q` is the model's configuration, laid out as the columns of
`joint_angles.csv` (see [Outputs](../outputs.md)). The first frame calibrates
the model to the person, who should stand still. The solver must have been
generated for the frame rate of your images (`fs`, see
[Inverse kinematics](../inverse-kinematics.md)). The filter takes complete
frames only, and refuses a missing landmark.

## Estimators that only give 2D points

Keypoint detectors give pixel positions rather than metric 3D points. Pass them
to `triangulate_points` instead of `fusion`: it triangulates each landmark from
every camera that saw it, weighted by the uncertainties when they are given,
and returns the same kind of result, in the world frame. A landmark fewer than
two cameras saw is missing.

```python
from rtcosmik.fusion import triangulate_points

fused = triangulate_points(keypoints, rig, dists, len(settings.marker_names), uncertainties=sigma)
```

`keypoints` holds one `(43, 2)` array of pixels per camera, or `None`; `rig`
is the `Calibration` above. It needs at least two cameras,
and degrades when cameras face each other, where 3D fusion does not.

## Using it in the pipeline

The pipeline takes its landmarks from a *front end*: anything that turns one
set of synchronized frames into `Views`, NLF by default. There are two ways to
put yours there.

**Offline, from files.** Run your estimator once over a recorded trial, in
whatever environment it needs, and write each camera's landmarks with
`write_landmarks`; then replay them through the full pipeline:

```python
from rtcosmik.front_end.precomputed import write_landmarks

# landmarks: (frames, 43, 3) in metres in that camera's frame, one row per video frame
# valid: (frames,) whether the camera saw the person in that frame
write_landmarks("landmarks/1012_Lifting", camera, landmarks, valid,
                settings.marker_names, estimator="my estimator v1.2",
                uncertainties=sigma)    # optional, (frames, 43)
```

```bash
python3 scripts/python/core/run_pipeline.py --dataset /path/to/COMFI \
    --participant 1012 --task Lifting --cameras 0 2 4 6 --landmarks landmarks/1012_Lifting
```

There is one file per camera, `camera_<id>.npz`, named after the `--cameras`
ids; the format is described in `rtcosmik.front_end.precomputed`. The run
refuses files holding other landmarks than `settings.marker_names`, a camera
without a file, or files shorter than the videos. It records the estimator in
`run_info.json`, and the outputs and the comparison with motion capture are
those of an NLF run. Without uncertainties, the views are averaged (the startup
log says so when `fusion` is `"invvar"`).

**In Python, as a front end.** A callable `frames -> (Views, timings_ms)`,
given to `FramePipeline`, replaces NLF in the per-frame chain, with nothing
else to change:

```python
from rtcosmik.front_end import Views, check_views
from rtcosmik.pipeline.frame_pipeline import Calibration, FramePipeline

class MyFrontEnd:
    def __call__(self, frames):                # one image per camera
        poses3d, sigma = my_estimator(frames)
        views = Views(keypoints=[None] * len(poses3d), poses3d=poses3d, uncertainties=sigma,
                      valid_cam_ids=[c for c, p in enumerate(poses3d) if p is not None])
        return views, {}

pipeline = FramePipeline(settings, Calibration(intrinsics=mtxs, projections=projections,
                                               world_R=world_R, world_T=world_T),
                         subject=(1.77, 62.0, "f"), front_end=MyFrontEnd())
result = pipeline.process(frames)              # result.markers, result.q, result.status
```

`check_views(views, cameras, 43)` raises on output that breaks the contract
above, such as millimetres instead of metres or a camera listed as valid
without landmarks: worth calling in your estimator's tests. The live pipeline
and the ROS 2 node run NLF.

## A different set of landmarks

The 43 landmarks are tied to the model: each is registered on a segment
(`SGTS_MKS_MAPPING` in `rtcosmik.human_model.model_utils`), and the solver is
generated for the landmarks it tracks (`keys_to_track_list`). An estimator with
other landmarks needs both updated, `marker_names` to match, and the solver
regenerated.
