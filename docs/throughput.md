# Throughput

How fast the pipeline runs with each front-end configuration, what each setting
costs in accuracy, and which to choose for your machine. To read the timings of
your own session, and to replay the sample as if it were live, see
[Live capture](live.md#reading-the-timings).

The figure that matters is the share of camera frames processed: at 100 %, the
pipeline keeps up with the cameras. `turns/s` is how many frame sets it could
process per second; above the camera rate, the rest of the time it waits for
the cameras.

## Measured

Four 1280 x 720 views at 40 fps (the sample, replayed live), an NVIDIA RTX
4500 Ada and an Intel i9-14900K (24 cores, 32 threads), nothing else running;
medians.

| NLF (`nlf_backend`) | Detection (`detection_mode`) | Detector runs (`detection_trigger`) | Turns/s | Camera frames processed | Pose ms (detector, NLF) |
|---|---|---|---|---|---|
| TensorRT | tiled | every frame (the defaults) | 60 | 100 % | 9.1 (3.8, 3.0) |
| TensorRT | per view | every frame | 52 | 100 % | 11.6 (6.7, 2.8)\* |
| TensorRT | tiled or per view | when lost | 76-78 | 100 % | 5.3 (0.2, 3.8) |
| TorchScript | tiled | every frame | 43 | 93-100 % | 14.9 (3.9, 8.9)\* |
| TorchScript | per view | every frame | 36-37 | 80-98 % | 19.5-19.9 (7.0, 9.3-10.5) |
| TorchScript | tiled or per view | when lost | 52 | 99-100 % | 11.2 (0.2, 9.7) |

\* Measured before the crop of a partly hidden person was added, which costs
about 0.5 ms more per frame with the detector on every frame.

The rest of a turn is the same in every configuration: the inverse kinematics,
5.5 to 6 ms per frame on the CPU (36 joints' degrees of freedom, a horizon of
10 frames), and about 2 ms for fusion, recording and the rest. At startup, the
front end is ready in 0.4 s with the TensorRT engines, about 10 s with the
TorchScript model.

## What each setting costs in accuracy

Against COMFI's motion capture:

- **TensorRT and tiled detection** (`nlf_backend`, `detection_mode`): the same
  accuracy as the TorchScript model with per-view detection. Over 36 trials of
  6 participants, joint angles 10.70 against 10.71 deg on average, no trial
  worse by more than 0.13 deg, and marker positions within 0.1 mm on average.
- **The detector only when a view loses the person** (`detection_trigger =
  "when_lost"`): the same joint angles; marker positions slightly worse on long
  trials (up to 1.6 mm at the pelvis and 3.3 mm over the markers, on a 77 s
  trial), each view's box being sized from the person's keypoints instead of by
  the detector. A partly hidden person is cropped whole with either trigger
  (see the [Overview](overview.md#1-landmarks-in-each-view)).

## Presets

`preset` in `settings.py` picks settings chosen together for a machine; a line
of `settings.py` still wins over the preset.

| Preset | What it sets | Turns/s | Joint angles | Markers |
|---|---|---|---|---|
| `"budget"` (the default) | `detection_trigger = "when_lost"`, `N = 2` | 124 | 10.66 deg | 56.6 mm |
| `"standard"` | `detection_trigger = "every_frame"`, `N = 10` | 58 | 10.70 deg | 56.3 mm |

Without hands. Turns/s: the sample replayed live as above, both measured the same day. Joint
angles and markers: mean error against COMFI's motion capture over 36 trials (6
participants, 6 tasks), both presets run the same day too; the release's own
figures, from a later run of the defaults, are on the [Accuracy](accuracy.md)
page. With `"budget"`, no trial's joint angles were worse by
more than 0.22 deg. Its inverse kinematics fits 2 frames at a time instead of
10: 0.8 ms per frame instead of 6, with 15 to 25 % more jitter from one frame
to the next in the joint angles (6 trials). Run `./rtcosmik setup` after switching:
it generates the chosen preset's solver.

With hands (`hand_estimator = "fah"`), `"budget"` also sets `hand_boxes = "body"`:
FAH looks for each hand at the end of its forearm instead of running its hand
detector. On a lab recording of two 1280 x 720 cameras (1516 frame sets, the two
ways in turn on each, the GPU above), the hands took 10.0 ms per frame instead of
21.3 (p90 15.7 instead of 30.3). Where both saw a hand in two cameras, the
cameras agreed on its joints within 4.9 px instead of 3.5 (right hand) and 5.1
instead of 3.9 (left): the forearm's box fits the hand more loosely than the
detector's. The right hand was seen in 1262 frames instead of 1321, the left in
1483 instead of 1450.

The inverse kinematics fits the fingers too
([Inverse kinematics](inverse-kinematics.md#hands)), which costs most with a long
horizon. Replayed live with hands, the GPU and the machine above otherwise idle,
medians after the first 10 s:

| Recording | Preset | Turns/s | Camera frames processed | Hands ms | IK ms |
|---|---|---|---|---|---|
| lab, 2 cameras | `"budget"` | 51 | 100 % | 8.3 | 4.5 |
| lab, 1 camera and a worn one | `"budget"` | 50 | 99 % | 8.7 | 4.7 |
| lab, 2 cameras | `"standard"` | 21 | 50 % | 11.8 | 25 |
| the sample, 4 cameras | `"budget"` | 26 | 62 % | 23 | 5.3 |

With four cameras the hands take more than half of a turn (23 of 38 ms), and the
pipeline falls below the cameras' 40 fps: with four cameras, set `hand_estimator = None`
to keep every image. With hands, keep `"budget"`, or at least `N = 2`.

## Pose estimator

`pose_estimator = "instanthmr"` estimates the landmarks with InstantHMR instead
of NLF, after the same detection ([Installation](installation.md#instanthmr)).

| Pose estimator | Preset | Turns/s | Pose ms | Joint angles | Pelvis | Markers |
|---|---|---|---|---|---|---|
| NLF (the default) | `"standard"` | 58 | 9.2 | 10.73 deg | 26.2 mm | 56.3 mm |
| InstantHMR | `"standard"` | 48 | 12.8 | 11.11 deg | 23.0 mm | 58.5 mm |

Turns/s and pose: the sample replayed live as above, measured the same day;
both keep up with the cameras. Joint angles, pelvis and markers: mean
error against COMFI's motion capture over 36 trials (6 participants, 6 tasks),
both run the same day. InstantHMR was better than NLF on 13 of the 36
trials, but worse by more than 1 deg on 7, all six squats among them, by up to
5.7 deg (both arms' flexion, on one).

InstantHMR's fit network takes one person per call: each view runs on its own
session, in parallel, which leaves it slower than NLF, whose network takes
every view in one call. It gives no uncertainty, so the views are averaged and
a view showing nobody is not dropped. Nothing tells either when a view loses
the person, so its detector runs on every frame whatever `detection_trigger`
asks: with `preset = "budget"` only the shorter horizon (`N = 2`) applies.

## Choosing

- **A workstation GPU:** the defaults (`"standard"`), which keep up with four
  40 fps cameras with room to spare.
- **A GPU or CPU that does not keep up** (camera frames processed below 100 %):
  `preset = "budget"`.
- **Without the NLF TensorRT engine** (more than 8 cameras, which the engine
  does not take, or no engine built for the GPU): `nlf_backend = "torchscript"`;
  with four cameras, add `preset = "budget"` to keep up on a GPU like the one
  above.
- **Fewer cameras** mean less work per frame: each view is detected and cropped.

The TensorRT engines are built for the GPU they run on, by
`./rtcosmik setup` (see [Installation](installation.md#models-and-solver)).
