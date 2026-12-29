# Accuracy

RT-COSMIK is evaluated on [COMFI](https://doi.org/10.5281/zenodo.17223909), a
dataset of industrial tasks recorded with cameras and marker-based motion
capture at once.

## This release

The release's defaults (the full model: 36 joints and the floating pelvis; the
`"standard"` preset; the One-Euro filter; four cameras) were run offline on 36 COMFI trials:
participants 1118, 1602, 2198, 3361, 4509 and 4827, each in six tasks (circular
walking, lifting, overhead work at the side, squatting, hammering, and welding
with the robot). Against COMFI's motion capture, means over the trials:

| Joint angles (RMSE) | Pelvis position (RMSE) | Markers (mean error) | Posture REBA (mean abs. error) | Same REBA risk level |
|---|---|---|---|---|
| **10.7°** | **26 mm** | **56 mm** | **0.72** | 71 % of frames (weighted κ 0.63) |

The pelvis error is the RMSE of each axis, averaged over the three. The hardest
trials were participant 2198's overhead work (15.4°) and hammering (14.9°).
With the former default filter, the Butterworth at 10 Hz, the same runs scored
the same but for the REBA error (0.71), with 1.7 times the jitter from frame to
frame.
[Recorded data and evaluation](offline.md) shows how to score runs the same way.

## Published evaluation (paper, 29-DoF model)

The paper evaluated an earlier configuration on 18 participants performing six
demanding industrial tasks (screwing, polishing, overhead work, lifting, and
polishing and welding with a collaborative robot), against marker-based motion
capture processed through the same model and the same inverse kinematics. Its
model had the thoracic and wrist joints frozen (29 degrees of freedom), with a
7-frame horizon and a 5 Hz filter; the defaults are the full model, 10 frames
and the One-Euro filter. Its figures compare camera layouts and methods; they do not validate
this release's defaults, which are measured above.

![The six tasks of the evaluation. Top: RT-COSMIK's estimate drawn over a camera image. Bottom: the same instant in 3D, with the motion capture reference in black, RT-COSMIK in green, and a 2D-keypoint baseline in yellow.](assets/tasks.jpg)

*Top: RT-COSMIK's estimate (NLF-3D) drawn over one camera image. Bottom: the
same instant in 3D, with the motion capture reference in black and a
2D-keypoint baseline (RTMPose+LSTM) in yellow.*

| Cameras | Joint angles (RMSE) | Position (marker error) | Hand–robot distance (RMSE) | REBA score (mean abs. error) | Processing rate |
|---|---|---|---|---|---|
| 4 | **9.7°** | **53 mm** | **24 mm** | **0.70** | 43 Hz |
| 2, facing each other | 10.0° | 61 mm | 32 mm | 0.71 | 58 Hz |
| 2, side by side | 10.0° | 111 mm | 43 mm | 0.72 | 58 Hz |
| 1 | 10.5° | 124 mm | 58 mm | 0.77 | 73 Hz |

Means across participants, whole body, on an RTX 4500 Ada GPU and an Intel
i9-14900K. On the same data, a 2D-keypoint baseline (RTMPose with OpenCap's
marker augmenter) reached 13.1° with four cameras.

Errors are lowest on the trunk and legs (3 to 4° for lumbar and knee flexion)
and highest on elbow pronation–supination and ankle inversion–eversion, axial
rotations that barely move the surface of the body. Most of the error is an
offset rather than noise, so scores computed relative to a neutral posture,
such as REBA, are less affected than absolute angles.

Details are in the paper. Its REBA is the posture REBA of
[`reba.csv`](outputs.md#rebacsv), each side relative to its own neutral posture,
with the frozen wrists scored 1 and the trunk's side bending read from the
lumbar joint alone; the toolbox reads the wrists and the thoracic joints too.

## Hands

The figures above are the body's, without hands. The finger angles are not
validated: COMFI has no finger markers. [Hands and fingers](hands.md) gives the
hands' distance to another dataset's motion capture by camera layout, and
[what the hands do badly](hands.md#what-it-does-badly).

## Deployment guidelines

What the paper's evaluation suggests when setting up a workcell:

- **For ergonomics, one camera is almost enough.** It lost 0.8° of joint-angle
  accuracy and 0.07 points of REBA error against four cameras.
- **For positions relative to a robot, place the cameras first.** Joint angles
  depend on relative positions and barely change with the camera layout, but
  the position of the body does: two facing cameras come close to four, whereas
  two cameras side by side double the position error, which is mostly along
  their common viewing direction.
- **The pose estimator sets the rate.** The inverse kinematics takes a few
  milliseconds per frame; the estimator takes most of the rest.
- **Keep the moving-horizon inverse kinematics.** It was 1.4° more accurate
  than solving each frame on its own, for 1.7 ms more per frame.
