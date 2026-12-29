# Accuracy

RT-COSMIK is evaluated on [COMFI](https://doi.org/10.5281/zenodo.17223909), a
dataset of industrial tasks recorded with cameras and marker-based motion
capture at once.

## This release

The release's defaults (the full model: 36 joints and the floating pelvis; the hands;
the `"budget"` preset; the One-Euro filter; four cameras) were run offline on 36 COMFI trials:
participants 1118, 1602, 2198, 3361, 4509 and 4827, each in six tasks (circular
walking, lifting, overhead work at the side, squatting, hammering, and welding
with the robot). Against COMFI's motion capture, means over the trials:

| | Joint angles (RMSE) | Pelvis position (RMSE) | Markers (mean error) | Posture REBA (mean abs. error) | Same REBA risk level |
|---|---|---|---|---|---|
| **The defaults** | **10.2°** | **27 mm** | **58 mm** | **0.76** | 70 % of frames (weighted κ 0.61) |
| Without the hands (`hand_estimator = None`) | 10.7° | 24 mm | 56 mm | 0.70 | 72 % of frames (weighted κ 0.63) |

The pelvis error is the RMSE of each axis, averaged over the three. The 36 angles are
the body's: the fingers were not measured by the motion capture. The hardest trials
were participant 2198's hammering (16.1°) and overhead work (15.6°).

The hands tell how the forearms turn: their pronation is off by 26° (right) and 38°
(left), against 44° and 51° without. The elbows and wrists come 1 to 2 cm nearer, but the
wrists' sideways angle is worse (17 to 19° for 12°), the feet are 2 cm farther off, and
the joint angles have 2.4 times the jitter from frame to frame, most of it in the wrists
and forearms: 3 m away, a hand is only some 40 pixels wide. Joint angles were better with
the hands in 23 trials of 36, and at worst 1.4° worse.

**The cameras' poses matter more with the hands.** Those supplied with COMFI are 0.5 to 1°
off, 2 to 4 cm at the person; they were fitted again from the dataset's own calibration
photos for this table. The body's landmarks hardly feel it, but the hands place the body
where the cameras' rays meet: on the sample trial, with the supplied poses, the markers
are 80 mm off with the hands and 44 mm without; with the poses fitted again, 50 and 48 mm.
So calibrate with the board held where the person will stand ([Calibration](calibration.md)).
[Recorded data and evaluation](offline.md) shows how to score runs the same way.

## Published evaluation (paper, 29-DoF model)

The paper evaluated an earlier configuration on 18 participants performing six
demanding industrial tasks (screwing, polishing, overhead work, lifting, and
polishing and welding with a collaborative robot), against marker-based motion
capture processed through the same model and the same inverse kinematics. Its
model had the thoracic and wrist joints frozen (29 degrees of freedom), with a
7-frame horizon and a 5 Hz filter; the defaults are the full model, 2 frames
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
