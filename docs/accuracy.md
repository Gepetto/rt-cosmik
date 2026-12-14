# Accuracy

RT-COSMIK is evaluated on [COMFI](https://doi.org/10.5281/zenodo.17223909), a
dataset of industrial tasks recorded with cameras and marker-based motion
capture at once.

## This release

The release's defaults (the full model: 36 joints and the floating pelvis; the
`"standard"` preset; four cameras) were run offline on 36 COMFI trials:
participants 1118, 1602, 2198, 3361, 4509 and 4827, each in six tasks (circular
walking, lifting, overhead work at the side, squatting, hammering, and welding
with the robot). Against COMFI's motion capture, means over the trials:

| Joint angles (RMSE) | Pelvis position (RMSE) | Markers (mean error) | Posture REBA (mean abs. error) | Same REBA risk level |
|---|---|---|---|---|
| **10.7°** | **26 mm** | **56 mm** | **0.71** | 71 % of frames (weighted κ 0.63) |

The pelvis error is the RMSE of each axis, averaged over the three. The hardest
trials were participant 2198's overhead work (15.4°) and hammering (14.9°).
[Recorded data and evaluation](offline.md) shows how to score runs the same way.

## Published evaluation (paper, 29-DoF model)

The paper evaluated an earlier configuration on 18 participants performing six
demanding industrial tasks (screwing, polishing, overhead work, lifting, and
polishing and welding with a collaborative robot), against marker-based motion
capture processed through the same model and the same inverse kinematics. Its
model had the thoracic and wrist joints frozen (29 degrees of freedom), with a
7-frame horizon and a One-Euro filter; the defaults are the full model, 10 frames
and a 10 Hz filter. Its figures compare camera layouts and methods; they do not
validate this release's defaults, which are measured above.

Its numbers are those of the paper. [`paper/`](../paper/README.md) reproduces
them: which command gives which table, from COMFI and the recorded pose
estimates, or from the published per-trial scores in seconds.

## Deployment guidelines

What the paper's evaluation suggests when setting up a workcell:

- **For ergonomics, one camera is almost enough.** It lost less than 1° of
  joint-angle accuracy against four cameras (Table I of the paper).
- **For positions relative to a robot, place the cameras first.** Joint angles
  depend on relative positions and barely change with the camera layout, but
  the position of the body does: two facing cameras come close to four, whereas
  two cameras side by side double the position error, which is mostly along
  their common viewing direction.
- **The pose estimator sets the rate.** The inverse kinematics takes a few
  milliseconds per frame; the estimator takes most of the rest.
- **Keep the moving-horizon inverse kinematics.** It was more accurate than
  solving each frame on its own (Table S1 of the paper).
