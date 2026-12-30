# Outputs and the human model

What a run writes, what each column means, and how to rebuild the person's
model to compute anything else from the results.

## Files

Offline runs write to `output/<participant>/<task>/<variant>/` (see
[Recorded data and evaluation](offline.md)), live runs to `output/<no_trial>/`
(see [Live capture](live.md)).

| File | Written by | Contents |
|---|---|---|
| `joint_angles.csv` | all runs | The model's configuration, the fingers' with hands, one row per processed frame |
| `markers.csv` | all runs | The fused 3D landmarks, and with hands each hand's 21 joints, one row per processed frame |
| `reba.csv` | all runs | The posture REBA score, one row per processed frame |
| `run_info.json` | offline runs | The configuration of the run, the person's calibrated model, and `"interrupted": true` if Ctrl-C stopped it |
| `camera_<id>.mkv` | live runs, with `SAVE_VID` | Each camera's video, a worn one's too, a copy of the stream the camera sent |
| `camera_<id>_times.txt` | with each `camera_<id>.mkv` | The capture time of each image of the video, in milliseconds since 1970-01-01 UTC, one a line. The cameras do not start recording together: keep this file with its video, to read them back in step |

In live runs, the CSV files start with one frame counter per camera, `Frame_0`,
`Frame_1`, ... in the order the cameras ran, to check that the cameras stayed in
step. That is the order of `--cameras`, except that the reference camera, the
first with a pose in the world, comes first (the log says when it is moved). A camera that sent no frame for the row, being offline, has `nan` there.
The columns below follow them, and every file ends with the
[frame's status](#frame-status).

Every processed frame has a row, in the same order in every file. That includes
the calibration frame and the frames where tracking was lost: a lost frame's
positions and angles are `nan`, but its row keeps the frame's place in time, so
a recording can be resampled and its gaps measured.

## `joint_angles.csv`

43 columns of configuration (the pelvis position and orientation, then 36
joint angles), with hands 40 finger angles, then the [frame's status](#frame-status).

| Columns | Unit | Meaning |
|---|---|---|
| `Freeflyer_X[m]`, `Freeflyer_Y[m]`, `Freeflyer_Z[m]` | m | Pelvis position in the world frame |
| `Freeflyer_quaternion_X`, `_Y`, `_Z`, `_W` | | Pelvis orientation, as a quaternion (see [Frames](#frames)) |
| 36 joint angles, such as `Right_Knee_Flexion_Extension[rad]` | rad | One column per degree of freedom, listed below |

The joints and their degrees of freedom:

| Joint | Degrees of freedom (column suffixes) |
|---|---|
| Hip, left and right | `Flexion_Extension`, `Abduction_Adduction`, `Internal_External_Rotation` |
| Knee, left and right | `Flexion_Extension` |
| Ankle, left and right | `Plantarflexion_Dorsiflexion`, `Inversion_Eversion` |
| Lumbar | `Flexion_Extension`, `Lateral_Bending` |
| Thoracic | `Flexion_Extension`, `Lateral_Bending`, `Internal_External_Rotation` |
| Cervical | `Flexion_Extension`, `Lateral_Bending`, `Internal_External_Rotation` |
| Clavicle, left and right | `Elevation_Depression` |
| Shoulder, left and right | `Flexion_Extension`, `Abduction_Adduction`, `Internal_External_Rotation` |
| Elbow, left and right | `Flexion_Extension`, `Pronation_Supination` |
| Wrist, left and right | `Flexion_Extension`, `Radial_Ulnar_Deviation` |

With `shoulder_reseed` on (the default), a shoulder's three angles can jump to the other angle
triple that describes the same arm orientation; see
[Inverse kinematics](inverse-kinematics.md#shoulder-branch).

Columns are named `<Side>_<Joint>_<motion>[rad]` (`Lumbar_...`, `Thoracic_...`,
`Cervical_...` have no side), in the model's own order; `joint_angles_names` in the
settings lists them all. They are the column names of the COMFI dataset's
reference, so estimates and motion capture line up without renaming.

With `hand_estimator = "fah"` ([Configuration](configuration.md#pose-estimation)),
40 finger angles follow the 36, in radians, 20 a hand, the right hand's then the
left's: `<Side>_<Digit>_<joint>_<motion>[rad]`, such as
`Right_Index_PIP_Flexion_Extension[rad]`.

| Digit | Joints and degrees of freedom, from the palm |
|---|---|
| `Thumb` | `CMC_Flexion_Extension`, `CMC_Abduction_Adduction`, `MCP_Flexion_Extension`, `IP_Flexion_Extension` |
| `Index`, `Middle`, `Ring`, `Pinky` | `MCP_Flexion_Extension`, `MCP_Abduction_Adduction`, `PIP_Flexion_Extension`, `DIP_Flexion_Extension` |

On both hands flexion is positive, a finger's abduction is positive towards the
little finger, and the thumb's is positive palmarly. All at 0, the hand is flat,
the fingers parallel, and the thumb in a fixed rest posture, its metacarpal 48°
out of the palm: a thumb against the palm has a CMC abduction near -48°
([The hand model](#the-hand-model), with a picture).
A hand's 20 angles are `nan` on a frame where not all of its 21 joints were
seen, and on `lost` frames: the inverse kinematics holds an unseen hand's
fingers, but they are not written. The hands also move the body's wrist and
forearm, whose angles are fitted to them too
([Inverse kinematics](inverse-kinematics.md#hands)).

## `markers.csv`

In offline runs a `Frame` column, the frame's number in the videos counting from
1, then `<name>_x`, `<name>_y`, `<name>_z` (m, world frame) for each of the 43
landmarks of the setting `marker_names`, then the
[frame's status](#frame-status):

| Region | Landmarks |
|---|---|
| Pelvis | `RASI`, `LASI`, `RPSI`, `LPSI` |
| Trunk | `C7`, `T11`, `T6` |
| Shoulders | `RSHO`, `LSHO` |
| Elbows | `RELB`, `LELB`, `RMELB`, `LMELB` |
| Wrists | `RWRI`, `LWRI`, `RMWRI`, `LMWRI` |
| Hands | `RTHU`, `LTHU`, `RMID`, `LMID`, `RPIN`, `LPIN` |
| Knees | `RKNE`, `LKNE`, `RMKNE`, `LMKNE` |
| Ankles | `RANK`, `LANK`, `RMANK`, `LMANK` |
| Feet | `R5MHD`, `L5MHD`, `RTOE`, `LTOE`, `RHEE`, `LHEE` |
| Head | `Nose`, `Head`, `REar`, `LEar`, `REye`, `LEye` |

The names follow the usual motion capture conventions (`ASI`: anterior superior
iliac spine, `M...`: medial, `5MHD`: fifth metatarsal head, ...). They are
points of NLF's body template, placed where these markers would be. With hands,
they are moved onto the hands the cameras see
([Inverse kinematics](inverse-kinematics.md#hands)).

With `hand_estimator = "fah"` ([Configuration](configuration.md#pose-estimation)),
each hand's 21 joints follow, as `<name>_x`, `<name>_y`, `<name>_z` too:
`RHAND_WRIST`, then `RTHUMB1` to `RTHUMB4`, `RINDEX1` to `RINDEX4`, `RMIDDLE1` to
`RMIDDLE4`, `RRING1` to `RRING4` and `RPINKY1` to `RPINKY4`, from the palm (1) to
the tip (4); then the left hand's, `LHAND_WRIST` to `LPINKY4`. They are
[FAH](https://github.com/noahcao/FAH)'s joints, filtered with the landmarks
and in step with them ([Filtering](configuration.md#filtering)). With
`hand_boxes = "body"`, FAH looks for each hand at the end of its forearm only,
and not in a camera where NLF is unsure of that hand
([Configuration](configuration.md#pose-estimation)). Each hand FAH finds
in a camera's image goes to the nearer of the person's wrists there, and one
farther than two hand sizes from both is someone else's. From one image a right
hand facing the camera looks like a left hand facing away: a hand FAH took for
the other one is read as the hand of its wrist, turned the other way round. A hand keeps the 3D
shape FAH gave it, averaged over the cameras that saw it, and is enlarged to
the length of the person's model (from their height and gender) when it is
shorter: FAH draws a hand far from the camera too small. In the average, a camera whose hand is
turned away from the other cameras' and from the last frames' counts less, for
FAH also draws a hand where an object hides it, and when no camera agrees with
the last frames', these keep the hand for a moment. It is placed where
they saw its wrist in their images, at the depth of the body's wrist (between
`RWRI` and `RMWRI`, or `LWRI` and `LMWRI`): two cameras triangulating its
joints would misplace the fingers in depth, and FAH's own depth of a hand this
small reads too close. A hand no camera saw is `nan`. The hands are written on `lost` frames
too when a camera saw the person, as estimated: those frames are not filtered.

## `reba.csv`

The Rapid Entire Body Assessment (Hignett & McAtamney, 2000) of each frame's
posture. In offline runs a `Frame` column as in `markers.csv`, then:

| Column | Meaning |
|---|---|
| `neck`, `trunk`, `legs` | The scores of REBA's group A |
| `upper_arm`, `lower_arm`, `wrist` | The scores of group B, of the arm that scores higher |
| `score_a`, `score_b` | Tables A and B |
| `reba` | The REBA score, from table C, 1 to 12 |
| `risk` | Its action level: `negligible` (1), `low` (2-3), `medium` (4-7), `high` (8-10), `very high` (11 and above) |

then the [frame's status](#frame-status). It is a posture REBA: what the cameras
cannot see counts as zero (the load, the coupling and the activity score), and
both feet are taken to be on the ground. The angles are measured from the
person's neutral posture, the first 0.5 s of frames from each calibration, when
the person stands still: those frames and lost frames have `nan` and no risk
level. The trunk's flexion is its inclination from its direction in the neutral
posture. Thresholds REBA leaves open are those of the paper: 5° of trunk side
bending or twist, 15° for the neck and the wrist, 15° of shoulder abduction, and
a shoulder 25 mm farther from the hip than in the neutral posture for a raised one. [`rtcosmik.ergonomics.reba`](https://gepetto.github.io/rt-cosmik/api/ergonomics.html) has the
details, and computes the same score from any joint angles and landmarks.

## Frame status

Every file ends with the same columns, which say how each frame was estimated:

| Column | Meaning |
|---|---|
| `status` | `calibrating`: the first frame estimated, on which the model is calibrated, and the first after a [recalibration](live.md#when-the-person-changes). `tracking`: every camera saw the person. `degraded`: fewer cameras did, one was offline, or a detection was held. `lost`: no estimate, the positions and angles are `nan` |
| `valid_views` | How many cameras' poses were fused |
| `consecutive_lost` | On a `lost` frame, how many lost frames in a row end with it; 0 on any other frame |
| `restarted` | 1 if the inverse kinematics restarted on this frame, the first after a gap, because continuing from before the gap missed the markers; 0 otherwise |
| `missing` | The landmarks no camera saw, separated by spaces; all of them when no camera saw the person |
| `view_0`, `view_1`, ... | Each camera, in the order the cameras ran (above; `cameras` in `run_info.json`): `fresh` if its pose was fused, `held` if the detector missed the person and the box was held from an earlier frame, `none` if it did not see the person (no box, or NLF's uncertainty said its box held nobody), `offline` if it sent no frame: it sent none for more than 0.5 s while the others did, and the frame was processed without it (see [Live capture](live.md#when-a-camera-stops)) |
| `pose_ms`, `yolo_ms`, `nlf_ms`, `reconstruct_ms`, `ik_ms` | The frame's processing times in ms: the whole pose estimation, its person detection (with `detection_trigger = "when_lost"`, near zero on frames where the boxes come from the keypoints), its NLF inference, the fusion, and the inverse kinematics; `nan` for a stage that did not run |
| `time_0`, `time_1`, ... | Live runs only: when each camera's frame was grabbed, read from the computer's clock, in seconds since 1970-01-01 UTC; `nan` for an offline camera |
| `person_changed` | Empty, or why the tracked person may have changed since the model was calibrated (someone tracked after 3 s with nobody, or body proportions off those calibrated), or that the calibration may be bad (the model misses the landmarks by more than 45 mm over 1 s), from the frame that warned until the next calibration (see [Live capture](live.md#when-the-person-changes)) |
| `hands_ms`, `RHAND_views`, `RHAND_err_px`, `LHAND_views`, `LHAND_err_px` | With `hand_estimator = "fah"` only: the time the hands took in ms, FAH included (`nan` when no camera saw the person); then for each hand how many cameras saw it, and the mean distance in pixels between where they saw its joints and where its joints fall in their images (`nan` when fewer than two saw it), a few pixels when they agree. A large distance flags a doubtful hand, which is still written |

A held view is fused only next to a fresh one; a frame whose every view was held
is lost (see [ADR-0007](https://github.com/Gepetto/rt-cosmik/blob/main/docs/adr/0007-observation-validity-contract.md)). Offline
runs have no capture time: frame `Frame` is at (`Frame` − 1) / `fps` seconds,
with `fps` from `run_info.json`.

The status columns hold words, so read the values by column name, for example
`pd.read_csv(path)[info["joint_angles_names"]]` for the configuration.

## Frames

Positions are in the world frame of the calibration: the floor, or the robot
base when the world frame was set with `--robot` (see
[Calibration](calibration.md#2-point-the-wand-at-the-world-frame)). Without a world pose, they are in the
reference camera's frame.

The pelvis orientation needs one extra step. The model's root joint carries a
fixed rotation, 90° about x, because its segments are built y-up while the world
is z-up. The quaternion in `joint_angles.csv` is the root joint's own rotation;
the pelvis orientation in the world is that fixed rotation followed by the
quaternion. Each offline run records the fixed rotation as
`root_placement_rotation` in `run_info.json`, and `compare_to_mocap.py` takes it
into account.

## The human model

<p align="center">
  <img src="assets/model.png" width="420" alt="The whole-body model in its neutral posture, with each joint and its number of degrees of freedom: cervical 3, clavicle 1, shoulder 3, thoracic 3, lumbar 2, hip 3, elbow 2, wrist 2, knee 1, ankle 2, and with the hands 20 a hand in the fingers. Right segments are red, left segments green.">
</p>

RT-COSMIK uses the human model of
[example-robot-data](https://github.com/Gepetto/example-robot-data/tree/devel/robots/human_description),
loaded with `example_robot_data.human.HumanLoader`: 16 rigid segments, 36
revolute joints that follow the recommendations of the International Society of
Biomechanics, and a free-flyer joint at the pelvis. With `hand_estimator = "fah"`
it has fingers too ([The hand model](#the-hand-model)); without, each hand is one
rigid segment. In the picture, each joint has its number of degrees of freedom and
its axes: x red, y green, z blue. Right segments are drawn in red, left ones in green. In the paper's evaluation the thoracic and wrist joints
were frozen to compare with a baseline that cannot estimate them; RT-COSMIK
estimates them.

The model is fitted to each person in two steps. `HumanLoader` first scales it
from height, mass and sex with anthropometric tables (Dumas et al. 2007, de Leva
1996). On the first frame, RT-COSMIK then sets the segment lengths and the
positions of the landmarks on the segments from the measured landmarks, while
the person stands still.

### The hand model

![The model's right hand, palm towards the reader, in its zero posture. Left: its joints with their axes and degrees of freedom: for each finger MCP 2, PIP 1 and DIP 1, for the thumb CMC 2, MCP 1 and IP 1, and the wrist's 2, which are the body's. Right: the names of its points in markers.csv: RHAND_WRIST, RTHUMB1 to RTHUMB4 and RINDEX1 to RINDEX4 from the palm to the tip, and the other fingers alike.](assets/hands/hand_model.png)

With `hand_estimator = "fah"` ([Hands and fingers](hands.md)), each hand is a chain
of fingers under the body's wrist, also from example-robot-data
(`HumanLoader(..., hands=True)`): a rigid palm, and five digits of three segments,
with 20 degrees of freedom. The full model then has 76 joint angles, 36 for the body
and 40 for the fingers.

Each angle is a joint of the model, named `<side>_<digit>_<joint>_<axis>`, such as
`right_index_pip_Z`; the digits are `thumb`, `index`, `middle`, `ring` and `pinky`.
The angles stay within these limits:

| Digit | Joint | Name in the model | Motion | Range |
|---|---|---|---|---|
| Fingers | Metacarpophalangeal (MCP), the knuckle | `mcp_Z` | Flexion | -40° to 95° |
| | | `mcp_X` | Abduction, positive towards the little finger | -25° to 25° |
| | Proximal interphalangeal (PIP) | `pip_Z` | Flexion | -5° to 115° |
| | Distal interphalangeal (DIP) | `dip_Z` | Flexion | -25° to 90° |
| Thumb | Carpometacarpal (CMC), its base | `cmc_Z` | Flexion | -45° to 50° |
| | | `cmc_X` | Abduction, positive out of the palm | -58° to 22° |
| | Metacarpophalangeal (MCP) | `mcp_Z` | Flexion | -15° to 60° |
| | Interphalangeal (IP) | `ip_Z` | Flexion | -25° to 90° |

- **Axes.** With the hand flat, x points out of the palm, y towards the wrist, and z
  to the person's right, on both hands. The thumb's axes are turned with it.
- **Zero posture.** The one of the picture: the fingers straight and parallel, the
  thumb open, its metacarpal 48° out of the palm. The `cmc_X` of a thumb lying
  against the palm is therefore near -48°.
- **Size.** The hand's length comes from the person's height and sex. Its proportions
  are those of the hands FAH sees, the same for everybody
  (`rtcosmik.human_model.hand_chain.HAND_SHAPE`). Nothing of it is measured on the
  person.
- **Points.** The 21 points of a hand in `markers.csv` are at the wrist, at the centre
  of each joint (1 to 3 from the palm) and at the tips (4). The files have where the
  cameras saw them; the model's own are its frames of the same names.

How the fingers are fitted with the body: [Inverse kinematics](inverse-kinematics.md#hands).

### Rebuilding the calibrated model

`run_info.json` holds everything needed to rebuild the model a run used, for
example to compute segment positions or distances with
[Pinocchio](https://github.com/stack-of-tasks/pinocchio):

```python
import json

import example_robot_data as erd
import numpy as np
import pandas as pd
import pinocchio as pin

run = "output/2112/RobotWelding/4cam_mhe_acados"
info = json.load(open(f"{run}/run_info.json"))

model = erd.human.HumanLoader(**info["subject"]).robot.model
for joint, translation in zip(model.jointPlacements, info["joint_placements"]):
    joint.translation = np.asarray(translation)
model.jointPlacements[1].rotation = np.asarray(info["root_placement_rotation"])

q = pd.read_csv(f"{run}/joint_angles.csv")[info["joint_angles_names"]].to_numpy()
data = model.createData()
pin.framesForwardKinematics(model, data, q[400])
print(data.oMf[model.getFrameId("right_hand")].translation)   # right hand in the world, m
```

A run with hands (`"hands": true` under `"ik"`) used the model with the fingers'
chains, sized from the person's height, each hand's joints right after its
wrist: the angles are placed by the joints' names.

```python
from rtcosmik.human_model.hand_chain import FINGER_ANGLES, HAND_JOINTS, joint_indices, with_hands

body = list(model.names)[1:]
model, visual_model = with_hands(model, **info["subject"])
angles = pd.read_csv(f"{run}/joint_angles.csv")
q = np.zeros((len(angles), model.nq))
q[:, joint_indices(model, body)[0]] = angles[info["joint_angles_names"]]
q[:, joint_indices(model, HAND_JOINTS)[0]] = angles[list(FINGER_ANGLES)]
```
