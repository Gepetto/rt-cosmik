# Recorded data and evaluation

RT-COSMIK runs the same pipeline on recorded videos as on live cameras, one
trial at a time, and compares the result with a motion capture reference. The
examples below use COMFI participant `1012`, task `Lifting`; the
[sample trial](getting-started.md) works the same way with participant
`2112`, task `RobotWelding`. Recordings must follow the
[data format](data-format.md).

## Run one trial

```bash
./rtcosmik offline \
    --dataset /path/to/COMFI --participant 1012 --task Lifting
```

Results land in `output/1012/Lifting/<variant>/`, mirroring the dataset layout.
The variant names the settings that distinguish one run from another - the
camera count and the IK method, then the pose estimator, the preset and the hands
when they are not the defaults - so switching solver, cameras, estimator, preset or hands
writes a new directory instead of overwriting the previous run:

```
output/1012/Lifting/4cam_mhe_acados/     # settings.ik_type = "mhe", mhe_backend = "acados" (default)
output/1012/Lifting/4cam_mhe_fatrop/     # mhe_backend = "fatrop"
output/1012/Lifting/4cam_sbs/            # settings.ik_type = "sbs"
output/1012/Lifting/1cam_mhe_acados/     # --cameras 0
output/1012/Lifting/4cam_mhe_acados_instanthmr/       # pose_estimator = "instanthmr"
output/1012/Lifting/4cam_mhe_acados_standard/         # preset = "standard"
output/1012/Lifting/4cam_mhe_acados_nohands/          # hand_estimator = None
output/1012/Lifting/4cam_mhe_acados_landmarks-sam3d/  # --landmarks DIR/sam3d, named by its folder
```

Each directory holds:

| file | contents |
|---|---|
| `joint_angles.csv` | pelvis position and orientation, then the 36 joint angles, per frame |
| `markers.csv`      | the fused 3D landmarks per frame, in metres, world frame |
| `reba.csv`         | the posture REBA score per frame |

Alongside them, `run_info.json` records the full configuration (cameras,
subject, front end, NLF backend, detection mode and trigger, IK type and solver
settings, filter, frame counts, model root frame),
which the evaluation tools read. Ctrl-C ends a run once the frame in hand is
written: the files keep every frame processed, `run_info.json` has
`"interrupted": true`, and the script exits with status 130. Only the discriminating knobs go in the
directory name; everything else is recorded there. Columns, units and frames are
detailed in [Outputs and the human model](outputs.md).

With `hand_estimator = "fah"`, offline runs follow the fingers too, from the fixed
cameras ([Hands and fingers](hands.md)). The folder's name does not say it: use `--out`
to keep a run with hands beside one without.

Useful flags:

```bash
--cameras 0 2          # use a subset; the first with a world pose is the reference
                       # a single camera works too (NLF's monocular 3D is used)
--out DIR              # write somewhere other than output/<participant>/<task>
--no-save              # visualise only
--landmarks DIR        # replay another pose estimator's landmarks instead of running NLF
                       # (docs/howto/pose-estimator.md)
```

A run prints the URL of its viewer at startup: the body and the landmarks in
3D, the cameras with their images and the landmarks projected into them, and
plots of the joint angles, the REBA score and each frame's status. The page
follows the run; move the **frame** slider, or press **Play**, to look back
through it, and take the slider to its end to follow again. Images are kept ten
times a second of the recording. Run from a terminal, the viewer stays open at
the end until Enter; from a script, it closes with the run. It is served on
this computer only, on port 8080 or the next free one: from another computer,
forward it over SSH (`ssh -L 8080:127.0.0.1:8080 <this computer>`).

<video controls preload="metadata" width="100%" src="assets/viewer/offline.mp4"></video>

([Download the video](assets/viewer/offline.mp4) if it does not play here. A recorded
run that has ended, played back from its start with Play.)

When the trial comes from a dataset (`--dataset/--participant/--task`), the
estimated body is drawn in the room it was recorded in, as COMFI's own example
viewer draws it: the floor, the force plates, and for
`RobotPolishing`/`RobotWelding` the table and the Franka Panda, which follows
its recorded joint states frame by frame. It is on by default (`viewer_scene`
in `settings.py`); whatever the dataset lacks is left out, and runs that are
not a dataset trial (`--trial-dir`, `--videos`) show the body, the landmarks
and the cameras alone. For example:

```bash
./rtcosmik offline --dataset /path/to/COMFI \
    --participant 1012 --task RobotWelding --no-save
# open the printed http://127.0.0.1:8080 URL
COMFI_ROOT=/path/to/COMFI python3 -m pytest tests/unit/viewer/test_comfi_scene.py
```

Fully explicit paths work for data outside the shorthand layout:

```bash
./rtcosmik offline \
    --cam-params CAL/S03 --trial-dir VIDEO/S03/Lifting --subject META/S03.yaml
```

## Compare against motion capture

One script does the whole evaluation: error tables, figures, and a 3D replay.
A single camera is supported - there is nothing to triangulate, so the metric
3D pose NLF regresses from that view is used directly.

```bash
# produce one run per setup (variant directories keep them apart)
for cams in "0" "0 2" "0 2 4 6"; do
  ./rtcosmik offline --dataset /path/to/COMFI \
      --participant 1012 --task Lifting --cameras $cams
done

# compare them all against mocap: tables, figures and the 3D view
./rtcosmik compare \
    --reference /path/to/COMFI/mocap/aligned/1012/Lifting \
    1cam=output/1012/Lifting/1cam_mhe_acados \
    2cam=output/1012/Lifting/2cam_mhe_acados \
    4cam=output/1012/Lifting/4cam_mhe_acados \
    --plots output/1012/eval_Lifting --viewer
```

Any labels work, so the same command compares IK methods instead of camera
counts:

```bash
./rtcosmik compare \
    --reference /path/to/COMFI/mocap/aligned/1012/Lifting \
    sbs=output/1012/Lifting/4cam_sbs \
    mhe=output/1012/Lifting/4cam_mhe_acados \
    --plots output/1012/eval_ik --viewer
```

`--viewer` replays the runs and the motion capture together, each as a posed
body with its markers, beside their REBA scores. Here the
[sample trial](getting-started.md), the motion capture in black and RT-COSMIK in
blue:

<video controls preload="metadata" width="100%" src="assets/viewer/comparison.mp4"></video>

([Download the video](assets/viewer/comparison.mp4) if it does not play here.)

Before anything is compared, the runs are **time-aligned** to the mocap. The
cameras are synchronised with each other but not with the mocap, so a single
offset covers them all: it is estimated per run by correlating the joint angles
with the reference's, and the median is applied to every modality. The
estimates and the applied lag are printed.

**Tables** print per-joint and per-marker error with one column per run, each
ending with the mean and median across all joints or all markers.

**Figures** (`--plots DIR`, which also receives `errors.csv` with the same
numbers for a spreadsheet):

| figure | shows |
|---|---|
| `joint_angle_rmse.png`            | error per degree of freedom, plus the mean over all joints |
| `marker_error.png`                | 3D error per marker, plus the mean over all markers |
| `joint_angle_trajectories.png`    | every joint angle over time, each panel captioned with its own RMSE |
| `marker_error_distribution.png`   | spread of marker error per modality |
| `freeflyer_error.png`             | the pelvis: position error per axis, with their mean, and orientation error |

The bar charts carry a bold `MEAN (all …)` row at the top, so a modality can be
judged as a whole before reading the per-item breakdown.

**3D replay** (`--viewer`) shows every modality at once, each drawn as the
human model it solved on, tinted with the colour it has in the tables and
figures, with its markers and its posture REBA score over time. Each run
records its calibrated model in `run_info.json`, so the body shown is the one
the IK used - no external model file is needed. The reference is drawn in
near-black, on the first run's body, with its markers: the ground truth being
compared against. Models are semi-transparent so overlapping bodies stay
readable. Open the URL it prints: its slider goes to any instant of the trial,
and **Play** plays it at its own speed. Run it from a terminal: the viewer
stays open until Enter. From another computer, forward its port over SSH, as
for a run.

Every modality keeps the same colour and label across the tables, the figures
and the 3D view, so a colour means the same thing everywhere.

`joint_angles.csv` uses the same column names and ordering as the reference, so
the two line up without renaming. The free-flyer needs one extra step:
RT-COSMIK's human model carries a fixed rotation on its root joint while the
reference URDF does not, so the two base frames differ. Each run records its
root placement in `run_info.json` and the comparison removes it before
reporting, so the free-flyer is compared like for like.

## Sweep several trials

There is no batch script; a shell loop does the job.

```bash
for p in $(ls /path/to/COMFI/videos); do
  for t in $(ls /path/to/COMFI/videos/$p); do
    ./rtcosmik offline \
        --dataset /path/to/COMFI --participant $p --task $t || echo "FAILED $p/$t"
  done
done
```
