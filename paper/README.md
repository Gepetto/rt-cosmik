# Reproducing the paper's results

This folder reproduces the numbers of the paper from the public COMFI dataset, with
the toolbox of this repository. Everything outside `paper/` is the toolbox as
released: the pose estimation front end, fusion, filter, calibration, inverse
kinematics, the camera calibration tools and the ROS 2 package. This folder adds
only what the evaluation needs: COMFI's layout and participant folds, the
motion-capture reference, the scoring, and the paper's configuration.

## Where the numbers can differ from the published ones

The published numbers were computed with an earlier version of this toolbox. Two of
its changes since then move them:

- **The thoracic joint's placement**, corrected since for worlds whose up direction
  is not a positive axis. On COMFI (z up) the joint moves by about 3 mm and the
  whole-body error of Table I by a few hundredths of a degree. The scripts here use
  the formula of the published numbers by default (`rtcosmik_paper/thorax.py`), so
  that they give those numbers; `--release-thorax` runs the toolbox's own.
- **The inverse kinematics' problem**, now built for all 43 landmarks with the
  untracked ones weighted out (so that one compiled solver serves any set of
  tracked landmarks), where the published runs built it for the tracked ones only.
  Both give the same angles to 1e-12 rad wherever the solver converges, which is
  every run but some of NLF-2D with two cameras: there the triangulation is
  ill-conditioned on some trials, the solver's QP fails, and the two problems part
  ways. This is kept as the toolbox has it. NLF-2D with two cameras differs on 4
  (2S) and 15 (2F) of the 108 trials; in Table I, the 2F row's whole-body error is
  22.02 (8.45) instead of 22.11 (8.35), three cells of the 2S row change in the
  last digit, and no statistic of the paper changes.

Every other number of Table I and of its statistics comes out as published.

## Setup

1. Install the toolbox as `docs/installation.md` describes (or use its Docker image).
2. Download COMFI. The scripts read its `metadata/`, `cam_params/`,
   `mocap/aligned/`, `mmpose/output/`, `robot/` and `videos/` (timestamps) folders;
   pass its root as `--dataset`.
3. For the second dataset, download OpenCap's laboratory validation set with its videos
   (`LabValidation_withVideos`).

Every command below runs from the repository's root, on the CPU.

## What is reproduced

| Result | Command | Time |
|---|---|---|
| The reference: motion capture through the toolbox's model and IK | `python3 paper/scripts/reference.py --dataset COMFI` | 4 min on 8 cores |
| Table I's runs, scored per trial | `python3 paper/scripts/table1.py --dataset COMFI --views VIEWS --compare` | 55 min on 8 cores |
| Table S1's variants, scored per trial | `python3 paper/scripts/tableS1.py --dataset COMFI --views VIEWS --compare` | 3 min per variant on 8 cores |
| The posture-only REBA of each run against the reference | `python3 paper/scripts/reba.py` | 15 min |
| The distance from each hand to the robot's end effector | `python3 paper/scripts/hand_distance.py --dataset COMFI` | 5 min on 8 cores |
| The second dataset: Tables S2 and S3, its numbers in the text | `python3 paper/scripts/opencap.py sync`, then `reference`, `replay`, `report` (`--dataset OPENCAP --views VIEWS`) | 7 min on 8 cores |
| NLF-3D (4 cameras) from views estimated with TensorRT, per view and with tiled detection | `python3 paper/scripts/table1.py --dataset COMFI --views VIEWS_TRT --arms h_trt_1e`, and `--views VIEWS_TRT_TILED --arms h_trt_tiled_1e` | 9 min each on 8 cores |
| The fusion rules under lost views and outliers (Section S-II) | `python3 paper/scripts/robustness.py --dataset COMFI --views VIEWS` | 45 min on 8 cores |
| How well NLF's uncertainty predicts each view's error | `python3 paper/scripts/sigma_reliability.py --dataset COMFI --views VIEWS` | 30 s on 8 cores |
| Calibration from a walking person, and the sensitivity to the extrinsics (Section S-III) | `python3 paper/scripts/calibration.py calibrate --dataset COMFI --walks WALKS --views VIEWS`, then `replay` and `perturb` (`--dataset COMFI --views VIEWS`), `hand_distance.py` on their runs, `report` | 85 min on 8 cores |
| The same on the second dataset | `python3 paper/scripts/opencap_calibration.py calibrate --dataset OPENCAP`, then `replay --views VIEWS`, `report` | 5 min on 8 cores |
| Fig. 5: joint-angle traces of one participant | `python3 paper/scripts/fig_traces.py` (after `table1.py` and `reference.py`) | seconds |
| Table I, the error per joint and per task, the TensorRT comparison, Table S1, the One-Euro setting of each fold, Table S8, Tables S5 to S7 (REBA and distance), and every statistic | `python3 paper/scripts/tables.py` | seconds |

`tables.py --results paper/results/table1` gives the same tables and statistics from
the published per-trial scores, without running anything (the REBA and distance
tables then come from the published summaries in `results/applications`).

The REBA is the paper's posture-only REBA (`rtcosmik_paper/reba_posture.py`), kept here
as evaluation code. The toolbox's own live REBA (`reba.csv` of its runs) is a later
revision of the method: it adds the thoracic side bending, trunk rotation and the
wrist, takes "up" from the neutral trunk axis, and does not score its neutral frames,
so it gives other numbers.

`table1.py` runs, on each of the 108 trials, and scores against the reference:

- **NLF-3D** (4, 2S, 2F and 1 camera): the NLF landmarks of each view
  (`VIEWS/<participant>/<task>.npz`), replayed through the toolbox's offline
  pipeline: fusion of the views' metric 3D landmarks, filter, inverse kinematics;
- **NLF-2D** (4, 2S, 2F): the same views' pixels, triangulated by the toolbox's
  weighted DLT, then the same pipeline;
- **RTMPose + LSTM** (4 cameras), the baseline: COMFI's RTMPose keypoints,
  triangulated, filtered, completed by OpenCap's LSTM marker augmenter on the last
  30 frames, then the toolbox's inverse kinematics (`rtcosmik_paper/baseline.py`).
  OpenCap's models (Apache-2.0), converted to ONNX, are in
  `rtcosmik_paper/models/augmenter` (`NOTICE.md`);
- NLF-3D on the cameras Fast SAM 3D Body was run on, which the statistics compare
  with Fast SAM. Fast SAM's own runs are given as their published scores only
  (`results/table1/fastsam_*.csv`).

With `--compare` the per-trial scores are set beside the published ones
(`results/table1/`). Outputs go to `output/paper/`: the runs in the toolbox's own
format (`docs/outputs.md`); per run, one row of scores per trial in
`results/<run>.csv` and one per scored degree of freedom in `results/<run>_per_dof.csv`.

`tableS1.py` replays the same views as NLF-3D with four cameras, one thing changed per
variant (`rtcosmik_paper/variants.py`): per-frame inverse kinematics, the horizon N
(3 to 20), no filter, Butterworth filters, the One-Euro filter's 20 settings, the
weights of the moving-horizon problem, inverse-variance fusion. Two need what the
toolbox has no setting for, and run under a hook of this folder
(`rtcosmik_paper/protocol.py`): without filter, the toolbox's filter is replaced by a
pass-through; with another state weight w_x, the first frame is fitted with the
proposed weights and tracked with the variant's, so that every variant starts from
the same fit, as Table S1 says. Some runs are given as their published scores only,
and the tables say so wherever they use them: N = 1 (the toolbox's solver needs at
least two nodes), the per-frame inverse kinematics with its own first-frame fit (one
member of the statistics; the toolbox's per-frame IK starts from the shared fit,
which is Table S1's row), the fusion rules weighted by reprojection error (the
toolbox no longer has them), and Fast SAM 3D Body's runs (Table S8).

`opencap.py` runs the second dataset as the paper did: the five cameras of each trial
synchronised on their landmarks and the video clock set on the motion capture's
(`sync`), the motion capture through the toolbox's model and IK (`reference`), NLF-3D
with five, three and two cameras (`replay`), calibrated on each subject's static
trial, and the scores beside OpenCap's own released results (`report`).
`report --published` writes the same tables from the published scores
(`results/opencap`).

`fig_traces.py` draws Fig. 5 from the runs of `table1.py` and the reference, on the
participant the published per-DoF scores choose (`--per-dof output/paper/results` to
choose from the rerun's). With matplotlib 3.5.1 and the Liberation Sans font it gives
the published figure pixel for pixel. The other figures (the marker sets, the
representative postures of Fig. 4, the setups) are illustrations, not results, and are
not regenerated here.

`robustness.py` replays the views of NLF-3D with four cameras under each fusion rule
of the toolbox (equal-weight mean, inverse-variance mean, median), clean, with views
dropped for stretches of frames, and with one limb of one view displaced. The levels
are chosen on the participants of folds 0 and 1 and reported on the twelve others
(`rtcosmik_paper/robustness.py`). `sigma_reliability.py` compares each view's landmarks
with the motion-capture markers, frame by frame, beside NLF's uncertainty for them.
The published runs of both also fused under a weighted median, which the toolbox no
longer has: those columns are given as published (`results/robustness`,
`results/sigma_reliability`). `robustness.py --published` writes the study's summary
from the published scores.

`calibration.py` calibrates the cameras from each participant's walking recordings with
the toolbox's calibration from a walking person (`rtcosmik.calibration.human`), compares
the extrinsics with COMFI's, then replays the six tasks under that calibration and
under COMFI's with cameras 2, 4 and 6 turned or moved at random
(`rtcosmik_paper/calibration_study.py`). Its distance from each hand to the robot is
`hand_distance.py --out output/paper/calibration --reference output/paper/reference
--runs calib_human rot_0.5 rot_1 rot_2 rot_5 shift_10 shift_20 shift_50 shift_100`.
`opencap_calibration.py` does the same on the second dataset: each walking trial is
calibrated from the subject's other walking trials and replayed under that
calibration. `report --published` writes either report from the published results
(`results/calibration`, `results/opencap_calibration`).

The NLF landmarks were estimated once per trial and camera, with the landmark map
of the participant's fold, fitted on the other folds' participants; `WALKS` holds
those of COMFI's walking recordings, `VIEWS_TRT` and `VIEWS_TRT_TILED` those estimated
with TensorRT. `scripts/views.py` estimates them from COMFI's videos with the
toolbox's front end and the fold maps (`config/landmark_maps/`), on a GPU
(`--backend tensorrt`, `--detection tiled` for the TensorRT comparison). The
recorded ones were estimated with an earlier version of the front end, so views
estimated anew may differ slightly from them; the recorded ones give the published
numbers. Those of participant
1012's six trials are in `views/` (40 MB), so that a run can be checked on the CPU
against the published scores:

    python3 paper/scripts/reference.py --dataset COMFI --participants 1012 --tasks Lifting
    python3 paper/scripts/table1.py --dataset COMFI --views paper/views --trials 1012/Lifting --compare

The 108 trials' estimates (700 MB for each estimator) are too large for this
repository.

## What is not regenerated here

- **The timings** (Section IV-H, Table S4, Section S-V): they were measured on the
  machines the paper names, and depend on them. The toolbox reports its own timings
  in a live replay (`docs/live.md`, "Reading the timings").
- **Fast SAM 3D Body's runs**: given as their published scores (`results/table1/fastsam_*`);
  they were computed from Fast SAM's own export of COMFI, outside this toolbox.
- **The fusion rules the toolbox no longer has** (weighted by reprojection error, the
  weighted median): given as their published scores.
- **The figures other than Fig. 5**: illustrations, as published.

## The paper's configuration

`rtcosmik_paper/settings/comfi.py`, a toolbox settings file:

- the 35 landmarks the RTMPose + LSTM baseline also produces are tracked, and the
  7 degrees of freedom it cannot observe (thorax, wrists) are locked: every row of
  Table I is scored on the same 29 degrees of freedom;
- equal-weight fusion of the views; the One-Euro filter (2 Hz, beta 15);
- moving-horizon IK on acados, horizon 7, weights 1, 1e-3, 1e-5, with the shoulder re-seed.

The toolbox attaches all 43 of its landmarks to the model; the 8 the paper does not
track get stand-in positions built from tracked ones (`rtcosmik_paper/landmarks.py`).
They are not tracked, so they do not change the joint angles (`tests/test_parity.py`).

## Scores

Each run is scored against the trial's reference (`rtcosmik_paper/scoring.py`): the
causal error removes only the trial's clock offset (`config/clock_offsets.json`), so
the pipeline's own lag counts as error; the aligned error removes the lag that best
lines up the knee flexion. Shoulder angles are compared in their nearest branch.

## Tests

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest paper/tests

On 60 frames of one trial (`tests/fixtures/`, cut from COMFI), the reference and the
four-camera NLF-3D, NLF-2D and baseline runs equal the joint angles of the paper's
own runs to 1e-9 rad; from the published scores, Tables I, S1 and S8, the One-Euro
setting of each fold and the statistics give the paper's values. The first run compiles the solvers, about a minute each.
