# Reproducing the paper's results

This folder reproduces the numbers of the paper from the public COMFI dataset, with
the toolbox of this repository. Everything outside `paper/` is the toolbox as
released: the pose estimation front end, fusion, filter, calibration, inverse
kinematics, the camera calibration tools and the ROS 2 package. This folder adds
only what the evaluation needs: COMFI's layout and participant folds, the
motion-capture reference, the scoring, and the paper's configuration.

## One difference from the toolbox

The published numbers were computed before one correction to the toolbox's human
model: the placement of the thoracic joint, which used to be right only when the
world's up direction is a positive axis. On COMFI (z up) the joint moves by about
3 mm and the whole-body error of Table I by a few hundredths of a degree. The scripts
here use the formula of the published numbers by default
(`rtcosmik_paper/thorax.py`), so that they give those numbers; `--release-thorax`
runs the toolbox's own.

## Setup

1. Install the toolbox as `docs/installation.md` describes (or use its Docker image).
2. Download COMFI. The scripts read its `metadata/`, `cam_params/`,
   `mocap/aligned/` and `mmpose/output/` folders; pass its root as `--dataset`.

Every command below runs from the repository's root, on the CPU.

## What is reproduced

| Result | Command | Time |
|---|---|---|
| The reference: motion capture through the toolbox's model and IK | `python3 paper/scripts/reference.py --dataset COMFI` | 4 min on 8 cores |
| Table I, NLF-3D rows (4, 2F, 2S, 1 camera) | `python3 paper/scripts/table1_nlf.py --dataset COMFI --views VIEWS --compare` | 25 min on 8 cores |

`table1_nlf.py` replays the NLF landmarks of every trial (`VIEWS/<participant>/<task>.npz`)
through the toolbox's offline pipeline, in each camera configuration, scores each
run against the reference, and with `--compare` sets the per-trial scores beside
the published ones (`results/table1/`). Outputs go to `output/paper/`: the runs in
the toolbox's own format (`docs/outputs.md`), and one row of scores per trial in
`results/<configuration>.csv`.

The landmarks were estimated once per trial and camera by NLF, with the landmark map
of the participant's fold, fitted on the other folds' participants. Estimating them
from COMFI's videos needs a GPU.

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

On 60 frames of one trial (`tests/fixtures/`, cut from COMFI), the reference and a
four-camera run equal the joint angles and landmarks of the paper's own runs to
1e-9 rad. The first run compiles the solvers, about a minute each.
