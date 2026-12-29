# Inverse kinematics

RT-COSMIK fits its human model to the fused landmarks with one of two inverse
kinematics methods, chosen by `ik_type` in `settings.py`:

| `ik_type` | Method | When to use it |
|---|---|---|
| `"mhe"` (default) | Moving-horizon estimation: the model is fitted to the landmarks of the last `N` frames at once, under joint limits, with a smoothness cost. The newest pose is returned. | Always, unless you need the last millisecond. In the paper's evaluation on COMFI (29-DoF model), it was 1.4° more accurate than `"sbs"` for 1.7 ms more per frame. |
| `"sbs"` | Sample by sample: a damped quadratic program per frame, starting from the same first-frame fit as `"mhe"`. | Debugging, or a machine without a generated solver. |

The moving-horizon problem is

$$
\begin{aligned}
\min_{\mathbf{x}_j,\,\ddot{\mathbf{q}}_j}\;& \sum_{j=0}^{N-1} w_y\sum_{i}\big\|\mathbf{y}_{j,i}-\boldsymbol{\phi}_i(\mathbf{q}_j,\boldsymbol{\theta})\big\|^2
+ \sum_{j=0}^{N-1} w_x\big\|\mathbf{x}_j \ominus \bar{\mathbf{x}}\big\|^2 + \sum_{j=0}^{N-2} w_u\big\|\ddot{\mathbf{q}}_j\big\|^2\\
\text{s.t.}\;& \mathbf{q}_{j+1} = \mathbf{q}_j \oplus \dot{\mathbf{q}}_j\,dt,\qquad
\dot{\mathbf{q}}_{j+1} = \dot{\mathbf{q}}_j + \ddot{\mathbf{q}}_j\,dt,\qquad
\boldsymbol{\alpha}^- \le \boldsymbol{\alpha}_j \le \boldsymbol{\alpha}^+
\end{aligned}
$$

where $\mathbf{y}_{j,i}$ is tracked landmark $i$ at frame $j$ (all of them by
default; see [Tracking fewer landmarks](#tracking-fewer-landmarks)),
$\boldsymbol{\phi}_i$ the position of the same landmark on the model,
$\boldsymbol{\theta}$ the person's anthropometry, $\bar{\mathbf{x}}$ the
previous estimate and $\boldsymbol{\alpha}$ the joint angles. The weights
$(w_y, w_x, w_u)$ are `cost_weights` in `settings.py`, and the horizon is `N`.

The pelvis's orientation is a quaternion, set back to length 1 after every solve
(fatrop's problem also constrains it): at another length its rotation is
stretched, and the fit would use that to follow landmarks the model does not
reach.

## Shoulder branch

The shoulder's three angles, flexion $z$, abduction $x$ and rotation $y$ in that
order, describe its rotation twice: $(z, x, y)$ and
$(z + 180°, 180° - x, y + 180°)$ are the same arm orientation. Passing through
90° of abduction, the inverse kinematics can enter the second triple and be held
there by a flexion or rotation limit: the arm then stops following its
landmarks.

With `shoulder_reseed` (on by default), after every frame a shoulder
whose newest angle is within 3° of a limit is moved to its other triple, if that
triple fits the limits with the same margin over the whole horizon. With
`"mhe"` the whole window moves, and the abduction velocity and acceleration
change sign. A moved shoulder is then left alone for 0.5 s. The first-frame fit
is never moved.

The re-seed does not move the arm, but its three angles in `joint_angles.csv`,
and on ROS, jump to the other triple: for example from (179.5°, 150°, −45°) to
(−0.5°, 30°, 135°). Compare shoulder angles across such a jump as rotations, not
angle by angle. `shoulder_reseed = False` in `settings.py` turns it off.

## Tracking fewer landmarks

`keys_to_track_list` in `settings.py` names the landmarks the inverse
kinematics fits: by default, all 43 of `marker_names`. Leave out those your
recordings estimate poorly, or that a reference you compare against does not
have. The pose estimator still estimates every landmark: the model's scaling and registration
use them all, and `markers.csv` keeps its columns. Only the fit changes. The
list may not be empty, and it can name only landmarks of `marker_names`.

A joint with no tracked landmark on its segment or further down the chain is
free: nothing in the fit moves it. The calibration warns about such joints;
[lock](#locking-joints) them with `locked_joints`, or track a landmark beyond
them. The warning cannot see a joint that is only weakly observed, as in the
back example below.

The generated solver is built for every landmark of `marker_names` and gives
the untracked ones a weight of zero, so their positions have no effect on the
result. Changing `keys_to_track_list` therefore needs no regeneration.

### Examples

These are starting points, not validated configurations. Each removes the
listed landmarks from `keys_to_track_list` and locks the listed joints. The
figures compare each with the full set on the sample recording.

| Example | Landmarks left out | Joints to lock | Tracked |
|---|---|---|---|
| Without hand landmarks | `RTHU`, `LTHU`, `RMID`, `LMID`, `RPIN`, `LPIN` | `left_wrist_Z`, `left_wrist_X`, `right_wrist_Z`, `right_wrist_X` | 37 |
| Without head landmarks | `Nose`, `Head`, `REar`, `LEar`, `REye`, `LEye` | `middle_cervical_Z`, `middle_cervical_X`, `middle_cervical_Y` | 37 |
| Without back landmarks | `T11`, `T6` | `middle_thoracic_Z`, `middle_thoracic_X`, `middle_thoracic_Y` | 41 |
| Without hand or back landmarks | the 8 above | the 7 above | 35 |

- **Without hand landmarks**, the forearm's rotation (`elbow_Y`) rests on the two
  wrist landmarks alone. On the sample it moved by up to 55° (95th percentile).
- **Without head landmarks**, the other joints moved by less than 2° (95th
  percentile).
- **Without back landmarks**, C7 still observes the thorax, so there is no
  warning. But `T11` is the only landmark on the lumbar segment, so the trunk's
  bend is split between the lumbar and thoracic joints by little more than that
  segment's length. Without the thoracic lock, the thoracic and lumbar joints
  moved by up to 28° and 20° (95th percentile). With it, the whole bend goes to
  the lumbar joints, which moved by 7°.

For the first example, uncomment `keys_to_track_list` and `locked_joints` in
`settings.py` and edit them to read:

```python
    keys_to_track_list = [
        "RASI", "LASI", "RPSI", "LPSI",
        "C7", "T11", "T6", "RSHO", "LSHO", "RELB", "LELB", "RMELB", "LMELB", "RWRI", "LWRI", "RMWRI", "LMWRI",
        "RKNE", "LKNE", "RMKNE", "LMKNE", "RANK", "LANK", "RMANK", "LMANK",
        "R5MHD", "L5MHD", "RTOE", "LTOE", "RHEE", "LHEE",
        "Nose", "Head", "REar", "LEar", "REye", "LEye",
    ]
    ...
    locked_joints = ["left_wrist_Z", "left_wrist_X", "right_wrist_Z", "right_wrist_X"]
```

## Locking joints

`locked_joints` in `settings.py` names joints held at zero, for a marker set
that cannot observe them. With no landmark beyond the wrist, for example, the
wrist angles are free to absorb error and pass it up the arm. The names are the
model's joint names, listed in `rtcosmik.config_loader.MODEL_JOINTS`; an
unknown name is refused when the settings load. By default nothing is locked.

A lock narrows the joint's limits to ±0.0001 rad (0.006°) rather than to
exactly zero, because acados' interior-point QP needs a box with an inside. The
model keeps all its joints, so `joint_angles.csv` keeps its columns, and a
locked joint reads 0 within 0.0001 rad. The lock applies to the first-frame fit
and to both IK types.

Locking a joint that the landmarks do observe moves its motion into the joints
next to it. On the sample recording, locking the thorax and the wrists moved
the forearm rotation (`elbow_Y`) by up to 20° (95th percentile) and raised the
95th-percentile marker residual from 17 to 21 mm. Lock only what the landmarks
cannot observe.

The joint limits are not built into the generated solver: like the subject's
geometry, they are handed to it at calibration. Locking joints, or changing
which ones, therefore needs no regeneration.

## Recovery after a gap

A frame where no camera sees the person, or with a landmark none of them saw,
is lost: nothing is filtered or fitted. On the first frame after such a gap:

1. The landmark filter restarts from that frame, whatever the gap's length.
   Otherwise it would slide from where the person was to where they are, and
   the inverse kinematics would follow that invented motion.
2. The inverse kinematics steps on from its last pose, as on any frame.
3. If the pose it finds misses the tracked landmarks by more than
   `restart_residual` (root mean square, default 20 mm), it restarts on that
   frame, keeping the calibrated model: the calibration posture is moved onto
   the landmarks and settled there (`HumanSolver.start_trial`).
   `FrameResult.restarted` is then true, and the log says so.

What decides is whether the inverse kinematics followed, not how long the person
was lost: someone who stood still for three seconds needs no restart, someone
who walked for a tenth of a second may. On 431 simulated gaps in COMFI walking
and welding trials of three subjects, the rule restarted after 1 of the 117
gaps of one or two frames, and after most gaps during which the person walked.
Over the 40 frames after each gap, the frames more than 5° off fell from 1370
to 198. The threshold was set with the default moving-horizon solver and the
Butterworth filter, the default then.

A restart costs about 180 ms on its frame. Live, the camera frames that arrive
meanwhile are skipped, not queued. Two restarts are at least `restart_interval`
apart (default 1 s); a restart the interval withholds is logged as a warning,
and that frame keeps the stepped pose. With `restart_residual = None` the
inverse kinematics never restarts, and the filter still restarts after every
gap. A restart keeps the calibration, so it assumes the same person came back.

## Hands

With `hand_estimator = "fah"`, the model gains a chain of fingers under each
hand, 20 degrees of freedom a hand, and every inverse kinematics (`"mhe"` with
either backend, and `"sbs"`) fits them with the body, to FAH's 21 joints a hand ([Outputs](outputs.md#markerscsv)). The finger
angles are written after the body's ([Outputs](outputs.md#joint_anglescsv)).

- **The body goes to its hands first.** The pose estimator guesses how far a
  person is, and the fused body stands beside them. A hand two or more cameras
  see is where their rays meet, so all the landmarks are moved, before the
  filter, for the wrists to be there: the body by the mean of the two sides, each
  wrist and hand by its own, each elbow half-way. Each direction counts for what
  the cameras tell of it: two cameras close together correct sideways and hardly
  in depth. A camera whose hand is turned away from the other cameras' counts
  less: FAH draws a hand even where an object hides it. A hand fewer than two
  cameras see moves nothing, and a body whose hands are hidden goes back to
  where it was fused in a few seconds. It relies on the cameras' calibration
  where the person stands ([ADR-0009](https://github.com/Gepetto/rt-cosmik/blob/main/docs/adr/0009-the-body-is-moved-onto-the-hands-the-cameras-see.md)).
- **At the model's size.** The chain is sized from the person's height and sex, with
  FAH's proportions, the same for everyone: at a CT study's, its knuckles stood 15 to
  19 mm from where they were seen, instead of 6 to 10 (a lab recording). On each frame, a hand whose 21 joints were all seen is rebuilt at the chain's
  lengths, keeping the directions FAH gave its bones, with its wrist where it was
  seen. FAH's lengths vary from frame to frame and from FAH's hand to the
  person's: fitted as they are, they curl or stretch the fingers.
- **A thumb on a finger stays on it.** Fingers of slightly other lengths, bent alike,
  do not meet: a thumb that touched a finger's tip would miss it by 7 to 10 mm. Below
  5 cm from a fingertip, and fully below 2.5 cm, the thumb goes where it was seen
  from that tip, and in the moving-horizon problem both tips weigh up to 13 times
  more: it misses by 2 to 3 mm (a lab recording). FAH itself has tips that touch
  2 to 2.5 cm apart, and the model shows them so, unless a worn camera tells the touch.
- **Tips seen to touch meet.** In a worn camera's image, a thumb touches the finger whose
  tip is under 4 to 6.5 cm from its own in space, near it in the image too, and not
  curled as in a fist. The moving-horizon problem then holds the two tips 8 mm apart,
  as when the pads meet, by a term of its own, and the thumb and the finger are first
  turned towards each other from their base, so that the last joint does not bend alone.
  Not while FAH's contact head says the hand is on an object: the fingers hold it, not each
  other. The sample-by-sample IK has no such term.
- **The forearm rolls with the hand.** The wrist cannot turn about the forearm's
  axis, so the hand also tells the forearm's rotation, better than the body's
  two wrist landmarks, a few centimetres apart. While the hand is seen, it places
  the wrist, and those two weigh in the fit what the hand does not: 0 once
  it weighs fully, 1 when it is not seen.
- **The body's hand landmarks weigh less.** `THU`, `MID` and `PIN` sit on the
  fingers, on a hand the body model keeps flat, and bend it. While the hand is
  seen they weigh a tenth; when it is not, they weigh fully.
- **Weighed where seen.** In the moving-horizon problem, a hand's markers weigh
  nothing at the frames of the horizon that did not see the hand. Once no frame
  of the horizon saw it, its fingers keep their last angles.
- **Weighed in, and out.** A hand seen again weighs `k / 16` (0.4 s at 40 fps) at the
  `k`-th camera frame since, processed or not, so the fingers ease to where FAH now puts them instead of
  jumping there. On a lab recording, over 82 returns of a hand, the largest
  change of its finger angles from the last frame it was seen to the first frame
  back fell from 72° to 46° (90th percentile 40° to 22°).
  A hand lost keeps its last shape, at the model's wrist, and loses its weight by
  the same steps; seen again before that, it goes on from the weight it had. A
  hand in plain view is often lost for a few frames: on a lab recording,
  the palm of the hand most often lost turned by more than 15° in a frame 11
  times per 1000 frames instead of 36.
  The sample-by-sample IK has no weights: it is given the hand that fraction of
  the way from the model's hand to the measured one, the body's hand landmarks
  their weight of it, and the two wrist landmarks until the hand counts fully.
- **Calibration** fits the body as without hands. The fingers start from the
  hand flat (all angles 0) and settle over the first two seconds.

With hands, a short horizon: the fingers make the problem much longer to solve.
Live, on a lab recording of two cameras, the inverse kinematics took 4.3 ms a
frame at `N = 2` (the `"budget"` preset) and 38 ms at `N = 10`, where the
pipeline kept 38 % of the camera frames instead of all of them
([Throughput](throughput.md#presets)). The solver warns at `N` above 2 and
still runs.

The hands also move the body: its wrist and forearm angles are fitted to the
hands too. Against COMFI's motion capture (six trials, 12 forearms, the
`"budget"` preset), the forearm's pronation was 20° median RMSE against 56°
without hands, the wrist's flexion 9° against 16°, and its radial and ulnar
deviation 15° against 11°. The deviation is the one that gets worse: about 6° of
it is a difference of definition, the hand pointing to the middle finger's
knuckle here and midway between the index and little fingers' in COMFI. COMFI's motion capture has no finger markers, so the finger angles
themselves are not validated; the accuracy of [Accuracy](accuracy.md) is the
body's, without hands.

## Backends

`mhe_backend` picks the solver of the moving-horizon problem:

- `"acados"` (default): one real-time iteration per frame (`SQP_RTI`), warm-started
  from the previous solution.
- `"fatrop"`: an interior-point solver, the reference the acados backend is
  compared with (`tests/benchmark/benchmark_mhe_ik_backends.py`).

## Generating the solver

Only for `ik_type = "mhe"`. Like the detector engines, these are compiled
artefacts: generated once, gitignored, never committed. `./rtcosmik setup`
generates the one `settings.py` selects, when the present one no longer matches;
by hand:

```bash
python3 scripts/python/core/run_ocp_codegen.py                 # everything
python3 scripts/python/core/run_ocp_codegen.py --backend acados --profile realtime
python3 scripts/python/core/run_ocp_codegen.py --check         # up to date?
```

Output goes to `ocp/<backend>/<profile>/N<N>/`, one per horizon: by default the
script generates both presets' (N = 10 and N = 2; `--preset` picks one). With
`hand_estimator` set, it also generates the model with the hands' chains, under
`ocp/hands/<backend>/<profile>/N<N>/`: about 40 s for an acados artefact, 90 s
for a fatrop one at N = 2, but 27 min and 15 GB of memory at N = 10. Expect
~55 s per acados artefact and ~4 min per fatrop one, which compiles a 26 MB C
file.

The optimal control problem is parameterized by the subject's geometry (segment
lengths and marker offsets), so **one generated solver serves every person**:
calibrating a new subject sets parameters in under a millisecond instead of
recompiling for 20-40 s mid-session. The joint limits and the weights of the
tracked landmarks are set the same way, so [locked joints](#locking-joints) and
[fewer landmarks](#tracking-fewer-landmarks) use the same solver. Generation
needs no subject data at all, only the model's topology, which is the same for everybody.

Each artefact carries an `ocp_manifest.json` recording what it was built from.
The pipeline refuses to load one that no longer matches your configuration, and
names what changed. Re-run after changing the estimated landmarks
(`marker_names`), `N`, the model, or the marker-to-joint mapping, plus `fs` for
acados, which bakes the timestep into its dynamics (fatrop takes it at runtime).
`--check` answers this and is what CI should call.

## Speed/accuracy profile

`settings.mhe_profile` picks the solver configuration:

| | per-frame solve (median / p95 / max) | marker RMSE |
|---|---|---|
| `realtime` (acados `SQP_RTI`) | 4.9 / 5.9 / 8.7 ms | 1.02 mm |
| `accurate` (acados `SQP`, 10 iterations, tol 1e-6) | 12.3 / 43.2 / 45.8 ms | 1.03 mm |

Measured over 120 frames of real data, on the full model (43 configuration
variables: 36 joints and the free flyer), N=10. `realtime` bounds the
per-frame cost: plain `SQP` has the same median but a 130-210 ms tail on hard
frames, which breaks a 40 fps budget. The two agree on marker fit to 0.01 mm, and
`realtime` is marginally *smoother* frame to frame, so it is the default.

The profile is baked into the generated code, so switching it needs a
regeneration; `--check` will say so.
