# Changelog

## 1.5.0 (not released yet)

RT-COSMIK now follows the hands, down to the fingers, and one command, `./rtcosmik`, sets
up, calibrates and runs everything.

### New

- **Hands and fingers, on by default.** [FAH](https://github.com/noahcao/FAH) finds the
  hands in each camera's image, and the inverse kinematics fits 20 finger angles a hand
  with the body, at the proportions of the person's hands. The viewer, the CSV files and
  ROS have them ([Hands and fingers](docs/hands.md)). FAH's weights are for non-commercial
  use only: `hand_estimator = None` goes without them.
- **A camera the person wears**, on the head or the chest (`worn_camera`), sees the fingers
  from close. The wand's marker, left in the scene, locates it, and the scene itself when
  the marker is out of its sight ([Live capture](docs/live.md)).
- **A thumb that touches a finger** in the worn camera's image touches it on the model.
- **One command, `./rtcosmik`**: `setup`, `sample`, `calibrate`, `preview`, `live`,
  `live --ros`, `offline` and `compare`. The scripts it calls still work by themselves.
- **ROS 2:** the fingers in the URDF and in `/rtcosmik/joint_states`, the measured hands on
  `/rtcosmik/hand_markers`, the service `/rtcosmik/record`, the launch options `cameras`
  and `subject`, and RViz following the person.
- **The viewer** draws the fingers, has a close-up of the hands, and can look from the worn
  camera.

### Better

- **Joint angles** are 10.2° from motion capture, for 10.7° without the hands, on 36 COMFI
  trials; mostly in how the forearms turn ([Accuracy](docs/accuracy.md)). Markers are at
  58 mm for 56, the pelvis at 27 mm for 24, and the angles have 2.4 times the jitter from
  frame to frame.
- **Smoothing:** a One-Euro filter replaces the low-pass one: 42 % less jitter for the body,
  and less lag, at the same accuracy.
- **Collision body:** the capsules stand 2 to 3 cm off the limbs of a person half out of the
  image, for 9 to 10.
- **A run that cannot start** says why in one line, with the command to run. Values that no
  run can use are refused in `settings.py`, by name, and so is a calibration made on images
  of another size.
- **The log warns** when the cameras are slower than `fs`, and when the model goes on missing
  the landmarks.

### Fixed

- The pelvis could turn over, or drift from its landmarks, with the `"budget"` preset.
- An offline run could end early on a busy computer, and still report success.
- In replays and offline runs, a camera that had missed images fell behind the others.
- When a live run skipped images, the smoothing lagged more than twice as much.
- `compare` could align a run with the wrong moment of the motion capture.
- Ctrl-C could leave a live run hanging, with the cameras still on.
- The sample's camera poses, as supplied with COMFI, were 2 to 4 cm off at the person. They
  were fitted again (`sample-data-v2`).

### To do when upgrading from 1.0.0

1. **Build the image again** (`docker/run.sh --build`). It is now Ubuntu 24.04 with ROS 2
   Jazzy, Python 3.12, NumPy 2, CUDA 13.2, PyTorch 2.15, TensorRT 10.16, OpenCV 5.1,
   Pinocchio 4.2 and CasADi 3.8.
2. **Run `./rtcosmik setup`**: it builds again the engines and the solvers, as those of 1.0.0
   do not fit this version. It also downloads FAH's files, unless `hand_estimator = None`.
3. **Check `settings.py`.** These defaults changed:

   | Setting | 1.0.0 | 1.5.0 |
   |---|---|---|
   | `hand_estimator` (new) | | `"fah"` |
   | `preset` | `"standard"` | `"budget"`, so `N = 2` and `detection_trigger = "when_lost"` |
   | `filter_type` | `"lowpass"` | `"one_euro"` |
   | `one_euro_beta` | `0.0` | `5.0` |

   `record_hotkeys` is gone: remove it. The terminal's keys always work.
   To run as before: `hand_estimator = None`, `preset = "standard"` and
   `filter_type = "lowpass"`.
4. **Update what reads the results.** With the hands, `joint_angles.csv` has 40 more angles
   and `markers.csv` 42 more points, after the body's, and `/rtcosmik/joint_states` has the
   finger joints.
5. **Update what reads the collision body on ROS.** It has 14 capsules for 20. The arms keep
   ids 0 to 5 and the others are renumbered. `/rtcosmik/collision_pose/trunk` replaces the
   topics of the shoulders, thorax, abdomen and pelvis.
6. **Update your scripts.**
   - `run_cameras.py`, `run_pose_estimation.py` and `run_triangulation.py` are now
     `./rtcosmik preview cameras`, `landmarks` and `fused`.
   - `load_camera_parameters` and the other calibration readers moved from
     `rtcosmik.camera.cam_utils` to `rtcosmik.calibration.files`.
   - `rtcosmik.pipeline.pipeline` is gone: see `rtcosmik.pipeline.live_session`.

### Known limits

- With four cameras and the hands, a live run keeps 62 % of the images on an RTX 4500 Ada;
  with two cameras, or one and a worn one, all of them
  ([Throughput](docs/throughput.md)).
- 3 m from the cameras, a hand is some 40 pixels wide: wrists and forearms shake more.
- The finger angles were never compared with a precise reference.
- Touches between the thumb and a finger were checked on recordings only, not yet live.
  When the fingers move fast, the wrong finger may be taken.

## 1.0.0 (15 December 2026)

The pose of a person from several webcams, live or recorded, as 36 joint
angles, landmarks, a posture REBA score and a collision body, in a browser or on ROS 2.
