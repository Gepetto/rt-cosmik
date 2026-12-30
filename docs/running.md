# Ways to run RT-COSMIK

RT-COSMIK runs on a recording or on live cameras, and a live run shows its
results in a browser or publishes them to ROS 2. **ROS never runs unless you
launch it**: you choose by the command you type, and no setting turns it on.

| To | Run | Watch in | ROS 2 |
|---|---|---|---|
| process a recorded trial | `./rtcosmik offline --dataset ...` ([Recorded data](offline.md)) | the browser | no |
| check the cameras and their calibration | `./rtcosmik preview cameras`, `landmarks` or `fused` ([Checking a rig](live.md#checking-a-rig)) | the browser | no |
| track a person live | `./rtcosmik live` ([Live capture](live.md)) | the browser | no |
| track a person live, for a robot or any ROS software | `./rtcosmik live --ros` ([Publish to ROS 2](howto/ros2.md)) | RViz, or nothing with `use_rviz:=false` | yes |

What a run does is set in one place, [`settings.py`](configuration.md): the
cameras, the person, the models, the solver, the hands, the recording. Edit it, run
`./rtcosmik setup`, which prepares what it selects, then any of these. An option
on the command line holds for that run only. `./rtcosmik` alone lists all the
commands, the calibrations included.

RT-COSMIK itself uses nothing from ROS and runs on a computer that does not have
it. The ROS node is a separate package, in `ros2/rtcosmik_ros`, which only
`--ros` builds, in about a second at each start; the Docker image has ROS 2
Jazzy for it. From a launch file of your own, include the package's
`start.launch.py` ([Publish to ROS 2](howto/ros2.md)).

`./rtcosmik` is a short script that calls those of `scripts/`, which can also be
run by themselves.

## What is the same with and without ROS

- **The estimate**: one pipeline takes the images to the joint angles, whichever
  command runs it.
- **The settings**: [`settings.py`](configuration.md) holds them all, the
  cameras and the person included.
- **The hands**, and a camera the person wears, once turned on in the settings
  ([Hands and fingers](hands.md)). The worn camera is for live runs only.
- **The calibration** of the cameras ([Your own cameras](own-cameras.md)).
- **The options** of a live run: `--cameras 0 2` and `--subject FILE` in place of
  the settings' cameras and person, and `--replay DIR`, recordings as if live.
- **The recordings** of a live run: the same files, in `output/<no_trial>/`
  ([Recording](live.md#recording)).

## What differs between the two live runs

| | In the browser | With ROS 2 (`--ros`) |
|---|---|---|
| Results go to | the page and the recordings | topics, TF, a URDF of the person, and the recordings |
| Start and stop the CSV files | the keys `s` and `q` | the service `/rtcosmik/record` |
| Calibrate the model on a new person | the key `c` | the service `/rtcosmik/recalibrate` |
| The body's collision capsules | no | yes |
| The fingers | drawn on the model | in the URDF, the joint states and TF ([The hands](howto/ros2.md#the-hands)) |

**Run one of the two at a time.** Each opens the cameras itself, and a camera
serves one program only: the second would stop, saying which camera is in use.
