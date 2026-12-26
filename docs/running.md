# Ways to run RT-COSMIK

RT-COSMIK runs on a recording or on live cameras, and a live run shows its
results in a browser or publishes them to ROS 2. **ROS never runs unless you
launch it**: you choose by the command you type, and no setting turns it on.

| To | Run | Watch in | ROS 2 |
|---|---|---|---|
| process a recorded trial | `run_pipeline.py --dataset ...` ([Recorded data](offline.md)) | the browser | no |
| track a person live | `run_pipeline.py --online` ([Live capture](live.md)) | the browser | no |
| track a person live, for a robot or any ROS software | `ros2 launch rtcosmik_ros start.launch.py` ([Publish to ROS 2](howto/ros2.md)) | RViz, or nothing with `use_rviz:=false` | yes |

`run_pipeline.py` is in `scripts/python/core/`. RT-COSMIK itself uses nothing
from ROS and runs on a computer that does not have it. The ROS node is a
separate package, in `ros2/rtcosmik_ros`, built only by those who need it; the
Docker image has ROS 2 Humble to build it with.

## What is the same with and without ROS

- **The estimate**: one pipeline takes the images to the joint angles, whichever
  command runs it.
- **The settings**: [`settings.py`](configuration.md) holds them all, the
  cameras and the person included.
- **The calibration** of the cameras ([Your own cameras](own-cameras.md)).
- **The recordings** of a live run: the same files, in `output/<no_trial>/`
  ([Recording](live.md#recording)).

## What differs between the two live runs

| | In the browser | With ROS 2 |
|---|---|---|
| Results go to | the page and the recordings | topics, TF, a URDF of the person, and the recordings |
| Cameras | `--cameras`, or `cameras` in `settings.py` | `cameras` in `settings.py` |
| The person | `--subject`, or `settings.py` | `settings.py` |
| Start and stop recording | the keys `s` and `q` | from the start, with `record_on_start = True` (the default) |
| Calibrate the model on a new person | the key `c` | the service `/rtcosmik/recalibrate` |
| Replay recordings as if live | `--online --replay DIR` | `replay_dir:=DIR` |
| The body's collision capsules | no | yes |

**Run one of the two at a time.** Each opens the cameras itself, and a camera
serves one program only: the second would stop, saying which camera is in use.
