# Your own cameras

From a rig of webcams to joint angles, live. This one-minute video shows the
whole setup: placing the cameras, calibrating them, setting the world frame,
and two operators tracked live next to a robot.

<video controls preload="metadata" width="100%" src="assets/how_to_setup.mp4"></video>

([Download the video](assets/how_to_setup.mp4) if it does not play here.)

## What you need

- **A computer** running Linux, with an NVIDIA GPU. 40 Hz with four cameras was
  measured with an RTX 4500 Ada and an Intel i9-14900K.
- **One to four USB webcams** streaming 1280×720 MJPEG at 40 fps. Other
  resolutions and rates work after setting `width`, `height` and `fs` in
  `settings.py`, and regenerating the solver (its time step depends on `fs`).
- **For calibration**, a printed checkerboard, and a wand (an ArUco marker on a
  stick) to set the world frame.

## 0. Install

Steps 1 and 2 of the [Quick start](getting-started.md): the container, the
models and the solver.

## 1. Place the cameras

Frame the whole working area in every view: `run_cameras.py` shows every
attached camera's live image in the viewer, at the URL it prints (Ctrl-C
stops):

```bash
python3 scripts/python/core/run_cameras.py
```

Then place the cameras for what you measure (from the paper's evaluation; see
[Accuracy](accuracy.md#deployment-guidelines)):

- **Joint angles only**, for ergonomics: one camera is almost as accurate as
  four.
- **Positions in the room**, for distances to a robot: put cameras on opposite
  sides of the workspace. Two facing cameras come close to four, whereas two
  cameras side by side double the position error.

## 2. Calibrate them

Calibration is part of the toolbox. Set the checkerboard (`checkerboard_rows`,
`checkerboard_columns`, `checkerboard_square_size`) and the wand
(`wand_marker_size`, `wand_tip_offset`, and `wand_marker_id` when other ArUco
markers are in view) in `settings.py`
(see [Configuration](configuration.md#calibration)). Then, in the container:

```bash
# checkerboard: each camera, then the camera pairs
python3 scripts/python/calibration/calibrate_cameras.py --cameras 0 2 4 6
# wand: the world frame on the floor (add --robot to put it at the robot base)
python3 scripts/python/calibration/set_world_frame.py --cameras 0 2 4 6
```

Both show every camera in a window: capturing needs a display. Move the
checkerboard slowly through the working area and hold it still for a moment in
each place: each time it is still somewhere new, one image per camera is saved
by itself, and the views flash green. Bars on each view show how well the board
has covered it: across (X), up and down (Y), close (Size) and tilted (Skew).
Bring the board close to each camera and tilt it to fill them. Keep it visible
to both cameras of each adjacent pair: cameras are paired in the order given,
and a pair is calibrated from at least 6 views seen by both, 15 to be enough.
The window and the terminal say when there are enough views; `q` finishes. A
capture replaces the previous capture's images of its cameras. A single camera
gets its intrinsics only.

Then, in `set_world_frame.py`, point the wand at each position of the world
frame in turn, and hold it still there for 2 seconds: a bar fills meanwhile,
moving restarts it, and the position is saved with a green flash and a beep
from the terminal. Then move to the next one, which the window names. The
capture ends with the last position (`q` stops it before). The positions, in
order:

- on the floor: the origin, a point along x, and a point of the floor on the
  y side;
- with `--robot`: two points on opposite sides of the base, whose middle is the
  origin (y points towards the first), then two points whose middle is behind
  the base on its x axis.

The calibration is written to `config/cam_params/`, where RT-COSMIK reads it.
Only the first camera gets a world pose; the others are placed from it through
the camera pairs. `set_world_frame.py` prints where that camera is in the world
and saves `world_frame_check.png`, the world axes drawn in each view: check
both against the room. The images are kept in `output/calibration/`; add
`--from-images` to calibrate from them again, and `--no-show` to leave out the
other windows.

`calibrate_cameras.py` records the USB port behind each camera in
`cameras.yaml`, and both scripts find the cameras by it, as live runs do: after
recabling or a reboot, `set_world_frame.py` still pairs each view with its own
intrinsics, and calibrating some cameras again (`--cameras 2`) takes the same
cameras and keeps the others' entries.

### Without a checkerboard: from a person walking

When a checkerboard cannot be shown to two cameras at once, for instance cameras
that face each other across the workspace, the cameras can be placed from one
person walking through the working area for about a minute. Show the board to
each camera in turn for its intrinsics, then calibrate from the walk:

```bash
# checkerboard: each camera on its own
python3 scripts/python/calibration/calibrate_cameras.py --cameras 0 2 4 6 --no-pairs
# the person walks across the area; 'q' or Ctrl-C finishes
python3 scripts/python/calibration/calibrate_from_human.py --cameras 0 2 4 6
```

The terminal says every couple of seconds how far the person has walked, and
when it is enough to calibrate; a walk that does not cross the area is refused.
The walk's landmarks are saved to `output/calibration/walk.npz`
(`--save-landmarks`), and `--from-landmarks` solves from them again, without
the cameras or the GPU. The cameras and a world frame are written into
`config/cam_params/` (`--cam-params`), replacing its camera pairs and world
frame: z up from the floor, x along the first camera's viewing direction,
origin on the floor under that camera. Run `set_world_frame.py` afterwards for
another world frame.

A recording synchronized frame by frame, as a dataset's videos are, can stand
in for the live cameras: `--videos <dir>` reads its `camera_<id>.mp4` frame by
frame, and `--replay <dir>` plays them through the live path, as when testing
a rig (`q` or Ctrl-C finishes once they end). RT-COSMIK's own live recordings are not synchronized that way: calibrate
from the live cameras rather than from them.

This calibration is for joint angles. On COMFI, with the default settings, three
participants were each calibrated from their circular walk, then two of their
tasks were replayed under both calibrations: the joint angles were as accurate
as with the dataset's calibration (10.44° against 10.50°), but the markers were
84 mm off instead of 53 mm, and the pelvis 75 mm instead of 37 mm. Cameras
0.8 m apart were placed within 2° and 6 cm of the dataset's calibration, cameras
5.4 m apart within 2.3° and 22 cm, and the floor within 2° and 6 cm. For
positions in the room, or distances to a robot, use the checkerboard and the
wand.

Camera ids are the `/dev/video<id>` numbers when you calibrate; the
calibration also records which USB port each camera is on, so a recabled rig is
recognised later (see [Live capture](live.md#which-cameras-are-used)). The
format of the calibration is described in
[Data format and camera conventions](data-format.md).

## 3. Say who is in front of the cameras

Set `human_height` (m), `human_weight` (kg) and `human_gender` (`'m'` or `'f'`)
in `settings.py`, and `cameras` to the ids you calibrated, for instance
`(0, 2, 4, 6)`.

## 4. Run live

```bash
python3 scripts/python/core/run_pipeline.py --online --cameras 0 2 4 6
```

Stand still and fully in view for a second when it starts: the model is fitted
to the person on the first frame. The viewer is at the URL the session prints,
<http://127.0.0.1:9090/?url=...>: the cameras' images, the person once
calibrated, and the joint angles and REBA score, on a timeline. From another
computer, forward its two ports over SSH.

## 5. Record

Live runs record the videos and the results to `output/<no_trial>/`. Name each
recording with `no_trial` in `settings.py`. The results are written from the
start; with `record_on_start = False`, press `s` in the terminal to start them
and `q` to stop. The videos cover the whole session either way.
Recording, replays of recordings through the live path, and the timings the
pipeline prints are covered in [Live capture](live.md).

To publish the results to other robot software, see
[Publish to ROS 2](howto/ros2.md).
