# Your own cameras

From a rig of webcams to joint angles, live. This one-minute video shows the
whole setup: placing the cameras, calibrating them, setting the world frame,
and two operators tracked live next to a robot.

<video controls preload="metadata" width="100%" src="assets/how_to_setup.mp4"></video>

([Download the video](assets/how_to_setup.mp4) if it does not play here.)

## What you need

- **A computer** running Linux, with an NVIDIA GPU. 40 Hz with two cameras, or four
  without the hands, was measured with an RTX 4500 Ada and an Intel i9-14900K.
- **One to four USB webcams** streaming 1280×720 MJPEG at 40 fps. Other
  resolutions and rates work after setting `width`, `height` and `fs` in
  `settings.py`, and regenerating the solver (its time step depends on `fs`).
  Light the room well: in the dark a webcam exposes each image longer and gives half as
  many, which the log says.
- **For the hands**, optional: one more of these webcams, worn on the head or the chest
  ([A worn camera](live.md#a-worn-camera)).
- **For calibration**, a printed checkerboard, and a wand (an ArUco marker on a
  stick) to set the world frame: [both to print](calibration.md#the-checkerboard).

## 0. Install

Steps 1 and 2 of the [Quick start](getting-started.md): the container, the
models and the solver.

## 1. Place the cameras

Frame the whole working area in every view: this shows every attached camera's
live image in the viewer, at the URL it prints (Ctrl-C stops):

```bash
./rtcosmik preview cameras
```

<video controls preload="metadata" width="100%" src="assets/viewer/cameras.mp4"></video>

([Download the video](assets/viewer/cameras.mp4) if it does not play here.)

Then place the cameras for what you measure (from the paper's evaluation; see
[Accuracy](accuracy.md#deployment-guidelines)):

- **Joint angles only**, for ergonomics: one camera is almost as accurate as
  four.
- **Positions in the room**, for distances to a robot: put cameras on opposite
  sides of the workspace. Two facing cameras come close to four, whereas two
  cameras side by side double the position error.
- **The hands**: two cameras that see them from different sides, or one and a webcam the
  person wears. A single fixed camera does not tell how far the hands are
  ([Hands and fingers](hands.md#which-cameras)).

## 2. Calibrate them

A checkerboard places the cameras, and a wand sets the world frame.
[Calibration](calibration.md) has both to print, with their dimensions, and
shows on video how to use them. Set `cameras` in `settings.py` to the ids of
yours, the `/dev/video<id>` numbers, for instance `(0, 2, 4, 6)`. Then, in the
container, with a display:

```bash
# checkerboard: each camera, then the camera pairs
./rtcosmik calibrate cameras
# wand: the world frame on the floor (add --robot to put it at the robot base)
./rtcosmik calibrate world
```

The calibration is written to `config/cam_params/`, where RT-COSMIK reads it.

`calibrate cameras` records the USB port behind each camera in
`cameras.yaml`, and both commands find the cameras by it, as live runs do: after
recabling or a reboot, `calibrate world` still pairs each view with its own
intrinsics, and calibrating some cameras again (`--cameras 2`) takes the same
cameras and keeps the others' entries.

Cameras that cannot see a checkerboard together, as when they face each other
across the workspace, can be placed from
[a person walking](calibration.md#without-a-checkerboard-from-a-person-walking)
instead.

A camera keeps the id it was calibrated with, even when a recabled rig gives it
another number (see [Live capture](live.md#which-cameras-are-used)). The
format of the calibration is described in
[Data format and camera conventions](data-format.md).

## 3. Say who is in front of the cameras

Set `human_height` (m), `human_weight` (kg) and `human_gender` (`'m'` or `'f'`)
in `settings.py`.

## 4. Run live

```bash
./rtcosmik live
```

Stand still and fully in view for a second when it starts: the model is fitted
to the person on the first frame. The viewer is at the URL the session prints,
<http://127.0.0.1:8080>: the person, in real time, with the cameras' images and
the REBA score. From another computer, forward its port over SSH:
`ssh -L 8080:127.0.0.1:8080 <this computer>`.

## 5. Record

Live runs record the videos and the results to `output/<no_trial>/`. Name each
recording with `no_trial` in `settings.py`. The results are written from the
start; with `record_on_start = False`, press `s` in the terminal to start them
and `q` to stop. The videos cover the whole session either way.
Recording, replays of recordings through the live path, and the timings the
pipeline prints are covered in [Live capture](live.md).

The fingers are followed too: [Hands and fingers](hands.md) says how to place the
cameras for them, and how to go without.

To publish the results to other robot software, `./rtcosmik live --ros`: see
[Publish to ROS 2](howto/ros2.md).
