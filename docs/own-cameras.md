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
  stick) to set the world frame: [both to print](calibration.md#the-checkerboard).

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

<video controls preload="metadata" width="100%" src="assets/viewer/cameras.mp4"></video>

([Download the video](assets/viewer/cameras.mp4) if it does not play here.)

Then place the cameras for what you measure (from the paper's evaluation; see
[Accuracy](accuracy.md#deployment-guidelines)):

- **Joint angles only**, for ergonomics: one camera is almost as accurate as
  four.
- **Positions in the room**, for distances to a robot: put cameras on opposite
  sides of the workspace. Two facing cameras come close to four, whereas two
  cameras side by side double the position error.

## 2. Calibrate them

A checkerboard places the cameras, and a wand sets the world frame.
[Calibration](calibration.md) has both to print, with their dimensions, and
shows on video how to use them. In short, in the container, with a display:

```bash
# checkerboard: each camera, then the camera pairs
python3 scripts/python/calibration/calibrate_cameras.py --cameras 0 2 4 6
# wand: the world frame on the floor (add --robot to put it at the robot base)
python3 scripts/python/calibration/set_world_frame.py --cameras 0 2 4 6
```

The calibration is written to `config/cam_params/`, where RT-COSMIK reads it.

`calibrate_cameras.py` records the USB port behind each camera in
`cameras.yaml`, and both scripts find the cameras by it, as live runs do: after
recabling or a reboot, `set_world_frame.py` still pairs each view with its own
intrinsics, and calibrating some cameras again (`--cameras 2`) takes the same
cameras and keeps the others' entries.

Cameras that cannot see a checkerboard together, as when they face each other
across the workspace, can be placed from
[a person walking](calibration.md#without-a-checkerboard-from-a-person-walking)
instead.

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

To publish the results to other robot software, see
[Publish to ROS 2](howto/ros2.md).
