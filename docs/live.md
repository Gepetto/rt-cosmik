# Live capture

Running RT-COSMIK on cameras: which cameras it opens, how it records, how to
test the live path without a rig, and how to read its timings. Calibrate the
cameras first (see [Your own cameras](own-cameras.md) and
[Data format and camera conventions](data-format.md)), and set `cameras` and the
person in `settings.py`. This run does not use ROS:
[Ways to run RT-COSMIK](running.md) says which command does what.

```bash
./rtcosmik live
```

The session prints the URL of its viewer, <http://127.0.0.1:8080>. Stand still
and in full view for a second when it starts: the model is fitted to you on the
first frame. This is what you should then see:

<video controls preload="metadata" width="100%" src="assets/live.mp4"></video>

([Download the video](assets/live.mp4) if it does not play here. It shows a
session recorded with two cameras, replayed through the live path; after 10 s, the box
`close-up of the hands` is ticked.)

The body follows the person in real time: about 0.1 s from the capture to the
page, measured on the computer that runs the pipeline. The panel shows the
frame's [status](outputs.md#frame-status), the REBA score, and each camera's
image ten times a second, with the landmarks (red) drawn on it: they should
stay on the person in **every** image. If they are off in one image only, that
camera's calibration is wrong or it has moved. While nobody is tracked, the
status is `lost` and the body is not drawn. Drag with the mouse to turn the 3D
view, and scroll to zoom. With the hands, each hand's joints are in blue, and the
body's three landmarks of a hand that is seen are not drawn; tick `close-up of the hands`: the view
then follows them. With a [worn camera](#a-worn-camera), tick `seen from the worn
camera`: the view is then the camera's own, to compare with its image.

The page always shows the present: over a slow link it skips updates instead of
falling behind. It is served on this computer only: from another one, forward
its port over SSH (`ssh -L 8080:127.0.0.1:8080 <this computer>`).

Cameras are opened through **ffmpeg**, not OpenCV: `cv2.VideoCapture` ignores
`CAP_PROP_BUFFERSIZE` on the V4L2 backend, so frames queue in the driver and
arrive late, and it cannot record without a decode/re-encode cycle. ffmpeg needs
to be on `PATH`.

Each camera's stream is read as fast as it comes, and only its newest frame is
kept, so no frame waits in a queue. Measured on two webcams at 40 fps: 31–45 ms
from capture to the pipeline, and the frames processed together were captured
12–15 ms apart.

Camera calibration comes from `settings.cam_calib_path`, or `--cam-params`.

## Which cameras are used

`--cameras` (default: `cameras` in `settings.py`) names **calibrated** cameras:
the `camera_<id>` of the calibration files. RT-COSMIK lists the attached
devices, works out which calibrated camera each one is, and opens only the ones
requested, in the requested order:

- With a `cameras.yaml` in the calibration (`calibrate cameras` writes one), each
  device is recognised by its USB port, so a camera keeps its calibration when
  the rig is recabled or the computer rebooted.
- Without it, the id is the `/dev/video<id>` number.
- Anything else plugged in, such as a laptop's built-in webcam, stays closed.
- A requested camera that is not attached, or that another program is using,
  stops the run: the message says which of the two, and lists what is attached.

The first camera is the reference frame. If it has no world pose and another
requested camera has one, that camera becomes the reference, so positions stay
in room coordinates (see [Data format and camera conventions](data-format.md#providing-extrinsics)).

Moving a camera to a new place in the room cannot be detected: recalibrate.

## A worn camera

A camera the person wears on the head, or the chest, sees their hands from close by, from
another side than the fixed cameras. It is one more view of the hands, and
places the body on them; it does not change the joint angles, which come from
the body. It helps most when the fixed cameras do not tell the person's
depth: with a **single** fixed camera, the hands went from 78 and 75 mm to 15
and 14 mm from the motion capture (OakInk2, 4 people, two placings, median, its
pose simulated). With two fixed cameras, 1 m from the hands, the median barely
changed (14 to 13 mm), the 90th percentile went from 40 to 33 mm
([Hands and fingers](hands.md#which-cameras)).

<video controls preload="metadata" width="100%" src="assets/hands/worn_camera.mp4"></video>

([Download the video](assets/hands/worn_camera.mp4) if it does not play here. A
recording with one fixed webcam and one worn on the chest, replayed. Left, the worn
camera's image; right, the viewer with `seen from the worn camera` ticked.)

1. Calibrate it alone, held in the hand, with the
   [checkerboard](calibration.md#the-checkerboard):
   `./rtcosmik calibrate cameras --cameras 4 --no-pairs`.
2. In `settings.py`: `hand_estimator = "fah"`, `worn_camera = 4`, and in
   `cameras` the fixed ones only, one or more, with their calibration.
3. Lay the [wand](calibration.md#the-wand) on the work surface, its marker up,
   where the fixed cameras see it and where the person looks while working.
4. Start the run, and tilt the camera well down (about 60°). The log says
   `the marker is placed`.
5. Look at the marker for a few seconds, the work surface around it in view: it
   gives where the camera is, and places the scene around it.

From then on the marker can leave the worn camera's view: the camera is followed by
the scene it sees, the hands and arms left out. `[TIME]` says in how many images it
is located, and in how many by the marker.

- **The scene must have something to follow**, and most of it must stay in place. On
  a bare table, lay a patterned mat under the work.
- **Look at the marker now and then.** The scene alone can drift without the log
  saying so: over 4 minutes without the marker, replayed on 8 people, six stayed
  within 1° and two were 8 and 14° off. Seeing the marker puts it right.
- **Lost** (too little to follow, a covered lens), its images are not used until it
  finds the scene again, or the marker.

The viewer draws the worn camera, the marker and the scene's points in orange where
they are, its image with the points on it, and says under `worn camera` what locates
it: the marker, the scene, or nothing.

Leave the marker where it lies; moved, it is placed again. Unplugged, the worn camera
is not used, and the run goes on. If the log
says the marker is not seen surely enough, turn it a little: from far away, one
camera cannot always tell its tilt. Not placed after 5 s, the log says why: most
often a fixed camera's image cuts it, or its white border.

It skips the person detector and the pose estimator; its hands take the GPU about
3 ms an image, followed from one image to the next and sought anew every tenth, and a
process of its own locates it meanwhile, on the CPU. Measured on replays at 40 fps of
four people, one fixed camera and the worn one, with the budget preset (RTX 4500 Ada):
48 to 53 turns per second, 19 to 21 ms of work each. The marker shown to it for the
first seconds only, the hands were 15 to 25 mm from the motion capture's (median).

It runs in step with the fixed cameras, at their image size and frame rate: a
slower camera slows them all. It is recorded as they are, and a recording with
it is replayed with it.

The ROS bridge uses it too, and says where it is
([The worn camera](howto/ros2.md#the-worn-camera)).

## Recording

Set in `settings.py`:

| | |
|---|---|
| `SAVE_CSV` | markers, joint angles and the posture REBA, with a frame counter per camera, each frame's [status](outputs.md#frame-status) and each camera's capture time |
| `SAVE_VID` | one `camera_<id>.mkv` per camera, and `camera_<id>_times.txt`, when each of its images was captured |
| `record_on_start` | begin recording immediately, for headless or scripted runs |
| `SAVE_DIR` | where they go (`output/<no_trial>`) |

Video is a **stream copy of the camera's own MJPEG**: no decode, no re-encode,
so recording is nearly free and the file is what the sensor produced.

The CSV files are written from the start by default. With
`record_on_start = False`, press **`s`** to start them and **`q`** to stop; the
videos cover the whole session either way. The keys are read in the terminal, so
they work over SSH too. With ROS, [a service](howto/ros2.md#recording) does it.

## When a camera stops

Each turn of the pipeline waits for a new frame from every camera. A camera that
has sent none for 0.5 s while the others sent theirs is **offline**: it was
unplugged, it froze, or its recording ended. The pipeline goes on without it,
the frames are [`degraded`](outputs.md#frame-status) and its `view_<i>` column
reads `offline`. It rejoins as soon as it sends frames again. The log says when
a camera stops or its source ends, and when it comes back.

The cameras grab their frames together, at a shared barrier, so a frozen camera
holds the others for those 0.5 s, once. The pipeline gets no frame meanwhile;
the next one is processed as after any slow turn, and the capture times
(`time_<i>`) show the pause. A camera that comes back hands over new frames
only, not those its device queued meanwhile.

An **unplugged** camera is reopened once it is plugged back into the **same USB
port**, under whatever `/dev/video` number it comes back as; the log says
`back as /dev/videoN; reopening it`, then `delivers again`, about 1.5 s after
it was plugged back in (measured on a webcam). A camera plugged into another
port stays offline until the run is restarted: identical webcams cannot be told
apart otherwise, and the wrong one would be paired with the calibration.
Conversely, another camera plugged into that port is taken for it. A camera
moved while it was unplugged needs recalibrating.

Each reopening records to a new file: `camera_<id>.mkv`, then
`camera_<id>.2.mkv`, `camera_<id>.3.mkv`, ...; the capture times in the CSV
tell which rows each file holds. In Docker, `/dev` must be mounted, as
`docker/run.sh` does: a container whose `/dev` is a copy made at its start
has no node for a camera that comes back under a new number, and the log says
so.

With fewer cameras, the joint angles change little but the position of the body
does, unless two of the remaining cameras face each other (see
[Accuracy](accuracy.md#deployment-guidelines)).

## When the person changes

The model is scaled to the person it was calibrated on, at the start of the
session. Someone else is tracked with the wrong segment lengths: on walking
trials of three COMFI subjects scored against motion capture, a model calibrated
on someone of another build cost 9–15° of joint-angle error (median over a
trial), against 3–6° with their own calibration.

Press **`c`** while the new person stands still and in full view of the
cameras: the model is calibrated again on the next frame they are tracked in.
That frame's [status](outputs.md#frame-status) is `calibrating`, as the first
one's was, and the viewer redraws the new body. The run stops for the 1.3–1.6 s
the calibration takes. The subject's height, weight and gender stay the
configured ones: calibrating with someone else's changed the joint angles by
0.05° at most.

The log warns when the person may have changed, and nothing changes until `c`
is pressed:

- when someone is tracked after **nobody was for 3 s** or more;
- when the **body proportions** of the last 5 s — the lengths of the shanks,
  forearms, feet, pelvis and trunk — are more than **6 %** off those of the
  first 2 s after calibration, and again every 30 s while they stay off. Only
  images where a camera sees the feet count: with the legs hidden behind a
  table, the same person is estimated up to 10 % smaller. While the feet stay
  hidden, the proportions are not compared at all;
- when the model **misses the landmarks** by more than 45 mm (RMS, the median
  over 1 s), and again every 30 s while it does: the calibration was probably
  bad. The model is calibrated on one frame, and a landmark far off in it can
  leave a limb wrong for the whole recording.

The proportions only tell apart people of a different build: on COMFI, half of
the pairs whose heights differ by 10 cm or more. Someone of a similar build who
steps in where the previous person stood, without a gap, goes unnoticed: press
`c` anyway. Without a terminal, as in Docker without `-it`, there are no keys
and the warning can only be read.

## Stopping a session

**Ctrl-C** stops a session; so does SIGTERM (`docker stop`, `timeout`). Every
process then ends by itself, usually within a second or two: the cameras
release their devices and finish their videos, and the pipeline writes the
rest of its CSV. A pipeline still loading its models ends at once. A process
still running 10 s later is killed, and the log names it; a second Ctrl-C
meanwhile only prints that the session is already stopping. The viewer closes
with the session.

A session also stops when one of its processes ends: a camera that could not
start (below), or the pipeline failing. The log names the process and its exit
code. If the script itself is killed, its processes notice and stop.

The script exits with status 1 when a process failed or had to be killed, and
0 otherwise, so a launcher can tell a failed session from a stopped one.

## When a camera cannot start

A camera that sends no first frame within 5 s, or whose ffmpeg ends before
sending one, stops the session: the device is busy, the format is not
supported, the USB bus has not enough bandwidth for every camera, or the
recording cannot be read. The log names the camera and gives ffmpeg's reason,
for example `camera 0: /dev/video0 could not start: /dev/video0: Device or
resource busy`. Going on without it would calibrate on fewer cameras than
asked for; to run without it, leave it out of `--cameras`. The webcams tested
send their first frame about 0.6 s after starting.

A camera that stops later, once the session runs, does not stop it (see
[When a camera stops](#when-a-camera-stops)); the log gives ffmpeg's reason
there too.

## Testing it without a rig

Recordings can be replayed through the *live* path — the same camera processes,
barrier, shared buffers and pipeline, with files standing in for devices:

```bash
./rtcosmik live \
  --replay     <dataset>/videos/<participant>/<task> \
  --cam-params <dataset>/cam_params/<participant> \
  --subject    <dataset>/metadata/<participant>.yaml \
  --cameras 0 2 4 6
```

Playback is paced at the recording's own frame rate, so this shows whether the
pipeline *keeps up* rather than just how fast it can consume a file. The sources
also hold their first frame until the model is calibrated, because a real
subject stands still for that — without it the trial runs on during calibration,
and the model gets scaled from whatever pose it lands on.

It exercises the software path, not the capture hardware: every file source is
always ready, so the barrier never actually waits and real inter-camera skew
stays invisible. A file is also read one frame after the other, not newest
first as a device is: a replay that falls behind resumes where it stopped.

## Reading the timings

The pipeline prints a line every couple of seconds while it runs:

```
[TIME]  37.2 turns/s | loop  26.9 ms (pose 18.9, ik  5.1) | kept  93% of camera frames | 75 turns in 2.0s
```

and a per-stage summary on exit. `wait` is time blocked waiting for every camera
to publish a new frame, so a late camera shows up there rather than in `pose`.
With hands, their time is there too, as `hands`.

`kept %` is how many camera frames were processed; [Throughput](throughput.md)
gives it for each front-end configuration. To see *where* frames were lost — a
warm-up cost, or a recurring stall:

```bash
python3 scripts/python/eval/frame_drops.py output/<run>/markers.csv
```

## Checking a rig

`./rtcosmik preview` stops at an earlier stage, to isolate it or to check a rig
and its calibration. It serves its viewer at the URL it prints; a camera that
stops is left out once it is offline, as in a session. It runs live, or over a
recorded trial with the options of `./rtcosmik offline` (`--dataset ...`).

`./rtcosmik preview cameras` shows the attached cameras' images alone, before any
calibration (see [Your own cameras](own-cameras.md#1-place-the-cameras)).

`./rtcosmik preview landmarks` runs the pose estimator of `settings.py` only: each
view's landmarks and box, drawn over its image.

<video controls preload="metadata" width="100%" src="assets/viewer/pose_estimation.mp4"></video>

([Download the video](assets/viewer/pose_estimation.mp4) if it does not play here.)

`./rtcosmik preview fused` goes through fusion: the points in 3D, the person's right
side in green and left side in red, with the cameras and the points projected
into their images. Points that miss the person in an image mean a calibration
to redo.

<video controls preload="metadata" width="100%" src="assets/viewer/triangulation.mp4"></video>

([Download the video](assets/viewer/triangulation.mp4) if it does not play here.)
