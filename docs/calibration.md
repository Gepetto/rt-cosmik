# Calibration

Calibrating tells RT-COSMIK how each camera sees (its lens), where the cameras
are from one another, and where the world frame is: on the floor, or at a
robot's base. It takes a few minutes, two objects to make once, and two
commands:

1. **a checkerboard**, moved in front of the cameras: the lenses, and the
   cameras' positions from one another;
2. **a wand**, pointed at three or four places: the world frame.

Joint angles need only the first. Calibrate again when a camera has moved.

## The checkerboard

![The recommended checkerboard: 8 by 7 squares of 108 mm, 864 by 756 mm in all, which makes 7 by 6 inner corners, with a white border, on a stiff flat panel](assets/calibration/checkerboard_diagram.svg)

The default settings are for this board. Its size suits cameras that watch a
room: calibrating the rig in these photos, it was held 1 to 3.5 m away.

1. Print [checkerboard.svg](assets/calibration/checkerboard.svg) on A0, at
   100 % ("actual size", not "fit to page"), on matt paper.
2. Glue it on a stiff, flat panel, light enough to be carried, and keep the
   white border.
3. Measure a few squares with a ruler. If they are not 108 mm, set what you
   measure in `checkerboard_square_size`: every distance RT-COSMIK gives
   follows from it.

![The checkerboard held up in front of a camera, in view as a whole](assets/calibration/checkerboard_photo.jpg)

A large panel is seldom quite flat: the calibration measures how much the board
bulges and allows for it. This one bulges by 4 mm.

**Another board** works too, once described in `settings.py`:
`checkerboard_rows` and `checkerboard_columns` count its *inner corners*, where
four squares meet, one fewer than its squares each way. Make one of them even
and the other odd, so that the board cannot be mistaken for itself upside down.
A smaller board has to be held closer to the cameras.

## The wand

![The recommended wand: a 176 mm ArUco marker, id 20, on a plate with a white border, and a pointed stick whose tip is 271 mm above the marker's centre, along its y axis](assets/calibration/wand_diagram.svg)

The wand is an ArUco marker on a pointed stick. The cameras see the marker, and
the position of the tip follows from it.

1. Print [wand_marker.svg](assets/calibration/wand_marker.svg) on A4, at 100 %,
   and glue it on a flat, stiff plate, with a white border around it.
2. Fix a thin pointed stick behind the plate. It must leave from the *top* of
   the marker as printed, in line with its centre.
3. Measure the side of the black square and the distance from its centre to the
   tip. If they differ from these defaults, set them in `settings.py`, in metres:

```python
wand_marker_size = 0.176
wand_tip_offset = (0.0, 0.271, 0.0)
wand_marker_id = 20
```

Any marker of the 4x4 dictionary works, once `wand_marker_id` is its id. With
`None`, the wand is the only marker in view, whatever its id; prefer the id, as
patterns in the background are sometimes mistaken for a marker.

## 1. Show the checkerboard to the cameras

In the container, with a display, the cameras' ids in the order they stand
(each is paired with the next):

```bash
python3 scripts/python/calibration/calibrate_cameras.py --cameras 0 2 4 6
```

A window shows every camera. Move the board slowly, and hold it still for a
moment in each place: each time it is still somewhere new, one image per camera
is saved by itself, and the views flash green.

<video controls preload="metadata" width="100%" src="assets/calibration/checkerboard.mp4"></video>

([Download the video](assets/calibration/checkerboard.mp4) if it does not play
here. It runs at 1.5 times the real speed.)

Bars on each view show how well the board has covered it:

| Bar | What fills it |
|---|---|
| X, Y | the board shown towards the left and the right, towards the top and the bottom: over half the image |
| Size | the board brought close to that camera |
| Skew | the board strongly tilted |

Keep the board visible to both cameras of each pair as much as you can: a pair
is calibrated from at least 6 views seen by both, 15 to be enough. The window
and the terminal say when there are enough views; `q` finishes. A capture
replaces the previous capture's images of its cameras. A single camera gets its
intrinsics only.

The terminal then prints each error in pixels. On a sound rig they are a few
tenths of a pixel: the one in these photos gave 0.12 and 0.18 px for its two
cameras, and 0.31 px for the pair. Around 1 px or more, something is wrong: see
[below](#when-something-looks-wrong).

## 2. Point the wand at the world frame

```bash
# a frame marked on the floor
python3 scripts/python/calibration/set_world_frame.py --cameras 0 2 4 6
# or the base of a robot
python3 scripts/python/calibration/set_world_frame.py --cameras 0 2 4 6 --robot
```

Point the tip at each position in turn, in this order, and hold it still for
2 seconds:

![Seen from above. On the floor, three positions: the origin, a point along x, a point on the y side. At a robot base, four positions: 1 and 2 on either side of the base, whose middle is the origin, 1 on the y side; 3 and 4 behind them, 3 on the y side; x runs from the middle of 3 and 4 to the origin](assets/calibration/world_frames.svg)

<video controls preload="metadata" width="100%" src="assets/calibration/wand.mp4"></video>

([Download the video](assets/calibration/wand.mp4) if it does not play here.)

A bar fills while the wand is still; moving restarts it. The position is saved
with a green flash and a beep from the terminal, and the window names the next
one. A pause on the way can be taken for a position: `u` undoes the last one
saved. The capture ends with the last position; `q` stops it before.

At the base of a robot, the four positions look like this:

![The wand's tip at the four positions around the base of a robot arm, its marker turned towards the camera](assets/calibration/robot_positions_photo.jpg)

For an accurate frame:

- **Turn the marker towards the cameras**, and check that every view draws the
  wand, rather than "no wand", before you hold still. The cameras measure the
  tip together, which is several times better than one alone; a camera that
  misses the wand at one position is left out. The first camera must see it at
  all of them.
- **Take the positions far apart** when you can. The frame's directions come
  from them: 5 mm of error between points 20 cm apart turns the frame by more
  than a degree, which is 5 cm at 2 m. Around a robot base, points further out
  on the same lines work as well, as long as each pair has its middle on the
  base's x axis, and the first pair at its origin.

Only the first camera gets a world pose; the others are placed from it through
the camera pairs.

## Check the result

- **The picture.** `config/cam_params/world_frame_check.png` has the world axes
  drawn in each view: x red, y green, z blue. They must sit on the place you
  pointed at, in every view.
- **The camera's position.** `set_world_frame.py` prints where the first camera
  is in the world, in metres. Compare it with the room.
- **The agreement.** It also prints how far, in pixels, the marker each camera
  saw is from the one they all agree on: a few tenths on a sound rig, and a
  warning above 1.

The calibration is written to `config/cam_params/`, where RT-COSMIK reads it.
The images are kept in `output/calibration/`: add `--from-images` to calibrate
from them again, after correcting a dimension in `settings.py` for instance, and
`--no-show` to leave out the windows that show the results.

## When something looks wrong

| What you see | What to do |
|---|---|
| "no wand" in a view | Turn the marker towards that camera, out of the shade, its white border uncovered. |
| "no wand (marker 20)" though the wand is in plain view | Its marker has another id: set `wand_marker_id` in `settings.py`. |
| A position was saved by mistake | Press `u`, and point at it again. |
| The cameras disagree on where the wand is | A camera moved since the checkerboard: calibrate again. Or `wand_marker_size` is not the marker's. |
| The axes are in the right place but turned | The positions were pointed at in another order: follow the figure. |
| The errors are around 1 px or more | Check `checkerboard_rows` and `checkerboard_columns`. Hold the board still, cover the edges of each view, and tilt it more. |
| Distances are wrong by the same proportion everywhere | `checkerboard_square_size` is not what the ruler says. |
| "cannot calibrate on this walk" | The person stayed in one place: walk a wider loop, as below. |

The files are described in
[Data format and camera conventions](data-format.md).

## Without a checkerboard: from a person walking

When the checkerboard cannot be shown to two cameras at once, for instance
cameras that face each other across the workspace, the cameras can be placed
from one person walking in front of them for a minute. It is less accurate than
the board and the wand: use it for joint angles, not for distances to a robot.

Show the board to each camera in turn for its intrinsics, then walk:

```bash
# checkerboard: each camera on its own
python3 scripts/python/calibration/calibrate_cameras.py --cameras 0 2 4 6 --no-pairs
# the person walks; 'q' or Ctrl-C finishes
python3 scripts/python/calibration/calibrate_from_human.py --cameras 0 2 4 6
```

![One person alone walks normally in a loop about 2 m across, whole body and feet in every view, towards the cameras and away from them, for a minute, half of it each way round](assets/calibration/walk_diagram.svg)

<video controls preload="metadata" width="100%" src="assets/calibration/walk.mp4"></video>

([Download the video](assets/calibration/walk.mp4) if it does not play here. It
runs at twice the real speed; the dots are the landmarks RT-COSMIK estimates.)

This script opens no window. Its terminal says every couple of seconds what is
missing, time or ground covered, then "enough to calibrate": from half a
minute in every view, and a loop of at least 1 m across. Going on to a minute
helps. A walk that stays in one place is refused.

The cameras and a world frame are written into `config/cam_params/`
(`--cam-params`), replacing its camera pairs and world frame: z up from the
floor, x along the first camera's viewing direction, origin on the floor under
that camera. Run `set_world_frame.py` afterwards for another world frame.

**How accurate it is.** On the walk of the video, the second camera was placed
1.0° and 4 cm from where the checkerboard puts it, the two being 0.83 m apart.
On COMFI, with the default settings, three participants were each calibrated
from their circular walk, then two of their tasks were replayed under both
calibrations: the joint angles were as accurate as with the dataset's
calibration (10.44° against 10.50°), but the markers were 84 mm off instead of
53 mm, and the pelvis 75 mm instead of 37 mm. Cameras 0.8 m apart were placed
within 2° and 6 cm of the dataset's calibration, cameras 5.4 m apart within 2.3°
and 22 cm, and the floor within 2° and 6 cm.

**From a recording.** The walk's landmarks are saved to
`output/calibration/walk.npz` (`--save-landmarks`), and `--from-landmarks`
solves from them again, without the cameras or the GPU. A recording synchronized
frame by frame, as a dataset's videos are, can stand in for the live cameras:
`--videos <dir>` reads its `camera_<id>.mp4` (or `.mkv`) frame by frame, and `--replay <dir>`
plays them through the live path, as when testing a rig (`q` or Ctrl-C finishes
once they end). RT-COSMIK's own live recordings are not synchronized that way:
calibrate from the live cameras rather than from them.
