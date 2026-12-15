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
   tip, and set both in `settings.py`, in metres, with the marker's id:

```python
wand_marker_size = 0.176
wand_tip_offset = (0.0, 0.271, 0.0)
wand_marker_id = 20
```

Set the id even when yours is the only marker in the room: patterns in the
background are sometimes mistaken for a marker, and with an id they are ignored.

## 1. Show the checkerboard to the cameras

In the container, with a display, the cameras' ids in the order they stand
(each is paired with the next):

```bash
python3 scripts/python/calibration/calibrate_cameras.py --cameras 0 2 4 6
```

A window shows every camera. Move the board slowly, and hold it still for a
moment in each place: each time it is still somewhere new, one image per camera
is saved by itself, and the views flash green.

Bars on each view show how well the board has covered it:

| Bar | What fills it |
|---|---|
| X, Y | the board shown at the left and right edges, at the top and the bottom |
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
| "set wand_marker_id" in a view | Several markers are in view: set the wand's id in `settings.py`. |
| A position was saved by mistake | Press `u`, and point at it again. |
| The cameras disagree on where the wand is | A camera moved since the checkerboard: calibrate again. Or `wand_marker_size` is not the marker's. |
| The axes are in the right place but turned | The positions were pointed at in another order: follow the figure. |
| The errors are around 1 px or more | Check `checkerboard_rows` and `checkerboard_columns`. Hold the board still, cover the edges of each view, and tilt it more. |
| Distances are wrong by the same proportion everywhere | `checkerboard_square_size` is not what the ruler says. |

Cameras that cannot see the checkerboard together, as when they face each other,
can be placed from
[a person walking](own-cameras.md#without-a-checkerboard-from-a-person-walking).
The files are described in
[Data format and camera conventions](data-format.md).
