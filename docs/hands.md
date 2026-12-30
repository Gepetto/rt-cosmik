# Hands and fingers

RT-COSMIK can follow the fingers with the body: each hand's 21 joints, and 20
joint angles a hand, fitted together with the 36 of the body. It is on by
default. This page shows what to expect, which cameras to use, and how to turn it off.

<video controls preload="metadata" width="100%" src="assets/hands/two_cameras.mp4"></video>

([Download the video](assets/hands/two_cameras.mp4) if it does not play here.
Two fixed webcams side by side, 2 m from the hands. Left, one of them; right, the viewer's
close-up of the hands: the model, and in blue the joints the cameras see. All the
videos of this page are lab recordings replayed at real speed, each image beside
the model computed from it.)

> The fingers are estimated by [FAH](https://github.com/noahcao/FAH), whose weights
> are for **research and non-commercial use only**
> ([licence](installation.md#fah-hands)). Without the hands, nothing of FAH is used.

## On by default

`./rtcosmik setup` prepares them once: FAH's files, its engines for this GPU, and the
hands' solver. To go without, set this in `settings.py`, before the setup if you do not
want FAH's files at all:

```python
hand_estimator = None
```

The default preset, `"budget"`, is the one to use with hands: with `"standard"`, the
pipeline keeps half of two cameras' images ([Throughput](throughput.md#presets)). Offline runs and
the ROS 2 node take the same settings.

In the viewer, tick `close-up of the hands`: the view follows them, and still turns
and zooms with the mouse.

## Which cameras

| Cameras | Hands, median error | 90th percentile |
|---|---|---|
| one fixed | 75 to 78 mm | 179 to 278 mm |
| one fixed and one worn | 14 to 15 mm | 38 to 52 mm |
| two fixed | 14 mm | 40 mm |
| two fixed and one worn | 13 mm | 33 mm |
| three fixed | 12 mm | 25 mm |

Mean distance of a hand's 21 joints to the motion capture's, before the filter and
the inverse kinematics: four people of OakInk2 handling objects at a table, about
1 m from the fixed cameras, the worn camera's position simulated; the ranges are
two placings of the fixed camera. People farther from their cameras do worse.

One fixed camera does not tell how far the hands are; the fingers' shape is about as
good. So take two fixed cameras seeing the hands from different sides, or one fixed
and one the person wears.

## With a worn camera

<video controls preload="metadata" width="100%" src="assets/hands/worn_camera.mp4"></video>

([Download the video](assets/hands/worn_camera.mp4) if it does not play here. One
fixed webcam and one on the chest. Left, the chest camera's image; right, the
viewer with `seen from the worn camera` ticked: the model from the same place.
Orange: the marker and the points of the scene that locate the camera. When the worn camera
sees the thumb touch a finger, the model's thumb meets it too.)

A camera on the head or the chest sees the hands from 20 to 50 cm, where every finger
is large in the image. [A worn camera](live.md#a-worn-camera) says how to set it up:
an ordinary webcam, and the calibration's wand laid on the table.

## What you get

- **Files.** 40 more angles in `joint_angles.csv`, and 42 more points in
  `markers.csv` ([Outputs](outputs.md#joint_anglescsv)).
- **A hand model.** A rigid palm and five digits, 20 degrees of freedom a hand
  ([its joints, axes and limits](outputs.md#the-hand-model)).
- **ROS 2.** The fingers in the joint states, the URDF and TF, and the measured
  joints on a topic ([The hands](howto/ros2.md#the-hands)).
- **A better forearm and wrist, but for one angle.** The hands also tell how the
  forearm rolls: its pronation was 20° from the motion capture's instead of 56°. The
  wrist's sideways deviation gets worse, 15° instead of 11°
  ([Inverse kinematics](inverse-kinematics.md#hands)).

## What it does badly

- **The finger angles are not validated.** COMFI's motion capture has no finger
  markers: the figures above are positions, on another dataset. Do not take the angles
  for measurements.
- **Touches need a worn camera, and the finger may be the wrong one.** FAH has the tips
  of a thumb and a finger that touch 2 to 2.5 cm apart. With a worn camera, RT-COSMIK
  tells the touch from its image and closes the two tips on the model; a hand holding
  an object is left alone. From finger to finger, fast, it takes a neighbour one time in
  three, and it may show a short touch that is not there. With fixed cameras only, the
  tips stay apart. Do not use it to detect a contact.
- **A hidden hand may still be drawn.** FAH draws a hand wherever it looks, even behind
  an object. Other cameras correct it; a single one cannot. A hand no camera sees keeps
  its last fingers in the viewer, and is `nan` in the files.
- **A hand far from every camera** is small in the images, and its fingers are approximate:
  bring a camera nearer, or wear one.
- **Very fast fingers are a little short.** A finger bending to and fro three times
  a second keeps 85 % of its motion; slower ones, 96 to 98 %.
- **The hand's size is the model's,** from the person's height and sex, not measured.
  A hand longer or shorter than most people's of that height has its blue joints ahead
  of the model's fingertips, or behind.
- **One person.** The hands are those of the person tracked.

## If the hands look wrong

| What you see | What to do |
|---|---|
| In a camera's image, the blue joints are beside the hand | Redo the calibration, or check that no camera has moved ([Calibration](calibration.md)) |
| The hands jump in depth | Add a second fixed camera from another side, or a worn one |
| `marker not placed yet` | A fixed camera must see the whole marker, its white border included ([A worn camera](live.md#a-worn-camera)) |
| `lost: show it the marker` | Look at the marker for a second; put something patterned on a bare table |
| `kept` far below 100 % in the log | Use `preset = "budget"`, or fewer cameras |
