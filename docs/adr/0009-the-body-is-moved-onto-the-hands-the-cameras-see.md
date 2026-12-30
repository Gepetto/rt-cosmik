---
status: accepted
---

# With hands, the body is moved onto the hands the cameras see

A pose estimator that works on one view guesses how far the person is. Fused, its body stood 6 to 10 cm from the motion capture at the wrists. A hand seen by two cameras or more is where their rays meet. With `hand_estimator = "fah"`, the fused landmarks are moved by that difference before the filter, the inverse kinematics and the files read them (`rtcosmik.hands.placement`). Without hands, nothing changes. There is no setting: it was better, so it is what hands do (maintainer, 2026-12-24).

- **Weighed by direction, never switched off.** Each side keeps an offset from the fused wrist to the hand's, in a Kalman filter. Each frame counts in each direction for what the views tell of it (3 px a view, plus how badly the rays meet). Two cameras close together correct sideways and little in depth.
- **Views whose hands disagree count less.** FAH draws a hand in any box it is given. On a lab recording, a robot hid the right hand from one of two cameras, and FAH drew one on the robot, scored 0.9 to 1: the body went 18 to 20 cm away. Such a hand is turned at random (73° from the other view's, median, against 7 to 11° when both see it). A view turned 25° from the others counts a quarter. The body then moved by 3 to 4 cm.
- **The whole body moves,** by the mean of the two sides; each wrist and its hand by its own side's offset, an elbow half-way. The surface the collision body is fitted to moves with it.
- **A hand fewer than two views see moves nothing,** unless a worn camera is the one. An offset without news fades with a time constant of 3 s.
- **A worn camera tells more** (2026-12-29). It sees the hands five to eight times larger than a fixed camera, from 20 to 50 cm. So it counts more in their shape and direction, as much as it sees them larger; it tells how far they are, which the estimator knows to 4 % (OakInk2: 1 cm there, a decimetre from a fixed camera); and whose they are is decided in space, not in its image. In the lab, the hands were 42 to 52 px beside the hands in a chest camera's image, now 19 to 25; with the person's back to the only fixed camera, they were used in 2 % of the images, now in all. On OakInk2 (8 people, median, before the filter and the inverse kinematics): 18.5 → 14.5 mm (left camera and the head's), 18.7 → 14.0 mm (right), 14.8 → 12.7 mm (two and the head's).

## Results

Full pipeline, `"budget"` preset, today's body then the moved one. The constants were chosen on other people. COMFI's camera poses are refitted (see below).

| Not used to choose | Hand's position (mm) | Joint angles (deg) |
|---|---|---|
| COMFI, 4 cameras (3 people) | 58 → 38 | 36 joints 8.9 → 8.7 |
| COMFI, 2 cameras far apart | 73 → 43 | 36 joints 10.2 → 10.3 |
| COMFI, 2 cameras 15° apart | 84 → 37 | 36 joints 9.6 → 9.5 |
| OakInk2, 3 cameras (4 people) | 91 → 27 | elbow 14.4 → 16.7, wrist flexion 24.2 → 21.7, pronation 19.9 → 20.5 |
| OakInk2, 1 camera and the head's | 118 → 31 | elbow 17.4 → 17.7, wrist flexion 22.5 → 23.1, pronation 21.2 → 20.0 |

## Considered options

- **Nothing.** The joint angles hardly change. We rejected it: where the person and their hands are matters too, next to a robot.
- **A gate** (rays within 20 mm of the point, two cameras at least 25° apart). We rejected it: with the lab's two cameras, 0.83 m apart, it did nothing past 1.9 m.
- **Moving the arms only.** We rejected it: the 36 joints got 0.2 to 1.1° worse, the arms pulled off the trunk.
- **A setting.** We rejected it: one more mode to keep.

## Consequences

- It is as good as the calibration where the person stands. COMFI's own camera poses, fitted to a tag 0.7 m away, are 10 px off at the person, 3 m away. With them, on the six trials used to choose the constants, the hands got worse with 4 cameras (60 → 71 mm) and with 2 far apart (63 → 84 mm), and better on the three others (57 → 51, 72 → 60). Calibrate with the board where the person will stand.
- It takes about 0.7 ms a frame, live.
- In fast motion the largest step of a wrist between two frames can grow (lab: right 26 → 31 cm, left 16 → 20 cm), the jitter does not.
