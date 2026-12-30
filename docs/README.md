<p align="center">
  <img src="assets/logo.png" alt="COSMIK logo" width="120">
</p>

# RT-COSMIK

**Real-time, markerless, whole-body biomechanics from ordinary cameras.**

RT-COSMIK estimates the joint angles and the global pose of a whole-body
biomechanical model, down to the fingers, from synchronized RGB cameras, live,
at the camera rate: 40 Hz on a single workstation with two 720p webcams, or with
four for the body alone. It was built for the
workplace: continuous ergonomic monitoring of operators, and human–robot
collaboration, where the robot needs to know where the operator's body is.

![Left: a webcam's view of a person raising their arms, counting on their fingers and working with a screwdriver, with RT-COSMIK's estimated body and hand model drawn over them. Right: the same model in 3D, seen from the side.](assets/hero.gif)

## Where to start

- **Try it without cameras.** The [quick start](getting-started.md) installs
  RT-COSMIK with Docker and runs it on a 20-second recording of the COMFI
  dataset, then compares the result with motion capture.
- **Set up your own cameras.** [Your own cameras](own-cameras.md) covers what to
  buy, where to place the cameras, how to calibrate them, and how to run and
  record live.
- **Follow the fingers too.** [Hands and fingers](hands.md) shows on video what to
  expect, with fixed cameras and with one the person wears.
- **Understand what it computes.** The [overview](overview.md) walks through the
  pipeline, the human model, the landmarks and the frames the results are
  expressed in.
- **Build on it from Python.** The how-to guides show how to
  [plug in another pose estimator](howto/pose-estimator.md) and
  [run the inverse kinematics on your own markers](howto/ik-from-markers.md);
  the [API reference](https://gepetto.github.io/rt-cosmik/api/) documents every module.

## Related projects

- [rt-cosmik](https://github.com/Gepetto/rt-cosmik): the code, and the place for
  questions and bug reports, through GitHub issues.
- [COMFI](https://doi.org/10.5281/zenodo.17223909): the multimodal industrial
  dataset RT-COSMIK is evaluated on.

To cite RT-COSMIK, see the
[README](https://github.com/Gepetto/rt-cosmik#citing-rt-cosmik).
