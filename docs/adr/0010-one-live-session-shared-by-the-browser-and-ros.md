---
status: accepted
---

# One live session, shared by the browser and ROS

ADR-0005 gave every path one per-frame chain, and left acquisition, shared memory, recording and stopping to each caller. The callers drifted there instead: starting the cameras was written four times (the browser's live run, the ROS node, the camera previews, the calibration by walking), and the browser and ROS runs differed in their options.

Two modules own what ADR-0005 left out, with no ROS in them:

- **`CameraRig`** (`rtcosmik.camera.rig`): the cameras, or recordings in their place. It starts them, gives the newest images, and stops everything in a bounded time. Every live program is a work run on a rig.
- **`LiveSession`** (`rtcosmik.pipeline.live_session`): a live run. A rig, `FramePipeline`, the worn camera, the recording and the log of its speed.

What shows the results is the caller's: a page and keys, or topics and services. It gives `LiveSession.run` a function that takes each frame. `FramePipeline` is unchanged and still knows nothing of cameras or processes.

The browser's live run and the ROS node each show a `LiveSession`; the previews and the calibration by walking run on a `CameraRig`.

## Decisions

- **The estimation runs on a thread of the main program**, no longer in a process of its own. The model, the page and the keys are then in one place, and a key calls the session directly, without shared flags. The main thread only waits for keys and Ctrl-C. Each camera, and the worn camera's tracking, keep their process: they need the processor at the same time.
- **The models load before the cameras start.** Ctrl-C while loading then has nothing to stop, and no camera runs for nobody.
- **A work that hangs ends the program** after ten seconds, as the process was killed before: a thread cannot be.
- **Every image of a recording can be read in order** (`every_frame`), without camera processes: the same run then gives the same results, which is what tests need.

## Considered options

- **A process for the estimation, shared by both.** We rejected it: the ROS node publishes from the results, and the model would have to go through shared memory. Should a thread ever cost speed, a session can be run inside a process without changing it.
- **`LiveSession` as an iterator of frames.** We rejected it: the main thread must stay free to stop the run.
