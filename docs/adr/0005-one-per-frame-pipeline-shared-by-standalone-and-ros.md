---
status: accepted
---

# One per-frame pipeline object, shared by the standalone and ROS paths, introduced before feature ports

Today the per-frame chain is written out separately in the offline loop, the live pipeline process and the ROS node, plus a reduced copy in the NLF preview. The chain is: front end, fusion, world transform, filter, then calibrate on the first frame and run IK after that. The copies have already drifted apart (subject handling, world-transform fallback, recorded frame counters, estimator and fusion arguments).

A single plain-Python object will own that chain, from synchronized frames to world-frame markers, joint angles, a status and per-stage timings. It is built from settings, an already-loaded calibration and an optional subject. Acquisition, shared memory, frame counters, recording, display, publishing and fallback policies stay with each caller. It has no ROS, shared-memory or process dependency, so it can be tested offline. It is called `FramePipeline`. We avoided "estimator", because that word is reserved for the front end.

It is introduced early, behind parity gates, in this order:
1. Characterize the current offline output.
2. Switch the offline loop to the shared object, with identical output.
3. Switch the live process, with identical output.
4. Port each feature once, inside the shared object.
5. Import and build the ROS package unchanged.
6. Switch the ROS node to the shared object, only after standalone-versus-ROS replay parity and its publication contracts are pinned by tests.

The NLF preview consumer stays as it is for now.

## Considered options

- **Port features into every copy and factor at the end.** We rejected it. Every feature change would touch three or four places, and the ROS path would keep drifting until the end.
