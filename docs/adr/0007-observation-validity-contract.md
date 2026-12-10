---
status: accepted
---

# Missing observations never become measurements

The runtime follows one contract for missing and invalid data:

- **Status every frame.** Each frame carries a status of calibrating, tracking, degraded (fewer valid views than configured, or held detections) or lost (no valid view). It comes with the count of valid views and of consecutive lost frames.
- **No placeholder values.** A landmark with no valid view is reported as missing, never as a number. Missing landmarks used to be zero-filled. Until the IK can mask missing markers, a frame containing one is handled like a lost frame and kept out of the filter and the IK.
- **Recovery after a gap.** On the first valid frame after a gap, the filter is re-seeded from that frame and the IK steps on. If the stepped pose misses the frame's tracked landmarks by more than a configurable distance (root mean square), the IK is restarted on that frame and the subject's calibration is kept. Two restarts are at least a configurable interval apart, and each is reported. Before, both resumed across the gap as if no time had passed. (Amended on 2026-12-09: the trigger was a lost duration.)
- **Held detections.** When detection misses, the detector keeps reusing the previous box for a few frames to keep the identity stable, so the front end still produces a pose from that region. This is kept, but the view is flagged as held and the frame is degraded. A held view is fused only while another view sees the subject afresh. A frame whose every view is held is lost, because the subject may have left every view and the held boxes then show only background. (Amended on 2026-12-09: whether a held view counted as valid was a setting.)

Exposing the status is additive: columns in the CSV files, and an additional ROS topic. It comes after the shared per-frame pipeline of ADR-0005. Both CSV files end with the status columns, and every processed frame has a row: a lost frame's values are NaN, and its row places the gap in time. Live runs also record each camera's capture time. The existing columns keep their names, order and values, and no existing ROS topic changes. Each rule is its own test-first change. On gap-free recordings the existing columns must stay identical, a live run gaining only the calibration frame's row. (Amended on 2026-12-09: no CSV format was to change, and a lost frame had no row, nor, in live runs, the calibration frame.)

## Considered options

- **Keep today's behaviour and only document it.** We rejected it. Today a missing landmark becomes zero, a stale detection becomes a measurement, and nothing tells a consumer that tracking was lost.
- **Restart after a configurable lost duration**, as first decided. We rejected it on measurements: 431 synthetic gaps in COMFI walking and welding trials of three subjects. How far the subject moved during the gap decided whether stepping on failed, not how long the gap lasted. An unneeded restart also worsened the pose: 5.4° against 2.6° after a one-frame gap during fast motion.
- **Restart when the last pose is far from the returning frame**, before stepping on. We rejected it. While walking, that distance exceeds any useful threshold after a one-frame gap. It restarted after 69 of the 117 one- or two-frame gaps, against 1 for the fit residual, and left more frames over 5° off: 225 against 198.
- **A threshold relative to each subject's usual residual.** It was marginally better on the same gaps, 190 against 198 frames over 5°, but needs state and a warm-up, so we did not take it.
- **A setting for whether held views count as valid**, fusing them always (the old behaviour) or never, as first decided. We removed it on measurements: 42 simulated exits from the views of three subjects in COMFI walking trials, scored against the mocap.
  - On a held box showing only background, NLF reports about 30 times a fresh view's uncertainty, so inverse-variance fusion already ignores it while any view is fresh. The two choices then tied, including on 74 natural holds (−0.001° on average).
  - When every view was held, fusing them gave up to ten frames of a pose from the background, with joint errors up to 49° (RMS over the joints). After a short exit the gap recovery never ran.
- **The status in a separate file, and no row for a lost frame.** We rejected both. A separate file has to be joined to the others frame by frame, and a frame without a row hides its gap, so a recording cannot be resampled in time. The cost: a reader that loads a file whole, rather than by column name, now meets words in the status columns.
