---
status: accepted
---

# Missing observations never become measurements

The runtime follows one contract for missing and invalid data:

- **Status every frame.** Each frame carries a status of calibrating, tracking, degraded (fewer valid views than configured, or held detections) or lost (no valid view). It comes with the count of valid views and of consecutive lost frames.
- **No placeholder values.** A landmark with no valid view is reported as missing, never as a number. Missing landmarks used to be zero-filled. Until the IK can mask missing markers, a frame containing one is handled like a lost frame and kept out of the filter and the IK.
- **Recovery after a gap.** On the first valid frame after a gap, the filter is re-seeded from that frame and the IK steps on. If the stepped pose misses the frame's tracked landmarks by more than a configurable distance (root mean square), the IK is restarted on that frame and the subject's calibration is kept. Two restarts are at least a configurable interval apart, and each is reported. Before, both resumed across the gap as if no time had passed. (Amended on 2026-12-09: the trigger was a lost duration.)
- **Held detections.** When detection misses, the detector keeps reusing the previous box for a few frames to keep the identity stable, so the front end still produces a pose from that region. This is kept, but the view is flagged as held. Whether a held view counts as valid is a setting whose default preserves today's behaviour.

Exposing the status (a recorded file or column, an additional ROS topic) is additive. It comes after the shared per-frame pipeline of ADR-0005, and no existing CSV format or ROS topic changes. Each rule is its own test-first change, and outputs on gap-free recordings must stay identical.

## Considered options

- **Keep today's behaviour and only document it.** We rejected it. Today a missing landmark becomes zero, a stale detection becomes a measurement, and nothing tells a consumer that tracking was lost.
- **Restart after a configurable lost duration**, as first decided. We rejected it on measurements: 431 synthetic gaps in COMFI walking and welding trials of three subjects. How far the subject moved during the gap decided whether stepping on failed, not how long the gap lasted. An unneeded restart also worsened the pose: 5.4° against 2.6° after a one-frame gap during fast motion.
- **Restart when the last pose is far from the returning frame**, before stepping on. We rejected it. While walking, that distance exceeds any useful threshold after a one-frame gap. It restarted after 69 of the 117 one- or two-frame gaps, against 1 for the fit residual, and left more frames over 5° off: 225 against 198.
- **A threshold relative to each subject's usual residual.** It was marginally better on the same gaps, 190 against 198 frames over 5°, but needs state and a warm-up, so we did not take it.
