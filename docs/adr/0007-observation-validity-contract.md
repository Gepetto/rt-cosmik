---
status: accepted
---

# Missing observations never become measurements

The runtime follows one contract for missing and invalid data:

- **Status every frame.** Each frame carries a status of calibrating, tracking, degraded (fewer valid views than configured, or held detections) or lost (no valid view). It comes with the count of valid views and of consecutive lost frames.
- **No placeholder values.** A landmark with no valid view is reported as missing, never as a number. Missing landmarks used to be zero-filled. Until the IK can mask missing markers, a frame containing one is handled like a lost frame and kept out of the filter and the IK.
- **Recovery after a gap.** After a configurable lost duration, the filter and the MHE window are re-seeded from the next valid frame, and the subject's calibration is kept. Today they resume across the gap as if no time had passed.
- **Held detections.** When detection misses, the detector keeps reusing the previous box for a few frames to keep the identity stable, so the front end still produces a pose from that region. This is kept, but the view is flagged as held. Whether a held view counts as valid is a setting whose default preserves today's behaviour.

Exposing the status (a recorded file or column, an additional ROS topic) is additive. It comes after the shared per-frame pipeline of ADR-0005, and no existing CSV format or ROS topic changes. Each rule is its own test-first change, and outputs on gap-free recordings must stay identical.

## Considered options

- **Keep today's behaviour and only document it.** We rejected it. Today a missing landmark becomes zero, a stale detection becomes a measurement, and nothing tells a consumer that tracking was lost.
