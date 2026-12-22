---
status: accepted
---

# The release configuration has no paper profile, and its defaults stay put until validated on the full model

The settings file of the release states what runs. There is no `paper_evaluation` switch, no paper or OpenCap dictionaries, and no step that rewrites settings after they are loaded. Mechanisms developed for the paper come in as plain, explicit options, each defaulting to today's behaviour: marker subsets, joint locks, the One-Euro filter and alternative fusion rules.

The defaults stay at the values `main` has today:
- Butterworth low-pass filter of order 4 at 10 Hz. Changed on 2026-12-22, by a change that validated it on the full model: the One-Euro filter at 1 Hz, beta 5 Hz per m/s ([Configuration](../configuration.md#filtering), [Accuracy](../accuracy.md)). The Butterworth stays an option (`filter_type = "lowpass"`).
- MHE horizon of 10
- inverse-variance fusion
- the full biomechanical model: 43 markers, 36 articulated DoF, floating pelvis, nothing locked

A default may change only in a dedicated change that validates the new value on the full model. Results measured on the paper's reduced parity model do not count as that validation.

On the resubmission branch, a paper flag that was on by default rewrote the filter, the horizon, the landmark map and the marker set at load time. It also locked seven joints. Every runtime, the ROS node included, silently ran the paper configuration. Reproducing the paper is the job of the frozen paper branch, not of the toolbox.

## Considered options

- **An opt-in named paper profile in the release.** We rejected it. It would keep paper vocabulary and fitted vertex lists in the public configuration, and they would have to stay valid while the runtime keeps changing, without anything checking them against the paper.
