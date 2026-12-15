---
status: accepted
---

# Fusion keeps inverse-variance weighting by default; mean and median are options

Fusion combines the views' metric 3D landmarks. It keeps inverse-variance weighting as its default, both as the function's default and in the settings. Callers that pass no rule, such as the ROS node today, therefore keep their exact output. The unweighted `mean` and the per-axis `median` are added as named options:
- `median` is robust to one outlying view out of three or more
- `mean` is the simplest baseline, and the paper's configuration

An unknown rule name is an error, never a silent fallback.

The weighted median and the distance-scaled uncertainty helpers explored for the paper are not ported. The paper's own fusion study did not adopt them, and they would add research-only variants to the public API.

## Considered options

- **Making `mean` the default now.** The paper branch's measurements found mean and inverse-variance fusion equivalent, and the predicted uncertainty a weak predictor of error. But those measurements were taken on the reduced parity model. Switching now would change both standalone and ROS output on the full model without validation, which ADR-0002 forbids. A later change may switch the default with full-model evidence.
