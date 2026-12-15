---
status: accepted
---

# Only runtime code is ported from the paper branch; the online path never requires COMFI

A module from the resubmission branch is a candidate for the toolbox only if a runtime path uses it: live capture, replay, an offline run, calibration or engine export. It must also work without the evaluation protocol: no participant folds, no clock offsets, no reference data.

Paper-only code stays on the paper branch:
- fold definitions and the fold, leakage and fitted-map logic for landmark maps
- the paper package and scripts
- the marker augmenter of the RTMPose+LSTM baseline
- results, clock offsets and per-fold landmark maps
- the tickets and research notes

A test on the toolbox enforces the boundary. No core module may import fold, paper or script code. Importing the package and building default settings must work without COMFI and without a Git checkout.

COMFI is not excluded from the toolbox. It is a deliberate companion dataset for offline use and for demonstrating what the toolbox can do, and COMFI-specific offline or demo code is legitimate. The rule is narrower: the online runtime must never *require* COMFI, and COMFI-specific code stays identifiable and optional.

## Considered options

- **Porting the fold and landmark-map machinery as a generic "dataset split" feature.** We rejected it. It hard-codes the paper's participants, and nothing at runtime needs it.
