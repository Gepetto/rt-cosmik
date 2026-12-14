# OpenCap's LSTM marker augmenter, v0.3

The two models of this folder are OpenCap's LSTM marker augmenter, version 0.3:
`v0.3_lower` estimates 35 lower-body and trunk markers, `v0.3_upper` 8 arm markers,
from 2D-keypoint triangulations, the subject's height and mass. They come from the
OpenCap project (opencap-core, `MarkerAugmenter/LSTM/v0.3_lower` and `v0.3_upper`),
licensed under the Apache License 2.0 (`LICENSE`, the copy distributed with
opencap-core).

What changed: OpenCap distributes the models in Keras format (`model.json`,
`weights.h5`). Here they are converted to ONNX (`model.onnx`, tf2onnx 1.16.1) so that
they run with onnxruntime; the weights are OpenCap's. `mean.npy`, `std.npy` and
`metadata.json` (the inputs' normalisation and the reference keypoint) are
OpenCap's files, unchanged.

The baseline of the paper (`rtcosmik_paper/baseline.py`) runs them on the last 30
frames of RTMPose keypoints, as `rtcosmik_paper/augmenter.py` describes.
