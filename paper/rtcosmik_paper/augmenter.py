"""OpenCap's LSTM marker augmenter (v0.3), run causally: anatomical markers from 2D-keypoint triangulations.

The baseline of the paper (RTMPose + LSTM) gives the augmenter, in each frame, the
last :data:`WINDOW` frames of 26 triangulated keypoints, and keeps its estimate for
the last one. Two models, trained by OpenCap, estimate the lower body (35 markers)
and the arms (8). The models are OpenCap's v0.3 LSTM models (opencap-core,
Apache-2.0) in ONNX format; ``models/`` holds them, as ``<part>/model.onnx`` with
the training statistics ``mean.npy`` and ``std.npy`` that normalise the inputs.

The computation is the one the baseline ran: each keypoint relative to the
mid-hip, divided by the subject's height, with the height and mass as two more
features, normalised; the model's output scaled back by the height in single
precision, then moved back to the mid-hip.
"""
from pathlib import Path

import numpy as np

#: The models' folder: OpenCap's v0.3 LSTM models, in ONNX format.
MODELS = Path(__file__).resolve().parent / "models" / "augmenter"
#: Frames of past context the LSTM is given.
WINDOW = 30
#: Halpe26 indices the models read: the lower body's 15 and the arms' 7.
MIDHIP = 19
FEATURES = {"lower": [18, 6, 5, 12, 11, 14, 13, 16, 15, 25, 24, 23, 22, 21, 20],
            "upper": [18, 6, 5, 8, 7, 10, 9]}


class Augmenter:
    """The two models, loaded once; :meth:`__call__` estimates the markers of a window's last frame."""

    def __init__(self, folder=MODELS):
        import onnxruntime as ort
        self.folder = Path(folder)
        self.sessions, self.stats = {}, {}
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1   # the runs go in parallel
        for part in FEATURES:
            path = self.folder / f"v0.3_{part}"
            self.sessions[part] = ort.InferenceSession(str(path / "model.onnx"), options,
                                                       providers=["CPUExecutionProvider"])
            self.stats[part] = (np.load(path / "mean.npy"), np.load(path / "std.npy"))

    def __call__(self, window, height, mass):
        """The 43 markers of the window's last frame, lower body then arms: a (129,) array.

        ``window``: ``(WINDOW, 26, 3)`` triangulated Halpe26 keypoints (m);
        ``height`` (m) and ``mass`` (kg): the subject's, as Python floats.
        """
        window = np.asarray(window)
        midhip = window[:, MIDHIP, :]
        estimates = []
        for part, features in FEATURES.items():
            centred = np.zeros_like(window)
            for i in features:
                centred[:, i, :] = window[:, i, :] - midhip
            inputs = (centred / height)[:, features, :].reshape(len(window), -1)
            inputs = np.concatenate((inputs, height * np.ones((len(window), 1)),
                                     mass * np.ones((len(window), 1))), axis=1)
            mean, std = self.stats[part]
            inputs -= mean
            inputs /= std
            session = self.sessions[part]
            outputs = session.run(None, {session.get_inputs()[0].name:
                                         inputs[None].astype(np.float32)})[0][0]
            scaled = outputs * height              # single precision, as the baseline ran
            markers = np.zeros(scaled.shape)
            for i in range(0, scaled.shape[1], 3):
                markers[:, i:i + 3] = scaled[:, i:i + 3] + midhip
            estimates.append(markers[-1])
        return np.concatenate(estimates)
