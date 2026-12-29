"""NLF, the default pose estimator: its landmarks after the shared detection.

:class:`NLFEstimator` queries NLF (Neural Localizer Fields) at the points of
the SMPL-X template that stand for RT-COSMIK's landmarks, in the boxes
:class:`~rtcosmik.front_end.estimator.PoseEstimator` tracks.
"""
from pathlib import Path

import numpy as np
import torch
# NLF's TorchScript model calls torchvision::nms, an operator that only exists
# once torchvision is imported. Import it here instead of relying on ultralytics
# to have done it: recent ultralytics releases no longer import torchvision.
import torchvision  # noqa: F401

from rtcosmik.front_end.estimator import PoseEstimator
from rtcosmik.front_end.nlf import crops

#: How NLF runs (``settings.nlf_backend``): the released TorchScript model, or its
#: crop network as a TensorRT engine (:mod:`rtcosmik.front_end.nlf.crop_network`).
BACKENDS = ("torchscript", "tensorrt")

#: A view whose median NLF uncertainty over the landmarks is above this holds
#: nobody, whatever the trigger. Measured on a COMFI walking trial, each view in
#: turn: at most 0.036 with the person in view, 0.093 with their lower body
#: hidden behind a block, at least 0.955 from the first frame of the empty
#: room; over six full trials with the detector on every frame, at most 0.053,
#: and 0.049 in a box held while the person was still there.
LOST_UNCERTAINTY = 0.3


class NLFEstimator(PoseEstimator):
    """NLF's landmarks in the boxes of the shared detection
    (:class:`~rtcosmik.front_end.estimator.PoseEstimator`, whose arguments it
    takes too).

    NLF regresses, for each view, the 3D position of every template point of
    ``indices`` -- RT-COSMIK's landmarks -- with its 2D projection and its
    uncertainty. A view whose median uncertainty is above
    :data:`LOST_UNCERTAINTY` holds nobody, and is dropped.

    NLF runs as the released TorchScript model, or with ``backend="tensorrt"``
    as a TensorRT engine of its crop network: each view's box is then cropped
    on the GPU (:mod:`rtcosmik.front_end.nlf.crops`), all the crops go through
    the engine in one pass, and the landmarks are turned back into each
    camera's frame. The TorchScript model is then not loaded, but for the
    person's surface (``surface_indices``).

    Args:
        nlf_path: NLF TorchScript model; with the TensorRT backend, the weights
            the engine must have been built from.
        cano_path: canonical vertices of the SMPL-X template (``.npy``).
        backend: one of :data:`BACKENDS` (``settings.nlf_backend``).
        engine_path: the TensorRT engine, for the ``"tensorrt"`` backend
            (``settings.nlf_engine_path``).
        **arguments: :class:`~rtcosmik.front_end.estimator.PoseEstimator`'s.

    Raises:
        ValueError: an unknown backend, or more cameras than the engine takes;
            and :class:`~rtcosmik.front_end.estimator.PoseEstimator`'s.
        FileNotFoundError: the TensorRT backend without an engine file.
        RuntimeError: an engine built for other landmarks, other NLF weights,
            another TensorRT or another GPU
            (:class:`~rtcosmik.front_end.nlf.crop_network.CropEngine`); and
            :class:`~rtcosmik.front_end.estimator.PoseEstimator`'s.
    """

    def __init__(self, *, nlf_path, cano_path, backend="torchscript", engine_path=None, **arguments):
        self.nlf_path, self.cano_path = nlf_path, cano_path
        self.backend, self.engine_path = backend, engine_path
        super().__init__(**arguments)

    def _check_model(self, cameras):
        """Refuse an unknown backend, or a TensorRT one without its engine or
        with more cameras than it takes.

        Raises:
            ValueError: an unknown backend, or more cameras than the engine takes.
            FileNotFoundError: the TensorRT backend without its engine.
        """
        backend, engine_path = self.backend, self.engine_path
        if backend not in BACKENDS:
            raise ValueError(f"nlf_backend is {backend!r}; expected one of {BACKENDS}")
        if backend == "tensorrt":
            from rtcosmik.front_end.nlf.crop_network import MAX_CROPS
            if engine_path is None or not Path(engine_path).is_file():
                raise FileNotFoundError(f"no NLF engine at {engine_path}; build it with "
                                        "./rtcosmik setup (scripts/python/core/export_nlf_engine.py)")
            if cameras > MAX_CROPS:
                raise ValueError(f"{cameras} cameras, and the NLF engine takes at most "
                                 f"{MAX_CROPS} crops, one per camera")

    def _load_model(self):
        """Load NLF for :meth:`landmarks`, and for :meth:`surface` at the
        ``surface_indices`` vertices."""
        nlf_path, cano_path, engine_path = self.nlf_path, self.cano_path, self.engine_path
        backend, surface_indices = self.backend, self.surface_indices
        if backend == "tensorrt":
            from rtcosmik.front_end.nlf.crop_network import CropEngine
            self.logger.info(f"[INFO] Loading NLF engine at {engine_path}")
            self.engine = CropEngine(engine_path, nlf_path, self.indices, self.device)
        else:
            self.logger.info(f"[INFO] Loading NLF model at {nlf_path}")
            self.nlf0 = self.load_nlf(nlf_path)

            self.logger.info(f"[INFO] Loading canonical vertices at {cano_path}")
            cano = np.load(cano_path)
            pts = torch.from_numpy(cano[self.indices]).float().to(self.device)
            with torch.inference_mode():
                self.weights = self.nlf0.get_weights_for_canonical_points(pts)

        # The person's surface (surface()): the TorchScript model at those
        # template vertices, whichever backend estimates the landmarks; and at the
        # landmarks, which place it (_surface_out).
        if surface_indices is not None:
            self._surface_model = (self.nlf0 if backend == "torchscript"
                                   else self.load_nlf(nlf_path))
            vertices = torch.from_numpy(
                np.load(cano_path)[[*surface_indices, *self.indices]]).float().to(self.device)
            with torch.inference_mode():
                self._surface_weights = self._surface_model.get_weights_for_canonical_points(vertices)

    def load_nlf(self, path: str):
        """Load the NLF TorchScript model on the device, optimized for inference."""
        model = torch.jit.load(path).eval().to(self.device)

        def _nop(*args, **kwargs):
            return None

        try:
            model.forward = _nop
        except Exception:
            pass
        
        try:
            model = torch.jit.optimize_for_inference(
                model,
                other_methods=["detect_poses_batched", "estimate_poses_batched", "get_weights_for_canonical_points"],
            )
        except RuntimeError as exc:
            self.logger.warning("[WARN] NLF optimize_for_inference skipped: %s", exc)

        return model

    @torch.inference_mode()
    def landmarks(self, imgs, boxes):
        """NLF's output for the boxes of each view, from the (C, 3, H, W) images.

        Per view, ``poses3d`` (N, J, 3) in millimetres in the camera's frame,
        ``poses2d`` (N, J, 2) in pixels and ``uncertainties`` (N, J), for its N
        boxes, in the backend chosen at construction.
        """
        out = self._landmarks(imgs, boxes)
        self._last_out = out        # for the surface
        return out

    def _landmarks(self, imgs, boxes):
        if self.backend == "torchscript":
            return self.nlf0.estimate_poses_batched(
                imgs, boxes, intrinsic_matrix=self.Kt, weights=self.weights, num_aug=1)
        counts = [len(box) for box in boxes]
        ids = [i for i, n in enumerate(counts) for _ in range(n)]
        boxes64 = torch.cat(boxes).double().cpu().numpy()
        images, K_crop, R = crops.crop_views(imgs, self._K64[ids], boxes64, ids)
        points, sigma = self.engine(images, K_crop)
        poses3d, poses2d = crops.to_camera_frame(points, R, self.Kt[ids])
        return {"poses3d": list(poses3d.split(counts)), "poses2d": list(poses2d.split(counts)),
                "uncertainties": list(sigma.split(counts))}

    def _surface_out(self, imgs, boxes):
        """The surface, at the distance of the last :meth:`landmarks`, whose boxes
        these are. NLF finds how far a person is from the points it is asked for:
        half out of the image, their surface came 8 cm nearer than their landmarks.
        So the landmarks are asked with it, and the whole moved onto the last ones,
        by the median of what they differ by."""
        out = self._surface_model.estimate_poses_batched(
            imgs, boxes, intrinsic_matrix=self.Kt, weights=self._surface_weights, num_aug=1)
        count = len(self.surface_indices)
        surface = {key: [view[:, :count] for view in views] for key, views in out.items()}
        surface["poses3d"] = [
            points + (landmarks - view[:, count:]).median(dim=1, keepdim=True).values if len(view) else points
            for points, view, landmarks in zip(surface["poses3d"], out["poses3d"], self._last_out["poses3d"])]
        return surface

    def _lost_views(self, uncertainties):
        """The views with an output whose median NLF uncertainty is above
        :data:`LOST_UNCERTAINTY`: their box holds nobody."""
        seen = [i for i, u in enumerate(uncertainties) if len(u)]
        if not seen:
            return []
        medians = torch.stack([uncertainties[i][0].float().median() for i in seen]).tolist()
        return [i for i, median in zip(seen, medians) if median > LOST_UNCERTAINTY]
