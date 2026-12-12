"""InstantHMR as the pose estimator: the detection of NLF's, InstantHMR's landmarks.

``settings.pose_estimator = "instanthmr"`` replaces NLF by InstantHMR
(github.com/Naturalpad-studio/InstantHMR, vendored in
:mod:`rtcosmik.front_end.third_party.instanthmr`). Everything around the
landmarks is :class:`~rtcosmik.nlf.nlf.NLFEstimator`'s, inherited: the
detection (per view or tiled), the detector only when a view loses the person,
boxes held for a few frames, crops widened over a partly hidden person. The
landmarks are those of :mod:`rtcosmik.front_end.mhr` on InstantHMR's MHR mesh,
with the 2-crop kinematic fit, on ONNX Runtime's CUDA provider.

InstantHMR gives no uncertainty: the views are averaged, and a view is never
dropped for holding nobody, as NLF's uncertainty would drop it.

The files, in ``settings.instanthmr_dir`` (scripts/bash/fetch_instanthmr.sh):
the model ``instanthmr-<instanthmr_model>-fit2.onnx``, its body model
``mhr-body.onnx`` and MHR's ``mhr2smplx_mapping.npz``. The weights come under
the SAM License; only ``medium-commercial`` allows commercial use.
"""
from pathlib import Path

import numpy as np
import torch

from rtcosmik.front_end.mhr import MHRLandmarks
from rtcosmik.front_end.third_party.instanthmr import JOINT_NAMES, InstantHMR
from rtcosmik.nlf.nlf import NLFEstimator

FETCH = "scripts/bash/fetch_instanthmr.sh"


def instanthmr_files(directory, model):
    """The model, body model and mapping files of ``model`` in ``directory``."""
    directory = Path(directory)
    return {"model": directory / f"instanthmr-{model}-fit2.onnx",
            "body": directory / "mhr-body.onnx",
            "mapping": directory / "mhr2smplx_mapping.npz"}


class InstantHMREstimator(NLFEstimator):
    """:class:`~rtcosmik.nlf.nlf.NLFEstimator` with InstantHMR's landmarks.

    Args:
        instanthmr_dir: the folder of the files (see the module).
        instanthmr_model: ``"medium-commercial"`` or ``"medium"``.
        marker_names: the landmarks' names, in the order of ``indices``.
        **arguments: :class:`~rtcosmik.nlf.nlf.NLFEstimator`'s; its NLF ones
            are not read.

    Raises:
        FileNotFoundError: a file is missing, before anything loads.
    """

    def __init__(self, *, instanthmr_dir, instanthmr_model, marker_names, **arguments):
        self._files = instanthmr_files(instanthmr_dir, instanthmr_model)
        self._marker_names = list(marker_names)
        super().__init__(**arguments)

    def _check_model(self, backend, engine_path, cameras):
        missing = [str(path) for path in self._files.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"InstantHMR's files are missing: {', '.join(missing)}; "
                                    f"download them with {FETCH}")

    def _load_model(self, nlf_path, cano_path, backend, engine_path, surface_indices):
        self.logger.info(f"[INFO] Loading InstantHMR at {self._files['model']}")
        self.hmr = InstantHMR(self._files["model"], self._files["body"], device="cuda", max_batch=1,
                              trt_cache=self._files["model"].parent / "trt_cache")
        self.logger.info(f"[INFO] InstantHMR runs on {self.hmr.provider}")
        self._landmarks = MHRLandmarks(self._files["mapping"], self.hmr.faces, self.indices,
                                       self._marker_names, JOINT_NAMES)
        self._surface = (MHRLandmarks(self._files["mapping"], self.hmr.faces, list(surface_indices))
                         if surface_indices is not None else None)
        self._meshes = []    # per view, the last call's (vertices, keypoints) in metres, or None

    @torch.inference_mode()
    def landmarks(self, imgs, boxes):
        """InstantHMR's output for the box of each view, in the form of NLF's.

        Per view, ``poses3d`` (N, J, 3) in millimetres in the camera's frame,
        ``poses2d`` (N, J, 2) in pixels, and no uncertainty (empty). The images
        are read from the BGR frames :meth:`preprocess_batch` copied, which
        ``imgs`` was uploaded from.
        """
        out = {"poses3d": [], "poses2d": [], "uncertainties": []}
        self._meshes = []
        for view, box in enumerate(boxes):
            K = self._K64[view]
            xywh = box.detach().double().cpu().numpy().reshape(-1, 4)
            people = self.hmr.predict(self._cpu_pinned_np[view],
                                      [np.concatenate((b[:2], b[:2] + b[2:])) for b in xywh],
                                      focal=float(np.sqrt(K[0, 0] * K[1, 1])),
                                      principal_point=(K[0, 2], K[1, 2]), bgr=True)
            points = np.stack([self._landmarks(p.vertices_cam, p.joints_3d_cam) for p in people]) \
                if people else np.zeros((0, len(self.indices), 3))
            self._meshes.append([(p.vertices_cam, p.joints_3d_cam) for p in people])
            out["poses3d"].append(torch.from_numpy((points * 1000.0).astype(np.float32)))
            out["poses2d"].append(torch.from_numpy(_project(points, K)))
            out["uncertainties"].append(torch.zeros((0, len(self.indices))))
        return out

    def _surface_out(self, imgs, boxes):
        """The person's surface on the meshes of the last :meth:`landmarks` call."""
        out = {"poses3d": [], "poses2d": [], "uncertainties": []}
        for view, meshes in enumerate(self._meshes):
            points = (np.stack([self._surface(vertices) for vertices, _ in meshes]) if meshes
                      else np.zeros((0, len(self._surface.ids), 3)))
            out["poses3d"].append(torch.from_numpy((points * 1000.0).astype(np.float32)))
            out["poses2d"].append(torch.from_numpy(_project(points, self._K64[view])))
            out["uncertainties"].append(torch.zeros((0, len(self._surface.ids))))
        return out


def _project(points, K):
    """(N, J, 2) float32 pixels of (N, J, 3) points in metres in the camera's frame."""
    projected = points @ np.asarray(K, dtype=float).T
    return (projected[..., :2] / projected[..., 2:]).astype(np.float32)
