"""InstantHMR as the pose estimator: the shared detection, InstantHMR's landmarks.

``settings.pose_estimator = "instanthmr"`` replaces NLF by InstantHMR
(github.com/Naturalpad-studio/InstantHMR, vendored in
:mod:`rtcosmik.front_end.third_party.instanthmr`). Everything around the
landmarks is :class:`~rtcosmik.front_end.estimator.PoseEstimator`'s, as for NLF:
the detection (per view or tiled), boxes held for a few frames, crops widened
over a partly hidden person. The landmarks are those of
:mod:`rtcosmik.front_end.mhr` on InstantHMR's MHR mesh, with the 2-crop
kinematic fit.

Its fit graph takes one person per call. The crops of every view are cut at
once on the GPU, from the images uploaded for detection; the views then go
through the fit graph at once, each with its own session, on threads (ONNX
Runtime releases the GIL), reading their crops in place; then through the body
graph in one call. It runs on ONNX Runtime's TensorRT provider, whose engine
is built once for the GPU (about 2.5 minutes) and cached in
``instanthmr_dir/trt_cache``. Without TensorRT it runs on the CUDA provider,
the views one after the other, their crops cut on the CPU: the CUDA graphs
that provider captures break when captured on threads at once.

Its fit graph takes one person per call, so InstantHMR stays slower than NLF,
which takes every view's crop in one call (docs/throughput.md).

InstantHMR gives no uncertainty: the views are averaged, and a view is never
dropped for holding nobody, as NLF's uncertainty would drop it. For the same
reason its detector runs on every frame: with ``detection_trigger =
"when_lost"`` nothing would tell that a view lost the person, and the view
would be fused as seen until the end.

The files, in ``settings.instanthmr_dir`` (scripts/bash/fetch_instanthmr.sh):
the model ``instanthmr-<instanthmr_model>-fit2.onnx``, its body model
``mhr-body.onnx`` and MHR's ``mhr2smplx_mapping.npz``. The weights come under
the SAM License; only ``medium-commercial`` allows commercial use.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from rtcosmik.front_end.mhr import MHRLandmarks
from rtcosmik.front_end.third_party.instanthmr import JOINT_NAMES, InstantHMR, providers_for
from rtcosmik.front_end.estimator import PoseEstimator

FETCH = "scripts/bash/fetch_instanthmr.sh"


def instanthmr_files(directory, model):
    """The model, body model and mapping files of ``model`` in ``directory``."""
    directory = Path(directory)
    return {"model": directory / f"instanthmr-{model}-fit2.onnx",
            "body": directory / "mhr-body.onnx",
            "mapping": directory / "mhr2smplx_mapping.npz"}


class InstantHMREstimator(PoseEstimator):
    """InstantHMR's landmarks in the boxes of the shared detection
    (:class:`~rtcosmik.front_end.estimator.PoseEstimator`).

    Args:
        instanthmr_dir: the folder of the files (see the module).
        instanthmr_model: ``"medium-commercial"`` or ``"medium"``.
        marker_names: the landmarks' names, in the order of ``indices``.
        **arguments: :class:`~rtcosmik.front_end.estimator.PoseEstimator`'s.

    Raises:
        ValueError: ``trigger="when_lost"``, before anything loads: no
            uncertainty says when a view loses the person, so a view they left
            would be fused as seen until the end (the settings make it
            ``"every_frame"``).
        FileNotFoundError: a file is missing, before anything loads.
    """

    def __init__(self, *, instanthmr_dir, instanthmr_model, marker_names, **arguments):
        if arguments.get("trigger") == "when_lost":
            raise ValueError("InstantHMR cannot tell when a view loses the person: its detector "
                             "runs on every frame (trigger='every_frame'), not 'when_lost'")
        self._files = instanthmr_files(instanthmr_dir, instanthmr_model)
        self._marker_names = list(marker_names)
        super().__init__(**arguments)

    def _check_model(self, cameras):
        missing = [str(path) for path in self._files.values() if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"InstantHMR's files are missing: {', '.join(missing)}; "
                                    f"download them with {FETCH}")
        self._cameras = cameras

    def _load_model(self):
        model, cache = self._files["model"], self._files["model"].parent / "trt_cache"
        device = self._device(model, cache)
        # The GPU the crops are cut on: ONNX Runtime reads them there by address.
        index = torch.device(self.device).index
        gpu = torch.cuda.current_device() if index is None else index
        self.logger.info(f"[INFO] Loading InstantHMR at {model}")
        # The first session also holds the body graph, for every view at once. On
        # TensorRT each further camera gets its own session, run on a thread; on
        # CUDA the views run one after the other, as the CUDA graphs it captures
        # break when captured on threads at once.
        self.hmr = InstantHMR(model, self._files["body"], device=device, max_batch=1, trt_cache=cache,
                              device_id=gpu)
        self._sessions = [self.hmr]
        self._pool = None
        if device == "tensorrt":
            self._sessions += [InstantHMR(model, None, device=device, max_batch=1, trt_cache=cache,
                                          device_id=gpu)
                               for _ in range(self._cameras - 1)]
            self._pool = ThreadPoolExecutor(max_workers=self._cameras, thread_name_prefix="instanthmr")
        self.logger.info(f"[INFO] InstantHMR runs on {self.hmr.provider}")
        self._landmarks = MHRLandmarks(self._files["mapping"], self.hmr.faces, self.indices,
                                       self._marker_names, JOINT_NAMES)
        self._surface = (MHRLandmarks(self._files["mapping"], self.hmr.faces, list(self.surface_indices))
                         if self.surface_indices is not None else None)
        self._meshes = []    # per view, the last call's (vertices, keypoints) in metres, or None

    def _device(self, model, cache):
        """TensorRT when ONNX Runtime has it, else CUDA, said in the log."""
        try:
            providers_for("tensorrt")
        except RuntimeError as exc:
            self.logger.warning(f"[WARN] InstantHMR runs on CUDA, slower than on TensorRT: {exc}")
            return "cuda"
        if not list((cache / model.stem).glob("*.engine")):
            self.logger.info("[INFO] Building InstantHMR's TensorRT engine for this GPU, once: "
                             "about 2.5 minutes")
        return "tensorrt"

    @torch.inference_mode()
    def landmarks(self, imgs, boxes):
        """InstantHMR's output for the box of each view, in the form of NLF's.

        Per view, ``poses3d`` (N, J, 3) in millimetres in the camera's frame,
        ``poses2d`` (N, J, 2) in pixels, and no uncertainty (empty). The images
        are read from the BGR frames :meth:`preprocess_batch` copied, which
        ``imgs`` was uploaded from. The views' fits run at once, on their
        sessions; the body graph runs once for all of them.
        """
        xyxy = [[np.concatenate((b[:2], b[:2] + b[2:]))
                 for b in box.detach().double().cpu().numpy().reshape(-1, 4)] for box in boxes]
        people = self._fit_threaded(imgs, xyxy) if self._pool else self._fit_one_by_one(xyxy)
        counts = [len(view_boxes) for view_boxes in xyxy]
        joints = vertices = np.zeros((0, 0, 3), np.float32)
        if people:
            joints, vertices = self.hmr.bodies(np.concatenate([fit["mhr_params"] for fit in people]),
                                               np.concatenate([fit["shape_params"] for fit in people]))
            shift = np.concatenate([fit["cam_trans"] for fit in people])[:, None, :]
            joints, vertices = joints + shift, vertices + shift
        out = {"poses3d": [], "poses2d": [], "uncertainties": []}
        self._meshes = []
        start = 0
        for view, count in enumerate(counts):
            view_vertices, view_joints = vertices[start:start + count], joints[start:start + count]
            start += count
            points = (self._landmarks(view_vertices, view_joints) if count
                      else np.zeros((0, len(self.indices), 3)))
            self._meshes.append(list(zip(view_vertices, view_joints)))
            out["poses3d"].append(torch.from_numpy((points * 1000.0).astype(np.float32)))
            out["poses2d"].append(torch.from_numpy(_project(points, self._K64[view])))
            out["uncertainties"].append(torch.zeros((0, len(self.indices))))
        return out

    def _camera(self, view):
        K = self._K64[view]
        return float(np.sqrt(K[0, 0] * K[1, 1])), (float(K[0, 2]), float(K[1, 2]))

    def _fit_threaded(self, imgs, xyxy):
        """Each view's fit, its crops cut on the GPU from the uploaded (C, 3, H, W) RGB
        images, on its own session and thread; one result per view with boxes."""
        people = []      # (view, focal, centre, cliffs, squares, first crop) per person
        maps, views = [], []
        for view, view_boxes in enumerate(xyxy):
            focal, centre = self._camera(view)
            for crop_maps, cliffs, squares in self.hmr.fit_crops(view_boxes, self.W, self.H, focal, centre):
                people.append((view, focal, centre, cliffs, squares, len(maps)))
                maps += crop_maps
                views += [view] * len(crop_maps)
        if not people:
            return []
        crops = _gpu_crops(imgs, maps, views, self.hmr.input_size)
        # Written before ONNX Runtime reads it, on the crops' GPU.
        torch.cuda.current_stream(crops.device).synchronize()
        step = crops[0].numel()
        futures = [self._pool.submit(self._sessions[view].estimate_crops,
                                     crops.data_ptr() + first * step, cliffs, squares, focal, centre)
                   for view, focal, centre, cliffs, squares, first in people]
        fits = [future.result() for future in futures]
        by_view = {}
        for (view, *_), fit in zip(people, fits):
            by_view.setdefault(view, []).append(fit)
        del crops     # read by every fit above
        return [{key: np.concatenate([fit[key] for fit in by_view[view]]) for key in by_view[view][0]}
                for view in sorted(by_view)]

    def _fit_one_by_one(self, xyxy):
        """Each view's fit in turn, cropped on the CPU (the CUDA provider's path)."""
        return [self.hmr.estimate(self._cpu_pinned_np[view], view_boxes, *self._camera(view), True)
                for view, view_boxes in enumerate(xyxy) if view_boxes]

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


def _gpu_crops(imgs, maps, views, size):
    """(K, size, size, 3) uint8 crops of the (C, 3, H, W) [0, 1] images, one per
    sampling map (sx, ox, sy, oy) of the view in ``views``: crop pixel (u, v)
    samples image pixel (sx u + ox, sy v + oy), bilinearly, zero outside, as the
    vendored ``_crop`` warps on the CPU (to within its fixed-point rounding)."""
    H, W = imgs.shape[-2:]
    u = torch.arange(size, device=imgs.device, dtype=torch.float32)
    m = torch.tensor(maps, device=imgs.device, dtype=torch.float32)
    x = m[:, None, 0] * u + m[:, None, 1]
    y = m[:, None, 2] * u + m[:, None, 3]
    grid = torch.stack(torch.broadcast_tensors((2 * x[:, None, :] + 1) / W - 1,
                                               (2 * y[:, :, None] + 1) / H - 1), dim=-1)
    sampled = F.grid_sample(imgs[list(views)].float(), grid, mode="bilinear", padding_mode="zeros",
                            align_corners=False)
    return (sampled * 255.0).round_().clamp_(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()


def _project(points, K):
    """(N, J, 2) float32 pixels of (N, J, 3) points in metres in the camera's frame."""
    projected = points @ np.asarray(K, dtype=float).T
    return (projected[..., :2] / projected[..., 2:]).astype(np.float32)
