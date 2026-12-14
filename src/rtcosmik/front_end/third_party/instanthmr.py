"""InstantHMR inference with onnxruntime: person crops in, MHR pose, 3D keypoints and mesh out.

Vendored from InstantHMR (https://github.com/Naturalpad-studio/InstantHMR),
``instanthmr/inference.py`` at commit 6b187eada5cf1deac6a2eaa1a85edcad7bfba660,
with ``JOINT_NAMES`` from ``instanthmr/skeleton.py``; Apache License 2.0
(LICENSE.instanthmr beside this file). The model weights are not vendored:
they come under the SAM License (scripts/bash/fetch_instanthmr.sh).

Changed for RT-COSMIK:

- ``predict`` takes the camera's ``principal_point``, which the CLIFF condition
  and the fit graph's camera use instead of the image centre: calibrated
  cameras' optical centres are off it, and moving the image instead would cost
  a warp per frame.
- ``predict`` takes ``bgr=True`` for BGR images: each crop's channels are
  swapped, not the whole frame's.
- The model, body graph and TensorRT cache paths are given; nothing is
  downloaded; a model built without the body graph (``body_path=None``) can
  only ``estimate``. The pose filter across frames is left out.
- ``predict`` is split into ``estimate`` (the network and fit, per person)
  and ``bodies`` (the body graph, for any number of people at once), so that
  several views' people go through the body graph in one call.
- ``_crop``'s geometry is ``crop_geometry``; ``fit_crops`` gives it for a
  box's fit crops and ``estimate_crops`` runs the fit on crops already cut in
  CUDA memory (bound, not copied), so that the crops can be cut on the GPU.
- ``device_id`` names the GPU, for the sessions and the CUDA memory bound to
  them, which was GPU 0's: crops cut on another GPU were read as GPU 0's memory.
"""
from __future__ import annotations

import base64
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CROP_EXPAND = 1.2
# Focal used when the camera is not calibrated, as a multiple of the image diagonal
# (about 50 degrees of horizontal field of view on a 16:9 frame).
FOCAL_FALLBACK_DIAG = 1.05
# The kinematic-fit graphs' crop scales (0.9 and 0.7 of the box) were chosen on ground-truth person boxes; RF-DETR's
# boxes are tighter (median long side 0.866 of the ground-truth box), so they are enlarged by this factor first.
DETECTOR_TO_GT_BOX = 1 / 0.866
DEVICES = ("cuda", "tensorrt", "cpu", "coreml")


@dataclass
class HMRPrediction:
    """One person. Pixel coordinates are in the full frame; 3D is in metres, camera axes
    (x right, y down, z forward), with `*_local` centred on the body and `*_cam` in camera space."""

    bbox: np.ndarray                    # (4,) x1, y1, x2, y2
    confidence: float
    joints_2d: np.ndarray               # (70, 2) pixels
    joints_3d_local: np.ndarray         # (70, 3)
    cam_trans: np.ndarray               # (3,)
    mhr_params: np.ndarray              # (204,) MHR model parameters
    shape_params: np.ndarray            # (45,) MHR identity coefficients
    focal_length: float                 # pixels, the camera the 3D is expressed in
    image_shape: tuple[int, int]        # (H, W)
    vertices_local: np.ndarray          # (18439, 3)

    @property
    def joints_3d_cam(self) -> np.ndarray:
        return self.joints_3d_local + self.cam_trans

    @property
    def vertices_cam(self) -> np.ndarray:
        return self.vertices_local + self.cam_trans


def providers_for(device: str, max_batch: int = 1, image_size: int = 288,
                  cache_dir: str | Path = "models/trt_cache") -> list:
    """onnxruntime execution providers for a device name, always ending on the CPU."""
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    if device == "tensorrt":
        try:
            import tensorrt_libs  # noqa: F401  (loads libnvinfer for onnxruntime)
        except ImportError as e:
            raise RuntimeError("TensorRT is not installed: pip install tensorrt-cu12==10.15.*") from e
        if "TensorrtExecutionProvider" not in available:
            raise RuntimeError("this onnxruntime build has no TensorRT support: install onnxruntime-gpu")
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        shape = lambda n: f"image:{n}x3x{image_size}x{image_size},cliff_cond:{n}x3"  # noqa: E731
        trt = {"trt_fp16_enable": True, "trt_engine_cache_enable": True, "trt_engine_cache_path": str(cache_dir),
               "trt_timing_cache_enable": True, "trt_profile_min_shapes": shape(1),
               "trt_profile_opt_shapes": shape(max_batch), "trt_profile_max_shapes": shape(max_batch)}
        return [("TensorrtExecutionProvider", trt), "CUDAExecutionProvider", "CPUExecutionProvider"]
    if device == "cuda":
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError("CUDA is not available in this onnxruntime build: install onnxruntime-gpu")
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if device == "coreml" and "CoreMLExecutionProvider" in available:
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class InstantHMR:
    """An exported InstantHMR graph and the MHR body graph that turns its output into 3D.

    The graph is either a network (`instanthmr-<size>.onnx`) or a network + kinematic fit
    (`instanthmr-<size>-fit<1|2>.onnx`, read from its metadata), which refines the pose on 1 or 2 crops per
    person. `device` runs it ("cuda", "tensorrt", "cpu" or "coreml"); the body graph runs on CUDA when the
    graph does, else on the CPU. `focal` is the camera focal length in pixels when it is known; otherwise
    1.05 x the image diagonal is assumed. `max_batch` is the most people predicted in one call; `trt_cache`
    keeps the TensorRT engines. `device_id` is the CUDA device everything runs on, and the memory
    `estimate_crops` reads is on.
    """

    def __init__(self, model_path: str | Path, body_path: str | Path | None, device: str = "cuda",
                 focal: float | None = None, max_batch: int = 4, trt_cache: str | Path = "models/trt_cache",
                 device_id: int = 0):
        import onnxruntime as ort

        if device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}")
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        ort.set_default_logger_severity(3)
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3

        probe = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        meta = probe.get_modelmeta().custom_metadata_map
        self.input_size = int(meta.get("image_size", 288))
        self.cliff_focal = meta.get("cliff_focal", "true") == "true"
        self.n_crops = int(meta.get("crops", 0))            # 0: a network graph; 1 or 2: network + kinematic fit
        self.scales = tuple(float(v) for v in meta["crop_scales"].split(",")) if self.n_crops else (1.0,)
        del probe
        if self.n_crops:
            providers = _fit_providers(device, Path(model_path).stem, trt_cache)
        else:
            providers = providers_for(device, max_batch, self.input_size, trt_cache)
        self.device_id = device_id
        providers = _with_device(providers, device_id)
        self.network = ort.InferenceSession(str(model_path), sess_options=options, providers=providers)
        self.provider = self.network.get_providers()[0]
        self.focal = focal
        self.max_batch = max_batch
        self._binding = None
        if self.n_crops and self.provider == "CUDAExecutionProvider":
            self._bind_cuda_graph(ort)

        self.body = self.faces = None
        if body_path is not None:
            self.body = ort.InferenceSession(str(body_path), sess_options=options,
                                             providers=_with_device(providers_for(
                                                 "cuda" if device in ("cuda", "tensorrt") else "cpu"), device_id))
            self.faces = np.frombuffer(base64.b64decode(self.body.get_modelmeta().custom_metadata_map["mesh_faces"]),
                                       "<i4").reshape(-1, 3)

    def focal_px(self, h: int, w: int, focal: float | None = None) -> float:
        f = focal if focal is not None else self.focal
        if f is not None:
            return float(f)
        return (FOCAL_FALLBACK_DIAG if self.cliff_focal else 1.0) * math.hypot(h, w)

    def predict(self, image: np.ndarray, bboxes: Sequence, confidences: Sequence[float] | None = None,
                focal: float | None = None, principal_point: Sequence[float] | None = None,
                bgr: bool = False) -> list[HMRPrediction]:
        """All people of one frame. `bboxes` are tight person boxes (as a detector gives them), x1 y1 x2 y2;
        `principal_point` (cx, cy) defaults to the image centre; `bgr` says the image is BGR, not RGB."""
        if len(bboxes) == 0:
            return []
        h, w = image.shape[:2]
        f = self.focal_px(h, w, focal)
        boxes = [np.asarray(b, np.float32) for b in bboxes]
        outs = self.estimate(image, boxes, focal, principal_point, bgr)
        joints_3d, vertices = self.bodies(outs["mhr_params"], outs["shape_params"])
        confidences = confidences if confidences is not None else [1.0] * len(boxes)
        return [HMRPrediction(bbox=boxes[i], confidence=float(confidences[i]), joints_2d=outs["joints_2d"][i],
                              joints_3d_local=joints_3d[i], cam_trans=outs["cam_trans"][i],
                              mhr_params=outs["mhr_params"][i], shape_params=outs["shape_params"][i],
                              focal_length=f, image_shape=(h, w), vertices_local=vertices[i])
                for i in range(len(boxes))]

    def estimate(self, image: np.ndarray, bboxes: Sequence, focal: float | None = None,
                 principal_point: Sequence[float] | None = None, bgr: bool = False) -> dict[str, np.ndarray]:
        """The network (and fit) outputs for the boxes of one image, one row per box: `mhr_params`,
        `shape_params`, `cam_trans` and `joints_2d` in pixels, without the body graph (:meth:`bodies`)."""
        h, w = image.shape[:2]
        f = self.focal_px(h, w, focal)
        centre = (w / 2.0, h / 2.0) if principal_point is None else tuple(map(float, principal_point))
        boxes = [np.asarray(b, np.float32) for b in bboxes]
        return (self._estimate_fit(image, boxes, f, centre, bgr) if self.n_crops
                else self._estimate(image, boxes, f, centre, bgr))

    def bodies(self, mhr_params: np.ndarray, shape_params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`joints_3d` (N, 70, 3) and `vertices` (N, 18439, 3), centred on the body, for N people at once."""
        return tuple(self.body.run(["joints_3d", "vertices"], {"mhr_params": mhr_params,
                                                               "shape_params": shape_params}))

    def _estimate(self, image_rgb, boxes, f, centre, bgr) -> dict[str, np.ndarray]:
        """The network graph: one crop per person, batches of up to `max_batch`; 2D in pixels."""
        names = ["mhr_params", "shape_params", "cam_trans", "joints_2d"]
        crops, cliffs, squares = zip(*(self._crop(image_rgb, b, 1.0, f, centre, bgr) for b in boxes))
        crops = np.stack([_normalise(c) for c in crops])
        cliffs = np.stack(cliffs)
        chunks = [self.network.run(names, {"image": crops[i:i + self.max_batch], "cliff_cond": cliffs[i:i + self.max_batch]})
                  for i in range(0, len(crops), self.max_batch)]
        outs = {k: np.concatenate([c[j] for c in chunks]) for j, k in enumerate(names)}
        sq = np.asarray(squares, np.float32)                                    # (P, 4) x1, y1, w, h
        outs["joints_2d"] = (outs["joints_2d"] + 1.0) * 0.5 * sq[:, None, 2:] + sq[:, None, :2]
        return outs

    def _estimate_fit(self, image_rgb, boxes, f, centre, bgr) -> dict[str, np.ndarray]:
        """The network + fit graph: one call per person on its 1 or 2 crops; 2D in pixels."""
        cam = np.array([[f, centre[0], centre[1]]], np.float32)
        per_person = []
        for b in boxes:
            c, half = (b[:2] + b[2:]) / 2, (b[2:] - b[:2]) * DETECTOR_TO_GT_BOX / 2
            gt_box = np.concatenate([c - half, c + half])
            crops, cliffs, squares = zip(*(self._crop(image_rgb, gt_box, s, f, centre, bgr) for s in self.scales))
            per_person.append(self._run_fit({"image": np.stack(crops), "cliff_cond": np.stack(cliffs),
                                             "crop_box": np.asarray(squares, np.float32), "cam": cam}))
        return {k: np.concatenate([o[k] for o in per_person]) for k in per_person[0]}

    def _run_fit(self, feeds: dict) -> dict[str, np.ndarray]:
        names = ["mhr_params", "shape_params", "cam_trans", "joints_2d"]
        if self._binding is None:
            return dict(zip(names, self.network.run(names, feeds)))
        for k, v in feeds.items():
            self._inputs[k].update_inplace(np.ascontiguousarray(v))
        self.network.run_with_iobinding(self._binding)
        return dict(zip(names, (o.numpy() for o in self._binding.get_outputs())))

    def _bind_cuda_graph(self, ort) -> None:
        """ORT CUDA: fixed device buffers for every input and output, so the first run is captured as one CUDA
        graph and every later run replays it."""
        n, s = self.n_crops, self.input_size
        shapes = {"image": ((n, s, s, 3), np.uint8), "cliff_cond": ((n, 3), np.float32),
                  "crop_box": ((n, 4), np.float32), "cam": ((1, 3), np.float32)}
        self._inputs = {k: ort.OrtValue.ortvalue_from_numpy(np.zeros(*v), "cuda", self.device_id)
                        for k, v in shapes.items()}
        self._binding = self.network.io_binding()
        for k, v in self._inputs.items():
            self._binding.bind_ortvalue_input(k, v)
        for k in ("mhr_params", "shape_params", "cam_trans", "joints_2d"):
            self._binding.bind_output(k, "cuda", self.device_id)

    def warmup(self, max_batch: int = 1) -> None:
        image = np.zeros((480, 640, 3), np.uint8)
        for n in sorted({1, max_batch}):
            self.predict(image, [[200, 100, 400, 450]] * n)

    def crop_geometry(self, bbox: np.ndarray, scale: float, focal: float, centre: tuple, w: int, h: int):
        """The geometry of `_crop`: the sampling map (sx, ox, sy, oy), which takes crop pixel (u, v) to image
        pixel (sx u + ox, sy v + oy); the CLIFF vector; the pixel square (x, y, width, height)."""
        x1, y1, x2, y2 = np.asarray(bbox, np.float64)
        cx, cy, size = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * scale
        if self.cliff_focal:
            cliff = [math.atan((cx - centre[0]) / focal), math.atan((cy - centre[1]) / focal), size / focal]
        else:
            cliff = [2 * cx / w - 1, 2 * cy / h - 1, size / max(w, h)]
        side = size * CROP_EXPAND
        ix1, iy1 = math.floor(cx - side / 2), math.floor(cy - side / 2)
        ix2, iy2 = math.ceil(cx - side / 2 + side), math.ceil(cy - side / 2 + side)
        s = self.input_size
        sx, sy = (ix2 - ix1) / s, (iy2 - iy1) / s
        return ((sx, ix1 + 0.5 * sx - 0.5, sy, iy1 + 0.5 * sy - 0.5), np.asarray(cliff, np.float32),
                (float(ix1), float(iy1), float(ix2 - ix1), float(iy2 - iy1)))

    def _crop(self, image_rgb: np.ndarray, bbox: np.ndarray, scale: float, focal: float,
              centre: tuple, bgr: bool = False):
        """The square 1.2x crop of the box scaled by `scale` about its centre, as uint8, cut and resized by one
        affine warp (the same sampling as cropping then resizing); its CLIFF vector and pixel square."""
        h, w = image_rgb.shape[:2]
        (sx, ox, sy, oy), cliff, square = self.crop_geometry(bbox, scale, focal, centre, w, h)
        s = self.input_size
        m = np.array([[sx, 0, ox], [0, sy, oy]], np.float64)
        crop = cv2.warpAffine(image_rgb, m, (s, s), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        if bgr:
            crop = np.ascontiguousarray(crop[..., ::-1])
        return crop, cliff, square

    def fit_crops(self, bboxes: Sequence, w: int, h: int, focal: float | None = None,
                  principal_point: Sequence[float] | None = None) -> list:
        """For each box, the geometry of its fit crops, as `_estimate_fit` cuts them (the box enlarged, then each
        of `scales`): (sampling maps, CLIFF vectors, pixel squares), for crops cut elsewhere (`estimate_crops`)."""
        f = self.focal_px(h, w, focal)
        centre = (w / 2.0, h / 2.0) if principal_point is None else tuple(map(float, principal_point))
        out = []
        for b in bboxes:
            b = np.asarray(b, np.float32)
            c, half = (b[:2] + b[2:]) / 2, (b[2:] - b[:2]) * DETECTOR_TO_GT_BOX / 2
            gt_box = np.concatenate([c - half, c + half])
            maps, cliffs, squares = zip(*(self.crop_geometry(gt_box, s, f, centre, w, h) for s in self.scales))
            out.append((list(maps), np.stack(cliffs), np.asarray(squares, np.float32)))
        return out

    def estimate_crops(self, pointer: int, cliffs: np.ndarray, squares: np.ndarray, focal: float,
                       principal_point: Sequence[float]) -> dict[str, np.ndarray]:
        """`estimate` for one person whose fit crops are already cut: (n_crops, size, size, 3) uint8 RGB in CUDA
        memory at `pointer` (on `device_id`), as `fit_crops` describes them, bound to the fit graph without a copy."""
        names = ["mhr_params", "shape_params", "cam_trans", "joints_2d"]
        binding = self.network.io_binding()
        binding.bind_input("image", "cuda", self.device_id, np.uint8,
                           (self.n_crops, self.input_size, self.input_size, 3), pointer)
        binding.bind_cpu_input("cliff_cond", np.ascontiguousarray(cliffs, np.float32))
        binding.bind_cpu_input("crop_box", np.ascontiguousarray(squares, np.float32))
        binding.bind_cpu_input("cam", np.array([[focal, *principal_point]], np.float32))
        for name in names:
            binding.bind_output(name, "cpu")
        self.network.run_with_iobinding(binding)
        return dict(zip(names, binding.copy_outputs_to_cpu()))


def _normalise(crop: np.ndarray) -> np.ndarray:
    """uint8 HWC -> ImageNet-normalised float32 CHW, the network graphs' input."""
    return np.ascontiguousarray(((crop.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1))


def _with_device(providers: list, device_id: int) -> list:
    """`providers` with the GPU ones on CUDA device `device_id`."""
    out = []
    for provider in providers:
        name, options = provider if isinstance(provider, tuple) else (provider, None)
        if name in ("TensorrtExecutionProvider", "CUDAExecutionProvider"):
            provider = (name, {**(options or {}), "device_id": device_id})
        out.append(provider)
    return out


def _fit_providers(device: str, name: str, cache_dir: str | Path = "models/trt_cache") -> list:
    """Providers for a fit graph (fixed shapes): TensorRT in fp16 with a cached engine, or ORT CUDA with CUDA graphs."""
    if device == "tensorrt":
        providers = providers_for(device)                 # checks the installation
        cache = Path(cache_dir) / name
        cache.mkdir(parents=True, exist_ok=True)
        return [("TensorrtExecutionProvider", {"trt_fp16_enable": True, "trt_engine_cache_enable": True,
                                               "trt_engine_cache_path": str(cache), "trt_timing_cache_enable": True,
                                               "trt_timing_cache_path": str(cache)}), *providers[1:]]
    if device == "cuda":
        providers_for(device)
        return [("CUDAExecutionProvider", {"enable_cuda_graph": "1"}), "CPUExecutionProvider"]
    return providers_for(device)


# From instanthmr/skeleton.py: the MHR70 keypoints, in the order of joints_3d and joints_2d.
JOINT_NAMES: list[str] = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",          # 0-4
    "left_shoulder", "right_shoulder",                                  # 5-6
    "left_elbow", "right_elbow",                                        # 7-8
    "left_hip", "right_hip",                                            # 9-10
    "left_knee", "right_knee",                                          # 11-12
    "left_ankle", "right_ankle",                                        # 13-14
    "left_big_toe_tip", "left_small_toe_tip", "left_heel",              # 15-17
    "right_big_toe_tip", "right_small_toe_tip", "right_heel",           # 18-20
    "right_thumb_tip", "right_thumb_first_joint",
    "right_thumb_second_joint", "right_thumb_third_joint",              # 21-24
    "right_index_tip", "right_index_first_joint",
    "right_index_second_joint", "right_index_third_joint",              # 25-28
    "right_middle_tip", "right_middle_first_joint",
    "right_middle_second_joint", "right_middle_third_joint",            # 29-32
    "right_ring_tip", "right_ring_first_joint",
    "right_ring_second_joint", "right_ring_third_joint",                # 33-36
    "right_pinky_tip", "right_pinky_first_joint",
    "right_pinky_second_joint", "right_pinky_third_joint",              # 37-40
    "right_wrist",                                                      # 41
    "left_thumb_tip", "left_thumb_first_joint",
    "left_thumb_second_joint", "left_thumb_third_joint",                # 42-45
    "left_index_tip", "left_index_first_joint",
    "left_index_second_joint", "left_index_third_joint",                # 46-49
    "left_middle_tip", "left_middle_first_joint",
    "left_middle_second_joint", "left_middle_third_joint",              # 50-53
    "left_ring_tip", "left_ring_first_joint",
    "left_ring_second_joint", "left_ring_third_joint",                  # 54-57
    "left_pinky_tip", "left_pinky_first_joint",
    "left_pinky_second_joint", "left_pinky_third_joint",                # 58-61
    "left_wrist",                                                       # 62
    "left_olecranon", "right_olecranon",                                # 63-64
    "left_cubital_fossa", "right_cubital_fossa",                        # 65-66
    "left_acromion", "right_acromion",                                  # 67-68
    "neck",                                                             # 69
]
