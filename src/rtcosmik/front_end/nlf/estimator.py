"""Per-view anatomical landmarks: person detection, then NLF.

:class:`NLFEstimator` detects the person in the images of every camera, in one
batch, and queries NLF (Neural Localizer Fields) at the points of the SMPL-X
template that stand for RT-COSMIK's landmarks. :func:`extract_views` turns its
output into :class:`Views`, the per-camera observations that
:func:`~rtcosmik.triangulation.triangulation.reconstruct_3d` fuses.
"""
import numpy as np
import torch
# NLF's TorchScript model calls torchvision::nms, an operator that only exists
# once torchvision is imported. Import it here instead of relying on ultralytics
# to have done it: recent ultralytics releases no longer import torchvision.
import torchvision  # noqa: F401
from ultralytics import YOLO
import logging
import time
import cv2
import meshcat
import meshcat.geometry as g
import meshcat.transformations as tf

from multiprocessing import Process, Array, Value, Lock, Barrier, Event, Queue
from pathlib import Path
from rtcosmik.triangulation.triangulation import reconstruct_3d

LOGGER = logging.getLogger(__name__)

# Re-exported: the front-end output, defined apart so that it loads without the GPU stack.
from rtcosmik.front_end.views import Views  # noqa: E402,F401

from rtcosmik.model_weights import TILED_CAMERAS, estimator_arguments
from rtcosmik.front_end import tiling
from rtcosmik.front_end.nlf import crops
from rtcosmik.utils.mp_utils import StopRequest

#: How NLF runs (``settings.nlf_backend``): the released TorchScript model, or its
#: crop network as a TensorRT engine (:mod:`rtcosmik.front_end.nlf.crop_network`).
BACKENDS = ("torchscript", "tensorrt")

#: How the detector sees the views (``settings.detection_mode``): one image per
#: view, or all of them tiled into one image (:mod:`rtcosmik.front_end.tiling`).
DETECTION_MODES = ("per_view", "tiled")

#: When the detector runs (``settings.detection_trigger``): on every frame, or
#: on the first frame and when a view loses the person, each view's box
#: following NLF's keypoints in between.
DETECTION_TRIGGERS = ("every_frame", "when_lost")

#: A view whose median NLF uncertainty over the landmarks is above this holds
#: nobody, whatever the trigger. Measured on a COMFI walking trial, each view in
#: turn: at most 0.036 with the person in view, 0.093 with their lower body
#: hidden behind a block, at least 0.955 from the first frame of the empty
#: room; over six full trials with the detector on every frame, at most 0.053,
#: and 0.049 in a box held while the person was still there.
LOST_UNCERTAINTY = 0.3

#: With ``"when_lost"``, how the detector's box relates to the rectangle around
#: NLF's 2D keypoints: width and height factors, then x and y shifts of the
#: centre as fractions of the rectangle's width and height. The median over
#: 20202 views of four COMFI participants in six tasks (walking, lifting, arms
#: overhead, sit to stand, polishing, crouching); per participant, task or view,
#: the width factor is 1.054 to 1.079 and the height factor 1.025 to 1.047.
KEYPOINT_BOX = (1.063, 1.031, 0.004, -0.004)

#: On a frame the detector runs, NLF crops the union of a view's detector box
#: and its box from the previous frame's keypoints (:data:`KEYPOINT_BOX`) when
#: that union is over this times the detector box's area: the person extends
#: past the detector box, part of them hidden, and NLF does much better with
#: their whole extent. Measured on COMFI against motion capture: with nobody
#: hidden the ratio is 1.02-1.03 (95th percentile 1.06-1.09, never over 1.3 in
#: 17628 views); with the lower body hidden, 2.5 (60 %) to 6.3 (80 %); every view
#: 60 % hidden, joint angles 11.8 deg with the union against 19.2 with the
#: detector box.
HIDDEN_EXTENT = 1.3

#: ... unless the two boxes overlap on less than this fraction of the detector
#: box: they are then not of the same person, and NLF crops the detector box.
SAME_PERSON_OVERLAP = 0.5


def set_inference_precision():
    """Set the numeric precision NLF runs at, for the whole calling process.

    TF32 for float32 matrix products and convolutions, and no cuDNN autotuning.
    These are process-wide torch flags, and a process starts from torch's
    defaults, in which float32 matrix products do not use TF32. They used to be
    set only by the offline scripts, in their own process: the live pipeline (a
    spawned process) and the ROS node ran NLF without TF32 matrix products, and
    on the same frame their landmarks differed from offline by up to 4.8 mm.
    :class:`NLFEstimator` calls this, so every process that runs NLF gets the
    same results. TF32 is also slightly faster.
    """
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False


def extract_views(nlf_out, num_cameras, held=()):
    """Pull per-camera 2D keypoints and per-joint uncertainties out of an NLF output.

    NLF returns one entry per camera, each holding a list of detected people. The
    pipeline tracks a single subject, so only the first person of each view is
    kept. A camera that detected nobody this frame yields ``None`` rather than
    being silently skipped, so the caller keeps the camera ordering that matches
    its projection matrices.

    Args:
        held: the cameras whose detection box was held from an earlier frame,
            as :attr:`NLFEstimator.held_views` gives them.

    Returns:
        Views: ``keypoints`` holds per-camera (J, 2) pixel arrays or None;
        ``poses3d`` holds per-camera (J, 3) metric poses **in metres, in that
        camera's own frame** (NLF reports millimetres) or None; ``uncertainties``
        is a (C, J) array that is NaN wherever a view reported none, or None if
        no view did; ``valid_cam_ids`` lists the cameras that saw the subject;
        ``held`` lists those of them in ``held``.
    """
    poses_2d = nlf_out.get("poses2d") if nlf_out else None
    if poses_2d is None or len(poses_2d) < num_cameras:
        return Views([None] * num_cameras, [None] * num_cameras, None, [])

    spreads = nlf_out.get("uncertainties")
    poses_3d = nlf_out.get("poses3d")

    keypoints_list = [None] * num_cameras
    poses3d_list = [None] * num_cameras
    per_camera_sigma = [None] * num_cameras
    valid_cam_ids = []

    for ii in range(num_cameras):
        view = poses_2d[ii]
        if view is None or len(view) == 0 or view[0] is None:
            continue

        keypoints_list[ii] = view[0].detach().float().cpu().numpy()
        valid_cam_ids.append(ii)

        if poses_3d is not None and len(poses_3d) > ii:
            pose = poses_3d[ii]
            if pose is not None and len(pose) and pose[0] is not None:
                # NLF reports millimetres; the rest of the pipeline works in metres.
                poses3d_list[ii] = pose[0].detach().float().cpu().numpy() / 1000.0

        if spreads is None or len(spreads) <= ii:
            continue
        sigma = spreads[ii]
        if sigma is None or len(sigma) == 0 or sigma[0] is None:
            continue
        per_camera_sigma[ii] = sigma[0].detach().float().cpu().numpy().reshape(-1)

    held = tuple(ii for ii in valid_cam_ids if ii in held)
    if not valid_cam_ids or all(s is None for s in per_camera_sigma):
        return Views(keypoints_list, poses3d_list, None, valid_cam_ids, held)

    num_points = min(len(keypoints_list[ii]) for ii in valid_cam_ids)
    uncertainties = np.full((num_cameras, num_points), np.nan, dtype=np.float64)
    for ii, sigma in enumerate(per_camera_sigma):
        if sigma is not None and len(sigma) >= num_points:
            uncertainties[ii] = sigma[:num_points]

    return Views(keypoints_list, poses3d_list, uncertainties, valid_cam_ids, held)


class NLFEstimator:
    """Person detection and NLF landmarks for a batch of synchronized images.

    YOLO detects people in the images of all cameras in one batch, and in each
    view the detection stays locked on the same person from frame to frame.
    NLF then regresses, for each view, the 3D position of every template point
    of ``indices`` -- RT-COSMIK's landmarks -- with its 2D projection and its
    uncertainty.

    NLF runs as the released TorchScript model, or with ``backend="tensorrt"``
    as a TensorRT engine of its crop network: each view's box is then cropped
    on the GPU (:mod:`rtcosmik.front_end.nlf.crops`), all the crops go through the engine
    in one pass, and the landmarks are turned back into each camera's frame.
    The TorchScript model is then not loaded.

    The detector sees each view's image, or with ``detection="tiled"`` all the
    uploaded views shrunk into the tiles of one image of ``tiled_imgsz``, in one
    call; each box found there goes back to its view, in its pixels.

    With ``trigger="when_lost"``, the detector runs on the first frame, then
    only when a view loses the person. In between, each view's box is the
    rectangle around NLF's 2D keypoints of the previous frame, turned into the
    box the detector would give by :data:`KEYPOINT_BOX`. The detector runs on
    the next frame when a view was lost or had no box, or when a keypoint box
    is unusable (not finite, under 16 pixels, or less than a quarter of it
    inside the image); so on every frame while a view stays lost. Between
    detections no view counts as held.

    Whatever the trigger, a view is lost when its median NLF uncertainty is
    above :data:`LOST_UNCERTAINTY`: its box holds nobody, and its output is
    dropped, as for a view without a box. And on a frame the detector runs, a
    view whose person extends past the detector box, part of them hidden, is
    cropped with their whole extent (:data:`HIDDEN_EXTENT`).

    Args:
        yolo_path: detector weights: a TensorRT engine built for this number of
            cameras, or for one image of ``tiled_imgsz`` with tiled detection (see
            :func:`~rtcosmik.model_weights.detector_engine`).
        nlf_path: NLF TorchScript model; with the TensorRT backend, the weights
            the engine must have been built from.
        cano_path: canonical vertices of the SMPL-X template (``.npy``).
        image_size: ``(width, height)`` of the images, in pixels.
        cam_Ks: per-camera 3x3 intrinsic matrices, in camera order.
        indices: template vertices to query, one per landmark
            (``settings.nlf_indices``).
        conf: minimum detection confidence.
        imgsz: detector input size, in pixels.
        device: torch device; a CUDA device is required.
        logger: optional logger.
        warmup: run a few inferences on random images at construction, so that
            the first real frame does not pay for lazy initialization.
        warmup_iters: number of warm-up inferences.
        backend: one of :data:`BACKENDS` (``settings.nlf_backend``).
        engine_path: the TensorRT engine, for the ``"tensorrt"`` backend
            (``settings.nlf_engine_path``).
        detection: one of :data:`DETECTION_MODES`; ``"tiled"`` takes the camera
            counts of :data:`~rtcosmik.model_weights.TILED_CAMERAS`.
        tiled_imgsz: (height, width) of the tiled detector image, multiples of
            32 (``settings.yolo_tiled_imgsz``).
        trigger: one of :data:`DETECTION_TRIGGERS`
            (``settings.detection_trigger``).
        surface_indices: template vertices to query on demand (:meth:`surface`),
            for the person's surface
            (:func:`~rtcosmik.human_model.collision_body.surface_indices`);
            with the TensorRT backend, the TorchScript model is loaded for them
            too. None queries none.

    Raises:
        ValueError: an unknown backend or detection; more cameras than the
            engine takes; tiled detection of another camera count, or in an
            image that is not a multiple of 32; an unknown trigger.
        FileNotFoundError: the TensorRT backend without an engine file.
        RuntimeError: no CUDA; or an engine built for other landmarks, other
            NLF weights, another TensorRT or another GPU
            (:class:`~rtcosmik.front_end.nlf.crop_network.CropEngine`).
    """

    def __init__(
        self,
        yolo_path,
        nlf_path,
        cano_path,
        image_size,
        cam_Ks,
        indices,
        conf=0.75,
        imgsz=640,
        device="cuda:0",
        logger=None,
        warmup=True,
        warmup_iters=10,
        backend="torchscript",
        engine_path=None,
        detection="per_view",
        tiled_imgsz=(736, 1280),
        trigger="every_frame",
        surface_indices=None,
    ):
        # Checked first: a wrong setting must not wait for the models to load.
        if trigger not in DETECTION_TRIGGERS:
            raise ValueError(f"trigger is {trigger!r}; expected one of {DETECTION_TRIGGERS}")
        if detection not in DETECTION_MODES:
            raise ValueError(f"detection is {detection!r}; expected one of {DETECTION_MODES}")
        self.layout = None
        if detection == "tiled":
            if len(cam_Ks) not in TILED_CAMERAS:
                raise ValueError(f"tiled detection takes 2 to 4 cameras, not {len(cam_Ks)}")
            self.layout = tiling.layout(len(cam_Ks), (image_size[1], image_size[0]),
                                        tuple(tiled_imgsz))
        self._check_model(backend, engine_path, len(cam_Ks))
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")
        # Before anything runs on the GPU, warm-up included.
        set_inference_precision()

        self.device = device
        self.logger = logger or LOGGER
        self.conf = conf
        self.imgsz = imgsz
        self.W, self.H = image_size
        self.indices = indices

        self.logger.info(f"[INFO] Loading YOLO detector model at {yolo_path}")
        self.yolo = YOLO(yolo_path, task="detect")

        self.backend = backend
        self.surface_indices = surface_indices
        self._load_model(nlf_path, cano_path, backend, engine_path, surface_indices)
        self._last_query = None

        self.geom_dtype = torch.float32
        K_stack = np.stack(cam_Ks, axis=0) 
        self._K64 = K_stack.astype(np.float64)  # the crop cameras are computed on the CPU
        self.Kt = torch.from_numpy(K_stack).to(self.device, dtype=self.geom_dtype)  # (C,3,3)

        self.C = self.Kt.shape[0]
        # Per-camera lock state to keep tracking the same person across frames.
        self._locked_boxes_xyxy = [None for _ in range(self.C)]
        self._lock_missing_count = [0 for _ in range(self.C)]
        self.held_views = ()
        self._start_tracking(trigger)

        # CPU pinned buffer (fast H2D, non_blocking)
        self._cpu_pinned = torch.empty((self.C, self.H, self.W, 3), dtype=torch.uint8, pin_memory=True)
        self._cpu_pinned_np = self._cpu_pinned.numpy()  # writable view, no alloc

        # GPU buffers (reused every call)
        self._gpu_hwc_u8 = torch.empty((self.C, self.H, self.W, 3), device=self.device, dtype=torch.uint8)
        self._gpu_chw_u8 = torch.empty((self.C, 3, self.H, self.W), device=self.device, dtype=torch.uint8)

        # temp for channel swap (BGR->RGB) without extra alloc
        self._tmp_ch = torch.empty((self.C, self.H, self.W), device=self.device, dtype=torch.uint8)

        # final tensor for NLF
        self._gpu_fp16 = torch.empty((self.C, 3, self.H, self.W), device=self.device, dtype=torch.float16)

        # the tiled detector image, reused every call
        if self.layout is not None:
            self._canvas = torch.full((1, 3, *self.layout.canvas), tiling.PAD,
                                      device=self.device, dtype=torch.float16)

        self._inv255 = 1.0 / 255.0

        if warmup:
            self.logger.info("[INFO] Starting to warm up all the models")
            self._warmup(iters=warmup_iters)
            self.logger.info("[INFO] Models warmed up")
    
    def _check_model(self, backend, engine_path, cameras):
        """Refuse model arguments that cannot work, before anything loads. A
        subclass estimating the landmarks with another model checks its own.

        Raises:
            ValueError: an unknown backend, or more cameras than the engine takes.
            FileNotFoundError: the TensorRT backend without its engine.
        """
        if backend not in BACKENDS:
            raise ValueError(f"nlf_backend is {backend!r}; expected one of {BACKENDS}")
        if backend == "tensorrt":
            from rtcosmik.front_end.nlf.crop_network import MAX_CROPS
            if engine_path is None or not Path(engine_path).is_file():
                raise FileNotFoundError(f"no NLF engine at {engine_path}; build it with "
                                        "scripts/python/core/export_nlf_engine.py")
            if cameras > MAX_CROPS:
                raise ValueError(f"{cameras} cameras, and the NLF engine takes at most "
                                 f"{MAX_CROPS} crops, one per camera")

    def _load_model(self, nlf_path, cano_path, backend, engine_path, surface_indices):
        """Load NLF for :meth:`landmarks`, and for :meth:`surface` at the
        ``surface_indices`` vertices. A subclass estimating the landmarks with
        another model loads its own, with :meth:`landmarks` and
        :meth:`_surface_out` to match."""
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
        # template vertices, whichever backend estimates the landmarks.
        if surface_indices is not None:
            self._surface_model = (self.nlf0 if backend == "torchscript"
                                   else self.load_nlf(nlf_path))
            vertices = torch.from_numpy(np.load(cano_path)[list(surface_indices)]).float().to(self.device)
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

    def _warmup(self, iters: int = 10):
        frames = [np.random.randint(0, 256, (self.H, self.W, 3), dtype=np.uint8) for _ in range(self.C)]
        dummy_xywh = torch.tensor([[0.0, 0.0, float(self.W - 1), float(self.H - 1)]],
                                  device=self.device, dtype=self.geom_dtype)
        boxes_list = [dummy_xywh.clone() for _ in range(self.C)]

        with torch.inference_mode():
            imgs = self.preprocess_batch(frames)  # (C,3,H,W)

            for _ in range(iters):
                self.detect(frames, imgs)
            for _ in range(iters):
                self.landmarks(imgs, boxes_list)
            if self.surface_indices is not None:
                # Compiled now, not on the first frame after calibration.
                for _ in range(2):
                    self._surface_out(imgs, boxes_list)
        torch.cuda.synchronize()

    def detect(self, frames_bgr, imgs):
        """The detector's people in each view, one result per view with
        ``boxes.xyxy`` and ``boxes.conf`` in that view's pixels: from each view's
        BGR image, or from the uploaded (C, 3, H, W) images tiled into one."""
        if self.layout is None:
            return self.yolo.predict(frames_bgr, imgsz=self.imgsz, classes=0, conf=self.conf,
                                     device=self.device, verbose=False, half=True)
        found = self.yolo.predict(
            tiling.tile(imgs, self.layout, self._canvas), imgsz=list(self.layout.canvas),
            classes=0, conf=self.conf, device=self.device, verbose=False, half=True)[0].boxes
        return tiling.split_boxes(found.xyxy, found.conf, self.layout)

    @torch.inference_mode()
    def landmarks(self, imgs, boxes):
        """NLF's output for the boxes of each view, from the (C, 3, H, W) images.

        Per view, ``poses3d`` (N, J, 3) in millimetres in the camera's frame,
        ``poses2d`` (N, J, 2) in pixels and ``uncertainties`` (N, J), for its N
        boxes, in the backend chosen at construction.
        """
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
        return self._surface_model.estimate_poses_batched(
            imgs, boxes, intrinsic_matrix=self.Kt, weights=self._surface_weights, num_aug=1)

    @torch.inference_mode()
    def surface(self):
        """NLF at the ``surface_indices`` vertices, in the boxes of the last
        :meth:`estimate_from_frames` call, whose images it reads: call it before
        the next. Its output has the same form, the views that call dropped left
        empty (for :func:`extract_views`).

        Raises:
            RuntimeError: built without ``surface_indices``, or no frame yet.
        """
        if self.surface_indices is None or self._last_query is None:
            raise RuntimeError("surface() needs surface_indices and a frame estimated first")
        imgs, boxes, dropped = self._last_query
        out = self._surface_out(imgs, boxes)
        return {key: [view[:0] if i in dropped else view for i, view in enumerate(views)]
                for key, views in out.items()}

    def _xyxy_to_xywh(self, box_xyxy):
        box = box_xyxy.reshape(1, 4).to(self.device, dtype=self.geom_dtype)
        wh = box[:, 2:] - box[:, :2]
        return torch.cat([box[:, :2], wh], dim=1).contiguous()

    def _box_iou_single_to_many(self, box_xyxy, boxes_xyxy):
        """IoU between one box (4,) and many boxes (N,4)."""
        if boxes_xyxy.numel() == 0:
            return torch.zeros((0,), device=self.device, dtype=self.geom_dtype)

        b = box_xyxy.reshape(1, 4)
        xx1 = torch.maximum(b[:, 0], boxes_xyxy[:, 0])
        yy1 = torch.maximum(b[:, 1], boxes_xyxy[:, 1])
        xx2 = torch.minimum(b[:, 2], boxes_xyxy[:, 2])
        yy2 = torch.minimum(b[:, 3], boxes_xyxy[:, 3])
        inter_w = torch.clamp(xx2 - xx1, min=0.0)
        inter_h = torch.clamp(yy2 - yy1, min=0.0)
        inter = inter_w * inter_h

        area_b = torch.clamp((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), min=0.0)
        area_n = torch.clamp((boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1]), min=0.0)
        union = area_b + area_n - inter
        return inter / torch.clamp(union, min=1e-12)

    def _start_tracking(self, trigger):
        """Run the detector on ``trigger`` (see the class), from the next frame."""
        self.trigger = trigger
        self._next_boxes = None    # per view, a (4,) xyxy box from the last keypoints, or None

    def _lost_views(self, uncertainties):
        """The views with an output whose median NLF uncertainty is above
        :data:`LOST_UNCERTAINTY`: their box holds nobody."""
        seen = [i for i, u in enumerate(uncertainties) if len(u)]
        if not seen:
            return []
        medians = torch.stack([uncertainties[i][0].float().median() for i in seen]).tolist()
        return [i for i, median in zip(seen, medians) if median > LOST_UNCERTAINTY]

    def _keypoint_boxes(self, poses2d):
        """Each view's (4,) xyxy box from this frame's 2D keypoints and
        :data:`KEYPOINT_BOX`, for the next frame; None for a view with nobody or
        whose box is not usable (not finite, under 16 pixels, or less than a
        quarter of it inside the image).
        """
        boxes = [None] * len(poses2d)
        seen = [i for i, p in enumerate(poses2d) if len(p)]
        if not seen:
            return boxes
        points = torch.stack([poses2d[i][0] for i in seen]).to(self.device, self.geom_dtype)
        lo, hi = points.amin(1), points.amax(1)
        size = hi - lo
        relation = size.new_tensor(KEYPOINT_BOX)
        centre = (lo + hi) / 2 + size * relation[2:]
        half = size * relation[:2] / 2
        box = torch.cat((centre - half, centre + half), 1)                            # (C, 4)
        limit = box.new_tensor([self.W, self.H, self.W, self.H])
        clipped = torch.minimum(box.clamp(min=0), limit)
        area = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
        inside = (clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1])
        usable = (torch.isfinite(box).all(1) & (clipped[:, 2] - clipped[:, 0] >= 16)
                  & (clipped[:, 3] - clipped[:, 1] >= 16) & (inside >= 0.25 * area))
        for k, ok in enumerate(usable.tolist()):
            if ok:
                boxes[seen[k]] = clipped[k]
        return boxes

    def _crop_boxes(self, boxes, keypoint_boxes):
        """The (1, 4) xywh box NLF crops in each view on a frame the detector
        ran: the view's detector box, or its union with the view's box from the
        previous frame's keypoints when the person extends past the detector box
        (:data:`HIDDEN_EXTENT`) and the two boxes are of the same person
        (:data:`SAME_PERSON_OVERLAP`).
        """
        if keypoint_boxes is None:
            return boxes
        views = [i for i, (box, kp) in enumerate(zip(boxes, keypoint_boxes))
                 if len(box) and kp is not None]
        if not views:
            return boxes
        # All the views at once: a few GPU operations instead of a few per view.
        detected = torch.cat([boxes[i][:, :4] for i in views])                    # (V, 4) xywh
        det = torch.cat((detected[:, :2], detected[:, :2] + detected[:, 2:]), 1)   # xyxy
        kp = torch.stack([keypoint_boxes[i] for i in views]).to(det)
        overlap = (torch.minimum(det[:, 2:], kp[:, 2:])
                   - torch.maximum(det[:, :2], kp[:, :2])).clamp(min=0).prod(1)
        union = torch.cat((torch.minimum(det[:, :2], kp[:, :2]), torch.maximum(det[:, 2:], kp[:, 2:])), 1)
        area = detected[:, 2:].prod(1)
        widen = ((overlap >= SAME_PERSON_OVERLAP * area)
                 & ((union[:, 2:] - union[:, :2]).prod(1) > HIDDEN_EXTENT * area))
        # A box not widened is the detector's, exactly.
        chosen = torch.where(widen[:, None], torch.cat((union[:, :2], union[:, 2:] - union[:, :2]), 1), detected)
        crops = list(boxes)
        for k, i in enumerate(views):
            crops[i] = chosen[k:k + 1]
        return crops

    def _select_locked_box_xywh(self, res, cam_idx):
        """
        Keep selecting the same person by matching current detections
        against the previously selected box for each camera.

        Returns:
            tuple: ``(box, held)``: the (0 or 1, 4) box handed to NLF, and
            whether it is the box of an earlier frame, kept because no
            detection matched it.
        """
        if len(res.boxes) == 0:
            locked = self._locked_boxes_xyxy[cam_idx]
            if locked is None:
                return torch.zeros((0, 4), device=self.device, dtype=self.geom_dtype), False
            self._lock_missing_count[cam_idx] += 1
            if self._lock_missing_count[cam_idx] <= 10:
                return self._xyxy_to_xywh(locked), True
            self._locked_boxes_xyxy[cam_idx] = None
            self._lock_missing_count[cam_idx] = 0
            return torch.zeros((0, 4), device=self.device, dtype=self.geom_dtype), False

        boxes_xyxy = res.boxes.xyxy.to(self.device, dtype=self.geom_dtype)  # (N,4)
        conf = res.boxes.conf.to(self.device, dtype=self.geom_dtype)

        # First frame for this camera: initialize lock from highest confidence.
        locked = self._locked_boxes_xyxy[cam_idx]
        if locked is None:
            j = int(torch.argmax(conf).item())
            chosen = boxes_xyxy[j]
            self._locked_boxes_xyxy[cam_idx] = chosen
            self._lock_missing_count[cam_idx] = 0
            return self._xyxy_to_xywh(chosen), False

        # Prefer the detection that best matches the previous lock.
        ious = self._box_iou_single_to_many(locked, boxes_xyxy)  # (N,)
        centers = 0.5 * (boxes_xyxy[:, :2] + boxes_xyxy[:, 2:])
        locked_center = 0.5 * (locked[:2] + locked[2:])
        d = torch.linalg.norm(centers - locked_center.reshape(1, 2), dim=1)
        locked_area = torch.clamp((locked[2] - locked[0]) * (locked[3] - locked[1]), min=1.0)
        d_norm = d / torch.sqrt(locked_area)
        # Lower is better; IoU helps break ties.
        score = d_norm - 0.5 * ious
        j = int(torch.argmin(score).item())

        # Accept candidate if it is spatially or overlap-consistent with lock.
        if float(ious[j]) >= 0.02 or float(d_norm[j]) <= 1.5:
            chosen = boxes_xyxy[j]
            self._locked_boxes_xyxy[cam_idx] = chosen
            self._lock_missing_count[cam_idx] = 0
            return self._xyxy_to_xywh(chosen), False

        # No confident match: keep lock briefly to avoid identity switches.
        self._lock_missing_count[cam_idx] += 1
        if self._lock_missing_count[cam_idx] <= 10:
            return self._xyxy_to_xywh(locked), True

        # Re-acquire only after lock is considered lost.
        j_conf = int(torch.argmax(conf).item())
        chosen = boxes_xyxy[j_conf]
        self._locked_boxes_xyxy[cam_idx] = chosen
        self._lock_missing_count[cam_idx] = 0
        return self._xyxy_to_xywh(chosen), False

    def preprocess_batch(self, frames_bgr):
        """Upload BGR images to the GPU as one (C, 3, H, W) RGB fp16 batch in [0, 1].

        Reuses buffers allocated at construction, so no memory is allocated per
        frame; the returned tensor is overwritten by the next call.
        """
        # 1) copy frames into pinned CPU buffer (no big stack allocation)
        for i, f in enumerate(frames_bgr):
            self._cpu_pinned_np[i] = f  # copies into pinned memory

        # 2) async H2D copy
        self._gpu_hwc_u8.copy_(self._cpu_pinned, non_blocking=True)

        # 3) HWC -> CHW into a contiguous buffer
        self._gpu_chw_u8.copy_(self._gpu_hwc_u8.permute(0, 3, 1, 2), non_blocking=True)

        # 4) in-place BGR -> RGB using a persistent temp channel (no alloc)
        self._tmp_ch.copy_(self._gpu_chw_u8[:, 0], non_blocking=True)      # B
        self._gpu_chw_u8[:, 0].copy_(self._gpu_chw_u8[:, 2], non_blocking=True)  # R -> slot 0
        self._gpu_chw_u8[:, 2].copy_(self._tmp_ch, non_blocking=True)      # B -> slot 2

        # 5) cast + normalize into persistent fp16 tensor (copy_ does casting)
        self._gpu_fp16.copy_(self._gpu_chw_u8, non_blocking=True)
        self._gpu_fp16.mul_(self._inv255)

        return self._gpu_fp16

    @torch.inference_mode()
    def estimate_from_frames(self, frames_bgr):
        """Detect the person in every view, then estimate their landmarks.

        Args:
            frames_bgr: one (H, W, 3) BGR image per camera, in camera order.

        Returns:
            tuple: ``(out, timings, detections, boxes)``. ``out`` is NLF's
            output, from which :func:`extract_views` takes the per-view
            landmarks: ``poses3d`` in millimetres in each camera's frame,
            ``poses2d`` in pixels, ``uncertainties``. ``timings`` gives the
            duration of each step in milliseconds, ``detections`` the
            detector's results per view (:meth:`detect`), and ``boxes`` the box
            tracked in each view.

        When the detector misses the tracked person in a view, the view's box
        from an earlier frame is kept for up to ten frames, and NLF estimates
        a pose from it. ``held_views`` then lists, for this call, the cameras
        whose box was held in this way. A view whose NLF uncertainty says its
        box holds nobody, held or not, is dropped (see the class).

        NLF is always given one box per camera. It compiles itself again for
        each new number of boxes, which stops the pipeline for seconds
        (measured: 3.8 s the first time 3 boxes out of 4 were given). A view
        without a box gets the whole image instead, and NLF's output for it is
        dropped: ``out`` is as if it had had none.
        """
        # --- CPU preprocess timing (stacking etc.) ---
        t_cpu0 = time.perf_counter()

        # Uploaded first: tiled detection reads the uploaded images.
        t0 = time.perf_counter()
        imgs = self.preprocess_batch(frames_bgr)   # includes H2D
        t1 = time.perf_counter()
        tracked = (self.trigger == "when_lost" and self._next_boxes is not None
                   and all(box is not None for box in self._next_boxes))
        if tracked:
            # Between detections: the boxes of the previous frame's keypoints, which
            # become the tracked boxes.
            yres = []
            for i, xyxy in enumerate(self._next_boxes):
                self._locked_boxes_xyxy[i] = xyxy
                self._lock_missing_count[i] = 0
                yres.append(tiling.Detection(tiling.Boxes(xyxy[None], xyxy.new_full((1,), float("nan")))))
            boxes = [self._xyxy_to_xywh(xyxy) for xyxy in self._next_boxes]
            crops = boxes
            self.held_views = ()
            t2 = time.perf_counter()
        else:
            yres = self.detect(frames_bgr, imgs)
            t2 = time.perf_counter()
            selected = [self._select_locked_box_xywh(y, i) for i, y in enumerate(yres)]
            boxes = [box for box, _ in selected]
            self.held_views = tuple(i for i, (_, held) in enumerate(selected) if held)
            crops = self._crop_boxes(boxes, self._next_boxes)
        t3 = time.perf_counter()

        # NLF, on one box per camera (see the docstring)
        boxless = [i for i, box in enumerate(boxes) if len(box) == 0]
        whole_image = boxless and torch.tensor([[0.0, 0.0, self.W - 1.0, self.H - 1.0]],
                                               device=self.device, dtype=self.geom_dtype)
        out = self.landmarks(
            imgs, [whole_image if i in boxless else crop for i, crop in enumerate(crops)])
        out = {key: [view[:0] if i in boxless else view for i, view in enumerate(views)]
               for key, views in out.items()}
        # Lost views dropped, then the boxes of the keypoints for the next
        # frame. Timed with NLF: they read its output, so wait for it on the GPU.
        lost = self._lost_views(out["uncertainties"])
        if lost:
            out = {key: [view[:0] if i in lost else view for i, view in enumerate(views)]
                   for key, views in out.items()}
            self.held_views = tuple(i for i in self.held_views if i not in lost)
        self._next_boxes = self._keypoint_boxes(out["poses2d"])
        # For surface(): this frame's images and boxes, and the views dropped.
        self._last_query = (imgs, [whole_image if i in boxless else crop for i, crop in enumerate(crops)],
                            set(boxless) | set(lost))
        t4 = time.perf_counter()

        timings = {
            "yolo_ms": (t2 - t1) * 1000.0,
            "h2d+pre_ms": (t1 - t0) * 1000.0,
            "nlf_ms": (t4 - t3) * 1000.0,
            "total_ms": (t4 - t0) * 1000.0,
            "cpu_overhead_ms": (time.perf_counter() - t_cpu0) * 1000.0,  # small sanity
        }
        return out, timings, yres, boxes


    @staticmethod
    def draw_points(frame_bgr, poses_2d, color=(0, 255, 255)):
        """Draws projected 3D points (no skeleton) on a BGR image."""
        if poses_2d is None:
            return frame_bgr

        img = frame_bgr.copy()
        pts = poses_2d.detach().float().cpu().numpy()
        h, w = img.shape[:2]

        # pts: (P,J,2)
        for person in pts:
            radius = 1 if len(person) > 100 else 3
            for x, y in person:
                ui, vi = int(round(x)), int(round(y))
                if 0 <= ui < w and 0 <= vi < h:
                    cv2.circle(img, (ui, vi), radius, color, -1, lineType=cv2.LINE_AA)
        return img

    @staticmethod
    def draw_bbox_xywh(frame_bgr, b, color=(0, 255, 0), thickness=2):
        """Optional helper to draw the top-1 bbox used for NLF."""
        img = frame_bgr.copy()
        if b is None:
            return img

        # YOLO can return no detections for a frame -> empty (0,4) tensor.
        try:
            bb = b.detach().float().cpu().numpy()
        except Exception:
            bb = np.asarray(b)

        if bb.ndim == 1:
            if bb.shape[0] < 4:
                return img
            x, y, w, h = bb[:4]
        elif bb.ndim >= 2:
            if bb.shape[0] == 0 or bb.shape[1] < 4:
                return img
            x, y, w, h = bb[0, :4]
        else:
            return img

        if not np.all(np.isfinite([x, y, w, h])):
            return img

        p0 = (int(round(x)), int(round(y)))
        p1 = (int(round(x + w)), int(round(y + h)))
        cv2.rectangle(img, p0, p1, color, thickness, lineType=cv2.LINE_AA)
        return img

    def visualize_frames(
        self,
        frames_bgr,
        nlf_outputs,
        boxes=None,
        draw_boxes=False,
        draw=True,
        put_text=False,
        text_prefix="cam",
    ):
        """Return a list of frames with projected NLF keypoints drawn.

        - frames_bgr: list of BGR images
        - nlf_outputs: list aligned with frames (the `out` from estimate_from_frames)
        - boxes: optional list of bbox tensors aligned with frames
        - draw_boxes: if True, draws the bbox used for NLF
        - draw: if False, returns copies of frames without drawing
        """
        if len(frames_bgr) != len(nlf_outputs["poses2d"]):
            raise ValueError(f"frames_bgr and nlf_outputs length mismatch: {len(frames_bgr)} vs {len(nlf_outputs)}")
        if boxes is not None and len(boxes) != len(frames_bgr):
            raise ValueError(f"boxes length mismatch: {len(boxes)} vs {len(frames_bgr)}")
        if len(frames_bgr) != self.Kt.shape[0]:
            raise ValueError(f"Need {self.Kt.shape[0]} frames (one per camera), got {len(frames_bgr)}")

        out_frames = []
        for i, (frm, nlf_out) in enumerate(zip(frames_bgr, nlf_outputs["poses2d"])):
            img = frm.copy()

            if draw:
                img = self.draw_points(img, nlf_out)
                if draw_boxes and boxes is not None:
                    img = self.draw_bbox_xywh(img, boxes[i])

            if put_text:
                cv2.putText(
                    img,
                    f"{text_prefix}{i}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2,
                    lineType=cv2.LINE_AA,
                )

            out_frames.append(img)
        return out_frames

class DisplayConsumerNLF(Process):
    """Run NLF live on the cameras' images and show what it sees, to check a rig.

    Without ``with_triangul``, the landmarks of every view are drawn over its
    image in an OpenCV window. With it, the views are fused into 3D points
    (:func:`~rtcosmik.triangulation.triangulation.reconstruct_3d`) and drawn
    in the 3D viewer, in the world frame: midline blue, right side green,
    left side red, medial arm points black. Used by
    ``run_nlf_inference.py`` and ``run_triangulation.py``.

    Args:
        settings: the RT-COSMIK settings object.
        frame_counters, camera_buffers, camera_locks, timestamp_buffers: the
            shared memory of the camera processes, one entry per camera (see
            :func:`~rtcosmik.utils.mp_utils.create_camera_shared_ressources`).
        stop_event: set to stop the process.
        mtxs: per-camera 3x3 intrinsic matrices.
        frame_shape: ``(height, width, 3)`` of the images.
        num_cameras: number of cameras.
        with_triangul: fuse the views and show them in 3D.
        world_R1_cam, world_T1_cam: pose of the reference camera in the
            world; required with ``with_triangul``.
        dists: per-camera distortion coefficients; required with
            ``with_triangul``.
        projections: per-camera 3x4 ``[R | T]`` from the reference camera;
            required with ``with_triangul``.
        logger: optional logger.
    """
    def __init__(self,
                 settings,
                 frame_counters,
                 camera_buffers, 
                 camera_locks, 
                 timestamp_buffers, 
                 stop_event, 
                 mtxs,
                 frame_shape: tuple = (720, 1280, 3),
                 num_cameras: int = 2,
                 with_triangul=False,
                 world_R1_cam=None,
                 world_T1_cam=None,
                 dists=None,
                 projections=None,
                 logger=None,
                 ):
        super().__init__(name="display")
        self.camera_buffers = camera_buffers
        self.camera_locks = camera_locks
        self.timestamp_buffers = timestamp_buffers
        self.frame_shape = frame_shape  # (height, width, channels)
        self.num_cameras = num_cameras
        self.stop_event = stop_event

        self.last_frame_counters = [0] * self.num_cameras
        self.frame_counters = frame_counters

        self.estimator_args = estimator_arguments(settings, num_cameras)
        self.marker_names=settings.marker_names

        self.mtxs=mtxs
        self.dists=dists
        self.projections=projections

        self.with_triangul=with_triangul
        self.world_R1_cam=world_R1_cam
        self.world_T1_cam=world_T1_cam
        self.logger = logger or LOGGER


    def run(self):
        """Estimate and display until the session stops
        (:class:`~rtcosmik.utils.mp_utils.StopRequest`)."""
        est = NLFEstimator(
            **self.estimator_args,
            image_size=(self.frame_shape[1], self.frame_shape[0]),
            cam_Ks=self.mtxs,
        )
        # Only now is there anything to finish before ending (see
        # PipelineProcess.run).
        should_stop = StopRequest(self.stop_event)

        if self.with_triangul:
            
            # --- 1. INITIALISATION MESHCAT ---
            vis = meshcat.Visualizer()
            self.logger.info(f"[INFO] Meshcat visualizer available here: {vis.url()}")

            vis_markers = vis["markers"]

            if self.world_R1_cam is None or self.world_T1_cam is None:
                raise TypeError("with_triangul=True requires world_R1_cam and world_T1_cam")

            world_M_cam = np.eye(4, dtype=np.float64)
            world_M_cam[:3, :3] = self.world_R1_cam
            world_M_cam[:3, 3] = self.world_T1_cam
            vis_markers.set_transform(world_M_cam)

            if self.dists is None or self.projections is None:
                raise TypeError("For triangulation, please provide dists and projections")

            # Names aligned 1-to-1 with nlf_indices order
            J = len(self.marker_names)

            right_joint_ids = [i for i, n in enumerate(self.marker_names) if n.startswith("R") or n.startswith("right_")]
            left_joint_ids  = [i for i, n in enumerate(self.marker_names) if n.startswith("L") or n.startswith("left_")]

            # Arm medial points only
            right_arm_medial_ids = [self.marker_names.index("RMELB"), self.marker_names.index("RMWRI")]
            left_arm_medial_ids  = [self.marker_names.index("LMELB"), self.marker_names.index("LMWRI")]

            try: 
                while not should_stop():
                    frames = []
                    new_counters = []
                    for i, (lock, buffer, cam_ts, frame_counter) in enumerate(zip(self.camera_locks, self.camera_buffers, self.timestamp_buffers, self.frame_counters)):
                        with lock:
                            #  Only accept data if this camera has produced a new frame
                            if frame_counter.value > self.last_frame_counters[i]:
                                # Read and copy shared data atomically
                                arr = np.frombuffer(buffer, dtype=np.uint8)
                                frame = arr.reshape(self.frame_shape).copy()
                                # Get current timestamp
                                timestamp = bytes(cam_ts[:]).decode().strip('\x00')

                                if timestamp == '': # empty data
                                    continue
                                else:
                                    frames.append(frame)
                                new_counters.append(frame_counter.value)
                    
                    if len(frames)!=self.num_cameras:
                        continue

                    self.last_frame_counters = new_counters.copy()

                    nlf_out, infer_ms, yres, boxes = est.estimate_from_frames(frames)

                    views = extract_views(nlf_out, self.num_cameras)
                    p3d = reconstruct_3d(views, self.projections)
                    if len(p3d) == 0:
                        continue

                    poses_triangul = torch.from_numpy(p3d).to(dtype=torch.float32)

                    if poses_triangul.shape[0] > 0:
                        points_all = poses_triangul.view(-1, 3).cpu().numpy().T  # (3, N)
                        N = points_all.shape[1]

                        # Joint id per point (works if points are flattened as [p0 joints..., p1 joints..., ...])
                        joint_ids = np.arange(N) % J

                        # Default: midline/other = blue
                        colors = np.tile(np.array([[0.0], [0.0], [1.0]], dtype=np.float32), (1, N))

                        # Right body = green
                        mask_right = np.isin(joint_ids, right_joint_ids)
                        colors[:, mask_right] = np.array([[0.0], [1.0], [0.0]], dtype=np.float32)

                        # Left body = red
                        mask_left = np.isin(joint_ids, left_joint_ids)
                        colors[:, mask_left] = np.array([[1.0], [0.0], [0.0]], dtype=np.float32)

                        # Tiny modification: arm medial points get a distinct color to separate medial vs lateral
                        mask_r_med = np.isin(joint_ids, right_arm_medial_ids)
                        mask_l_med = np.isin(joint_ids, left_arm_medial_ids)

                        colors[:, mask_r_med] = np.array([[0.0], [0.0], [0.0]], dtype=np.float32)  # right medial = black
                        colors[:, mask_l_med] = np.array([[0.0], [0.0], [0.0]], dtype=np.float32)  # left medial = black

                        vis_markers.set_object(
                            g.PointCloud(position=points_all, color=colors, size=0.02)
                        )
            finally:        
                self.logger.info("[INFO] Display NLF Process with triangul terminated")
        else:
            cv2.namedWindow("Visualization", cv2.WINDOW_NORMAL)

            try: 
                while not should_stop():
                    frames = []
                    new_counters = []
                    for i, (lock, buffer, cam_ts, frame_counter) in enumerate(zip(self.camera_locks, self.camera_buffers, self.timestamp_buffers, self.frame_counters)):
                        with lock:
                            #  Only accept data if this camera has produced a new frame
                            if frame_counter.value > self.last_frame_counters[i]:
                                # Read and copy shared data atomically
                                arr = np.frombuffer(buffer, dtype=np.uint8)
                                frame = arr.reshape(self.frame_shape).copy()
                                # Get current timestamp
                                timestamp = bytes(cam_ts[:]).decode().strip('\x00')

                                if timestamp == '': # empty data
                                    continue
                                else:
                                    frames.append(frame)
                                new_counters.append(frame_counter.value)
                    
                    if len(frames)!=self.num_cameras:
                        if self.logger:
                            self.logger.debug(f"[WARN] one of the camera frames is missing, skip")
                        continue

                    self.last_frame_counters = new_counters.copy()

                    nlf_out, infer_ms, yres, boxes = est.estimate_from_frames(frames)

                    print(f"Timings to perform inference = {infer_ms}")

                    vis_frames = est.visualize_frames(
                        frames,
                        nlf_out,
                        boxes=boxes,
                        draw_boxes=True,
                        put_text=True,
                        text_prefix="cam",
                    )
                    vis = np.hstack(vis_frames)

                    cv2.imshow("Visualization", vis)
                        
                    # Break on 'q' key press
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
            finally:        
                cv2.destroyAllWindows()
                self.logger.info("[INFO] Display NLF Process terminated")
