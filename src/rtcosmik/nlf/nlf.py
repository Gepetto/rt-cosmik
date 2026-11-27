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

from collections import namedtuple
from multiprocessing import Process, Array, Value, Lock, Barrier, Event, Queue
from rtcosmik.triangulation.triangulation import reconstruct_3d

LOGGER = logging.getLogger(__name__)

Views = namedtuple("Views", "keypoints poses3d uncertainties valid_cam_ids")
"""One frame's per-camera observations, as returned by :func:`extract_views`.

``keypoints`` and ``poses3d`` hold one entry per camera, in calibration order:
(J, 2) pixel positions and (J, 3) positions in metres in that camera's frame,
or None for a camera that saw nobody. ``uncertainties`` is a (C, J) array, NaN
where a view reported none, or None. ``valid_cam_ids`` lists the cameras that
saw the person.
"""

from rtcosmik.model_weights import estimator_arguments
from rtcosmik.nlf import tiling


def extract_views(nlf_out, num_cameras):
    """Pull per-camera 2D keypoints and per-joint uncertainties out of an NLF output.

    NLF returns one entry per camera, each holding a list of detected people. The
    pipeline tracks a single subject, so only the first person of each view is
    kept. A camera that detected nobody this frame yields ``None`` rather than
    being silently skipped, so the caller keeps the camera ordering that matches
    its projection matrices.

    Returns:
        Views: ``keypoints`` holds per-camera (J, 2) pixel arrays or None;
        ``poses3d`` holds per-camera (J, 3) metric poses **in metres, in that
        camera's own frame** (NLF reports millimetres) or None; ``uncertainties``
        is a (C, J) array that is NaN wherever a view reported none, or None if
        no view did; ``valid_cam_ids`` lists the cameras that saw the subject.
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

    if not valid_cam_ids or all(s is None for s in per_camera_sigma):
        return Views(keypoints_list, poses3d_list, None, valid_cam_ids)

    num_points = min(len(keypoints_list[ii]) for ii in valid_cam_ids)
    uncertainties = np.full((num_cameras, num_points), np.nan, dtype=np.float64)
    for ii, sigma in enumerate(per_camera_sigma):
        if sigma is not None and len(sigma) >= num_points:
            uncertainties[ii] = sigma[:num_points]

    return Views(keypoints_list, poses3d_list, uncertainties, valid_cam_ids)


class NLFEstimator:
    """Person detection and NLF landmarks for a batch of synchronized images.

    YOLO detects people in the images of all cameras in one batch, and in each
    view the detection stays locked on the same person from frame to frame.
    NLF then regresses, for each view, the 3D position of every template point
    of ``indices`` -- RT-COSMIK's landmarks -- with its 2D projection and its
    uncertainty.

    With ``backend="tensorrt"`` the crops of every view go through one
    TensorRT engine in a single pass (:mod:`rtcosmik.nlf.crop_network`)
    instead of the TorchScript model.

    Args:
        yolo_path: detector weights, a TensorRT engine built for this number of
            cameras (see :func:`~rtcosmik.model_weights.estimator_arguments`).
        nlf_path: NLF TorchScript model.
        backend: ``"torchscript"`` or ``"tensorrt"`` (``settings.nlf_backend``).
        engine_path: NLF TensorRT engine, for the ``"tensorrt"`` backend.
        cano_path: canonical vertices of the SMPL-X template (``.npy``).
        image_size: ``(width, height)`` of the images, in pixels.
        cam_Ks: per-camera 3x3 intrinsic matrices, in camera order.
        indices: template vertices to query, one per landmark
            (``settings.nlf_indices``).
        conf: minimum detection confidence.
        imgsz: detector input size, in pixels.
        detection: ``"per_view"`` gives the detector one image per view;
            ``"per_view_gpu"`` the same, letterboxed on the GPU from the uploaded
            images instead of on the CPU by ultralytics; ``"tiled"`` gives it all
            the views in one image, in one call (``settings.detection_mode``). A
            single view is always per view.
        tiled_imgsz: (height, width) of the detector image of the tiled mode;
            ``yolo_path`` must be a batch-1 engine built for it.
        device: torch device; a CUDA device is required.
        logger: optional logger.
        warmup: run a few inferences on random images at construction, so that
            the first real frame does not pay for lazy initialization.
        warmup_iters: number of warm-up inferences.
        detection_interval: frames between two detector passes
            (``settings.detection_interval``); 1 runs the detector on every frame.
            In between, each view's box is made from the previous frame's 2D
            keypoints with ``keypoint_box``.
        keypoint_box: (width factor, height factor, x offset, y offset) from the
            box of the keypoints to the box given to NLF, the offsets as fractions
            of the keypoint box (``settings.keypoint_box``).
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
        detection_interval=1,
        keypoint_box=(1.0, 1.0, 0.0, 0.0),
    ):
        if backend not in ("torchscript", "tensorrt"):
            raise ValueError(f"unknown nlf_backend {backend!r}")
        if detection not in ("per_view", "per_view_gpu", "tiled"):
            raise ValueError(f"unknown detection_mode {detection!r}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")

        self.device = device
        self.logger = logger or LOGGER
        self.conf = conf
        self.imgsz = imgsz
        self.W, self.H = image_size
        self.indices = indices

        self.logger.info(f"[INFO] Loading YOLO detector model at {yolo_path}")
        self.yolo = YOLO(yolo_path, task="detect")

        self.backend = backend
        self.sync_timings = False   # True: wait for the GPU at each stage boundary
        if backend == "tensorrt":
            from rtcosmik.nlf.crop_network import CropEngine, landmark_rows
            self.logger.info(f"[INFO] Loading NLF engine at {engine_path}")
            self.engine = CropEngine(engine_path, self.device)
            self.rows = torch.tensor(landmark_rows(self.engine.vertices, self.indices),
                                     device=self.device)
        else:
            self.logger.info(f"[INFO] Loading NLF model at {nlf_path}")
            self.nlf0 = self.load_nlf(nlf_path)

            self.logger.info(f"[INFO] Loading canonical vertices at {cano_path}")
            cano = np.load(cano_path)
            pts = torch.from_numpy(cano[self.indices]).float().to(self.device)
            with torch.inference_mode():
                self.weights = self.nlf0.get_weights_for_canonical_points(pts)

        self.geom_dtype = torch.float32
        K_stack = np.stack(cam_Ks, axis=0)
        self._K64 = K_stack.astype(np.float64)   # the crop cameras are computed on the CPU
        self.Kt = torch.from_numpy(K_stack).to(self.device, dtype=self.geom_dtype)  # (C,3,3)

        self.C = self.Kt.shape[0]
        # Per-camera lock state to keep tracking the same person across frames.
        self._locked_boxes_xyxy = [None for _ in range(self.C)]
        self._lock_missing_count = [0 for _ in range(self.C)]

        # CPU pinned buffer (fast H2D, non_blocking)
        self._cpu_pinned = torch.empty((self.C, self.H, self.W, 3), dtype=torch.uint8, pin_memory=True)
        self._cpu_pinned_np = self._cpu_pinned.numpy()  # writable view, no alloc

        # GPU buffers (reused every call)
        self._gpu_hwc_u8 = torch.empty((self.C, self.H, self.W, 3), device=self.device, dtype=torch.uint8)
        self._gpu_chw_u8 = torch.empty((self.C, 3, self.H, self.W), device=self.device, dtype=torch.uint8)

        # channel order of the BGR -> RGB swap
        self._rgb_from_bgr = torch.tensor([2, 1, 0], device=self.device)

        # final tensor for NLF
        self._gpu_fp16 = torch.empty((self.C, 3, self.H, self.W), device=self.device, dtype=torch.float16)

        self._inv255 = 1.0 / 255.0

        self.detection_interval = max(1, int(detection_interval))
        self.keypoint_box = torch.tensor(keypoint_box, device=self.device, dtype=self.geom_dtype)
        self._keypoint_boxes_next = None
        self._frames_since_detection = 0

        self.layout = None
        self.letterbox = None
        if detection == "per_view_gpu":
            self.letterbox = tiling.letterbox((self.H, self.W), int(imgsz))
            self._letterboxed = torch.full((self.C, 3, *self.letterbox.canvas), tiling.PAD,
                                           device=self.device, dtype=torch.float16)
        if detection == "tiled" and self.C > 1:
            self.layout = tiling.layout(self.C, (self.H, self.W), tuple(tiled_imgsz))
            self._canvas = torch.full((1, 3, *self.layout.canvas), tiling.PAD,
                                      device=self.device, dtype=torch.float16)

        if warmup:
            self.logger.info("[INFO] Starting to warm up all the models")
            self._warmup(iters=warmup_iters)
            self.logger.info("[INFO] Models warmed up")
    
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
                self.landmarks(imgs, boxes_list, {})
        torch.cuda.synchronize()

    def detect(self, frames_bgr, imgs):
        """People in each view: one detector image per view, or all views tiled in one."""
        if self.letterbox is not None:
            results = self.yolo.predict(
                tiling.letterbox_views(imgs, self.letterbox, self._letterboxed),
                imgsz=self.letterbox.canvas[0], classes=0, conf=self.conf, device=self.device,
                verbose=False, half=True)
            return [tiling.unletterbox_boxes(r.boxes.xyxy, r.boxes.conf, self.letterbox)
                    for r in results]
        if self.layout is None:
            return self.yolo.predict(
                frames_bgr, imgsz=self.imgsz, classes=0, conf=self.conf,
                device=self.device, verbose=False, half=True)
        found = self.yolo.predict(
            tiling.tile(imgs, self.layout, self._canvas), imgsz=list(self.layout.canvas),
            classes=0, conf=self.conf, device=self.device, verbose=False, half=True)[0].boxes
        return tiling.split_boxes(found.xyxy, found.conf, self.layout)

    @torch.inference_mode()
    def landmarks(self, imgs, boxes, timings):
        """NLF's output for the tracked box of each view; adds its stages to ``timings``."""
        t0 = time.perf_counter()
        if self.backend == "torchscript":
            out = self.nlf0.estimate_poses_batched(
                imgs, boxes, intrinsic_matrix=self.Kt, weights=self.weights, num_aug=1)
            timings["nlf_ms"] = self._elapsed_ms(t0)
            return out

        from rtcosmik.nlf import crops
        counts = [len(b) for b in boxes]
        ids = [i for i, n in enumerate(counts) for _ in range(n)]
        n_landmarks = len(self.indices)
        if not ids:
            poses3d = torch.zeros((0, n_landmarks, 3), device=self.device)
            poses2d, sigma = poses3d[..., :2], poses3d[..., 0]
            timings["crop_ms"] = timings["nlf_ms"] = 0.0
        else:
            K = self.Kt[ids]
            boxes64 = torch.cat(boxes).double().cpu().numpy()
            images, K_crop, R = crops.crop_views(imgs, self._K64[ids], boxes64, ids)
            timings["crop_ms"] = self._elapsed_ms(t0)
            t1 = time.perf_counter()
            points, sigma = self.engine(images, K_crop, self.rows)
            poses3d, poses2d = crops.to_camera_frame(points, R, K)
            timings["nlf_ms"] = self._elapsed_ms(t1)
        return {"poses3d": list(poses3d.split(counts)), "poses2d": list(poses2d.split(counts)),
                "uncertainties": list(sigma.split(counts))}

    def _elapsed_ms(self, since):
        if self.sync_timings:
            torch.cuda.synchronize()
        return (time.perf_counter() - since) * 1000.0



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

    def reset_tracking(self):
        """Forget the person tracked in each view, for a new recording."""
        self._locked_boxes_xyxy = [None for _ in range(self.C)]
        self._lock_missing_count = [0 for _ in range(self.C)]
        self._keypoint_boxes_next = None
        self._frames_since_detection = 0

    def tracking_state(self):
        """The person tracked in each view, to hand back to :meth:`restore_tracking`."""
        return ([None if b is None else b.clone() for b in self._locked_boxes_xyxy],
                list(self._lock_missing_count))

    def restore_tracking(self, state):
        boxes, missing = state
        self._locked_boxes_xyxy = [None if b is None else b.clone() for b in boxes]
        self._lock_missing_count = list(missing)
        self._keypoint_boxes_next = None          # the next frame runs the detector

    def _keypoint_boxes(self, poses2d):
        """Each view's xyxy box for the next frame from this frame's 2D keypoints.

        None when a view has nobody or its box is not usable (not finite, under
        16 pixels, or less than a quarter of it inside the image): the next frame
        then runs the detector.
        """
        if any(len(p) == 0 for p in poses2d):
            return None
        points = torch.stack([p[0] for p in poses2d]).to(self.geom_dtype)    # (C, J, 2)
        lo, hi = points.amin(1), points.amax(1)
        size = hi - lo
        centre = (lo + hi) / 2 + size * self.keypoint_box[2:]
        half = size * self.keypoint_box[:2] / 2
        box = torch.cat((centre - half, centre + half), 1)                     # (C, 4)
        limit = box.new_tensor([self.W, self.H, self.W, self.H])
        clipped = torch.minimum(box.clamp(min=0), limit)
        area = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
        inside = (clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1])
        usable = (torch.isfinite(box).all(1) & (clipped[:, 2] - clipped[:, 0] >= 16)
                  & (clipped[:, 3] - clipped[:, 1] >= 16) & (inside >= 0.25 * area))
        if not bool(usable.all()):
            return None
        return list(clipped)

    def _select_locked_box_xywh(self, res, cam_idx):
        """
        Keep selecting the same person by matching current detections
        against the previously selected box for each camera.
        """
        if len(res.boxes) == 0:
            locked = self._locked_boxes_xyxy[cam_idx]
            if locked is None:
                return torch.zeros((0, 4), device=self.device, dtype=self.geom_dtype)
            self._lock_missing_count[cam_idx] += 1
            if self._lock_missing_count[cam_idx] <= 10:
                return self._xyxy_to_xywh(locked)
            self._locked_boxes_xyxy[cam_idx] = None
            self._lock_missing_count[cam_idx] = 0
            return torch.zeros((0, 4), device=self.device, dtype=self.geom_dtype)

        boxes_xyxy = res.boxes.xyxy.to(self.device, dtype=self.geom_dtype)  # (N,4)
        conf = res.boxes.conf.to(self.device, dtype=self.geom_dtype)

        # First frame for this camera: initialize lock from highest confidence.
        locked = self._locked_boxes_xyxy[cam_idx]
        if locked is None:
            j = int(torch.argmax(conf).item())
            chosen = boxes_xyxy[j]
            self._locked_boxes_xyxy[cam_idx] = chosen
            self._lock_missing_count[cam_idx] = 0
            return self._xyxy_to_xywh(chosen)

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
            return self._xyxy_to_xywh(chosen)

        # No confident match: keep lock briefly to avoid identity switches.
        self._lock_missing_count[cam_idx] += 1
        if self._lock_missing_count[cam_idx] <= 10:
            return self._xyxy_to_xywh(locked)

        # Re-acquire only after lock is considered lost.
        j_conf = int(torch.argmax(conf).item())
        chosen = boxes_xyxy[j_conf]
        self._locked_boxes_xyxy[cam_idx] = chosen
        self._lock_missing_count[cam_idx] = 0
        return self._xyxy_to_xywh(chosen)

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

        # 3) HWC BGR -> CHW RGB in one pass, then 4) cast and scale in one pass. The
        # product is taken in fp32 and rounded to fp16, as fp16 * scalar is: the
        # result is the same, bit for bit, as casting first and scaling after.
        torch.index_select(self._gpu_hwc_u8.permute(0, 3, 1, 2), 1, self._rgb_from_bgr,
                           out=self._gpu_chw_u8)
        torch.mul(self._gpu_chw_u8, self._inv255, out=self._gpu_fp16)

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
            duration of each step in milliseconds (the crop apart from NLF on
            the TensorRT backend only; the tiling inside ``yolo_ms``),
            ``detections`` the detector's boxes per view, and ``boxes`` the
            box tracked in each view.
        """
        t_cpu0 = time.perf_counter()
        t0 = time.perf_counter()
        tracked = (self.detection_interval > 1 and self._keypoint_boxes_next is not None
                   and self._frames_since_detection + 1 < self.detection_interval)
        uploaded_first = tracked or self.layout is not None or self.letterbox is not None
        imgs = None
        if uploaded_first:      # the detector or the keypoint boxes need no CPU image
            imgs = self.preprocess_batch(frames_bgr)
            upload_ms = self._elapsed_ms(t0)

        t1 = time.perf_counter()
        if tracked:
            # Boxes from the previous frame's keypoints; they become the tracked boxes.
            boxes, yres = [], []
            for i, xyxy in enumerate(self._keypoint_boxes_next):
                self._locked_boxes_xyxy[i] = xyxy
                self._lock_missing_count[i] = 0
                boxes.append(self._xyxy_to_xywh(xyxy))
                yres.append(tiling.Detection(tiling.Boxes(xyxy[None], xyxy.new_full((1,), float("nan")))))
            self._frames_since_detection += 1
        else:
            yres = self.detect(frames_bgr, imgs)
            boxes = [self._select_locked_box_xywh(y, i) for i, y in enumerate(yres)]
            self._frames_since_detection = 0
        yolo_ms = self._elapsed_ms(t1)

        if not uploaded_first:
            t2 = time.perf_counter()
            imgs = self.preprocess_batch(frames_bgr)
            upload_ms = self._elapsed_ms(t2)

        stages = {}
        out = self.landmarks(imgs, boxes, stages)
        if self.detection_interval > 1:
            # The next frame's boxes; timed with the detection, which they replace.
            t2 = time.perf_counter()
            missed = (not tracked) and any(len(y.boxes) == 0 for y in yres)
            self._keypoint_boxes_next = None if missed else self._keypoint_boxes(out["poses2d"])
            yolo_ms += self._elapsed_ms(t2)
        t_end = time.perf_counter()

        timings = {
            "yolo_ms": yolo_ms,
            "h2d+pre_ms": upload_ms,
            **stages,
            "total_ms": (t_end - t0) * 1000.0,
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
        super().__init__()
        self.camera_buffers = camera_buffers
        self.camera_locks = camera_locks
        self.timestamp_buffers = timestamp_buffers
        self.frame_shape = frame_shape  # (height, width, channels)
        self.num_cameras = num_cameras
        self.stop_event = stop_event

        self.last_frame_counters = [0] * self.num_cameras
        self.frame_counters = frame_counters

        self.estimator_args=estimator_arguments(settings, num_cameras)
        self.fusion=settings.fusion
        self.cano_path=settings.cano_path
        self.marker_names=settings.marker_names

        self.mtxs=mtxs
        self.dists=dists
        self.projections=projections

        self.nlf_indices=settings.nlf_indices
        self.yolo_conf=settings.yolo_conf
        self.yolo_imgsz=settings.yolo_imgsz
        self.device=settings.device 

        self.with_triangul=with_triangul
        self.world_R1_cam=world_R1_cam
        self.world_T1_cam=world_T1_cam
        self.logger = logger or LOGGER


    def run(self):
        """Estimate and display until ``stop_event`` is set."""

        est = NLFEstimator(
            **self.estimator_args,
            cano_path=self.cano_path,
            image_size=(self.frame_shape[1], self.frame_shape[0]),
            cam_Ks=self.mtxs,
            indices=self.nlf_indices,
            conf=self.yolo_conf,
            imgsz=self.yolo_imgsz,
            device=self.device,
        )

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
                while not self.stop_event.is_set():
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
                    p3d = reconstruct_3d(views, self.projections, self.fusion)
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
                while not self.stop_event.is_set():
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
