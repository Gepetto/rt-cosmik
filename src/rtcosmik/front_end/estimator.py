"""Per-view landmarks: person detection, then a pose estimator's model.

:class:`PoseEstimator` detects the person in the images of every camera and
keeps each view's box on the same person from frame to frame; a subclass gives
the model that estimates the landmarks in those boxes:
:class:`~rtcosmik.front_end.nlf.estimator.NLFEstimator` or
:class:`~rtcosmik.front_end.instanthmr.estimator.InstantHMREstimator`.
:class:`EstimatorFrontEnd` runs the estimator of the settings as the front end
of :class:`~rtcosmik.pipeline.frame_pipeline.FramePipeline`.
"""
import logging
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from rtcosmik.calibration.files import check_image_size
from rtcosmik.front_end import tiling
from rtcosmik.front_end.views import extract_views
from rtcosmik.human_model.collision_body import surface_points
from rtcosmik.model_weights import TILED_CAMERAS, estimator_arguments, estimator_class

LOGGER = logging.getLogger(__name__)

#: How the detector sees the views (``settings.detection_mode``): one image per
#: view, or all of them tiled into one image (:mod:`rtcosmik.front_end.tiling`).
DETECTION_MODES = ("per_view", "tiled")

#: When the detector runs (``settings.detection_trigger``): on every frame, or
#: on the first frame and when a view loses the person, each view's box
#: following the model's keypoints in between.
DETECTION_TRIGGERS = ("every_frame", "when_lost")

#: With ``"when_lost"``, how the detector's box relates to the rectangle around
#: the model's 2D keypoints (measured on NLF's): width and height factors, then
#: x and y shifts of the centre as fractions of the rectangle's width and
#: height. The median over
#: 20202 views of four COMFI participants in six tasks (walking, lifting, arms
#: overhead, sit to stand, polishing, crouching); per participant, task or view,
#: the width factor is 1.054 to 1.079 and the height factor 1.025 to 1.047.
KEYPOINT_BOX = (1.063, 1.031, 0.004, -0.004)

#: On a frame the detector runs, the model crops the union of a view's detector box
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
#: box: they are then not of the same person, and the model crops the detector box.
SAME_PERSON_OVERLAP = 0.5

#: Frames a view keeps the tracked box while the detector finds nobody to match
#: it, or while the model finds nobody in it.
LOCK_FRAMES = 10

#: A detection whose IoU with a box where the model found nobody is at least
#: this is the same thing again: a robot arm the detector takes for a person.
SAME_THING_IOU = 0.7


def _area(size):
    """Width times height of (N, 2) sizes. Not ``size.prod(1)``, whose first call
    on the GPU compiles for 0.3 s and leaves the thread's text encoding ASCII."""
    return size[:, 0] * size[:, 1]


def set_inference_precision():
    """Set the numeric precision the estimators run at, for the whole calling process.

    TF32 for float32 matrix products and convolutions, and no cuDNN autotuning.
    These are process-wide torch flags, and a process starts from torch's
    defaults, in which float32 matrix products do not use TF32. They used to be
    set only by the offline scripts, in their own process: the live pipeline (a
    spawned process) and the ROS node ran NLF without TF32 matrix products, and
    on the same frame their landmarks differed from offline by up to 4.8 mm.
    :class:`PoseEstimator` calls this, so every process that runs an estimator
    gets the same results. TF32 is also slightly faster.
    """
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False


class PoseEstimator:
    """Person detection, then a model's landmarks, for a batch of synchronized images.

    YOLO detects people in the images of all cameras in one batch, and in each
    view the detection stays locked on the same person from frame to frame. The
    model of the subclass then estimates, for each view, the 3D position of
    every landmark (one per template vertex of ``indices``) in the camera's
    frame, with its 2D projection, and its uncertainty if it gives one.

    The detector sees each view's image, or with ``detection="tiled"`` all the
    uploaded views shrunk into the tiles of one image of ``tiled_imgsz``, in one
    call; each box found there goes back to its view, in its pixels.

    With ``trigger="when_lost"``, the detector runs on the first frame, then
    only when a view loses the person. In between, each view's box is the
    rectangle around the model's 2D keypoints of the previous frame, turned
    into the box the detector would give by :data:`KEYPOINT_BOX`. The detector
    runs on the next frame when a view was lost or had no box, or when a
    keypoint box is unusable (not finite, under 16 pixels, or less than a
    quarter of it inside the image); so on every frame while a view stays
    lost. Between detections no view counts as held.

    A view the model says holds nobody is lost (:meth:`_lost_views`): its
    output is dropped, as for a view without a box. After :data:`LOCK_FRAMES`
    such frames in a row on detected boxes, the view leaves that box: what the
    detector finds there is no longer taken while the view tracks, or could
    take, someone else, until the model sees a person in it. And on a frame the
    detector runs, a view whose person extends past the detector box, part of
    them hidden, is cropped with their whole extent (:data:`HIDDEN_EXTENT`).

    A subclass loads its model in :meth:`_load_model` and gives
    :meth:`landmarks` and :meth:`_surface_out`; it may refuse its arguments
    in :meth:`_check_model`, before anything loads.

    Args:
        yolo_path: detector weights: a TensorRT engine built for this number of
            cameras, or for one image of ``tiled_imgsz`` with tiled detection (see
            :func:`~rtcosmik.model_weights.detector_engine`).
        image_size: ``(width, height)`` of the images, in pixels.
        cam_Ks: per-camera 3x3 intrinsic matrices, in camera order.
        indices: SMPL-X template vertices, one per landmark
            (``settings.nlf_indices``).
        conf: minimum detection confidence.
        imgsz: detector input size, in pixels.
        device: torch device; a CUDA device is required.
        logger: optional logger.
        warmup: run a few inferences on random images at construction, so that
            the first real frame does not pay for lazy initialization.
        warmup_iters: number of warm-up inferences.
        detection: one of :data:`DETECTION_MODES`; ``"tiled"`` takes the camera
            counts of :data:`~rtcosmik.model_weights.TILED_CAMERAS`.
        tiled_imgsz: (height, width) of the tiled detector image, multiples of
            32 (``settings.yolo_tiled_imgsz``).
        trigger: one of :data:`DETECTION_TRIGGERS`
            (``settings.detection_trigger``).
        surface_indices: template vertices to locate on demand (:meth:`surface`),
            for the person's surface
            (:func:`~rtcosmik.human_model.collision_body.surface_points`);
            None locates none.

    Raises:
        ValueError: an unknown detection or trigger; tiled detection of another
            camera count, or in an image that is not a multiple of 32.
        RuntimeError: no CUDA, or no such device.
    """

    def __init__(
        self,
        yolo_path,
        image_size,
        cam_Ks,
        indices,
        conf=0.75,
        imgsz=640,
        device="cuda:0",
        logger=None,
        warmup=True,
        warmup_iters=10,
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
        self._check_model(len(cam_Ks))
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")
        if (torch.device(device).index or 0) >= torch.cuda.device_count():
            raise RuntimeError(f"no such GPU: {device} (settings.device), of {torch.cuda.device_count()}")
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

        self.surface_indices = surface_indices
        self._load_model()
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

        # final tensor for the model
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

    def _check_model(self, cameras):
        """Refuse the model's arguments, for ``cameras`` cameras, before anything
        loads. None to refuse here."""

    def _load_model(self):
        """Load the model of :meth:`landmarks`, and of :meth:`surface` when
        ``self.surface_indices`` is not None."""
        raise NotImplementedError

    def landmarks(self, imgs, boxes):
        """The model's output for the boxes of each view, from the (C, 3, H, W)
        RGB images in [0, 1].

        Per view, ``poses3d`` (N, J, 3) in millimetres in the camera's frame,
        ``poses2d`` (N, J, 2) in pixels and ``uncertainties`` (N, J), or (0, J)
        without, for its N (x, y, w, h) boxes.
        """
        raise NotImplementedError

    def _surface_out(self, imgs, boxes):
        """:meth:`landmarks` at the ``surface_indices`` vertices."""
        raise NotImplementedError

    def _lost_views(self, uncertainties):
        """The views whose output says they hold nobody: none, for a model
        without uncertainties."""
        return []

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
    def surface(self):
        """The model at the ``surface_indices`` vertices, in the boxes of the last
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
        self._nobody_count = [0] * self.C       # per view, frames in a row with nobody in a detected box
        self._nobody_boxes = [None] * self.C    # and the (4,) xyxy box left because of it, or None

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
        """The (1, 4) xywh box the model crops in each view on a frame the detector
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
        overlap = _area((torch.minimum(det[:, 2:], kp[:, 2:])
                         - torch.maximum(det[:, :2], kp[:, :2])).clamp(min=0))
        union = torch.cat((torch.minimum(det[:, :2], kp[:, :2]), torch.maximum(det[:, 2:], kp[:, 2:])), 1)
        area = _area(detected[:, 2:])
        widen = ((overlap >= SAME_PERSON_OVERLAP * area)
                 & (_area(union[:, 2:] - union[:, :2]) > HIDDEN_EXTENT * area))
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
            tuple: ``(box, held)``: the (0 or 1, 4) box handed to the model, and
            whether it is the box of an earlier frame, kept because no
            detection matched it.
        """
        locked = self._locked_boxes_xyxy[cam_idx]
        boxes_xyxy = res.boxes.xyxy.to(self.device, dtype=self.geom_dtype)  # (N,4)
        conf = res.boxes.conf.to(self.device, dtype=self.geom_dtype)

        nobody = self._nobody_boxes[cam_idx]
        if nobody is not None and len(boxes_xyxy):
            other = self._box_iou_single_to_many(nobody, boxes_xyxy) < SAME_THING_IOU
            if locked is not None or bool(other.any()):
                boxes_xyxy, conf = boxes_xyxy[other], conf[other]

        if len(boxes_xyxy) == 0:
            if locked is None:
                return torch.zeros((0, 4), device=self.device, dtype=self.geom_dtype), False
            self._lock_missing_count[cam_idx] += 1
            if self._lock_missing_count[cam_idx] <= LOCK_FRAMES:
                return self._xyxy_to_xywh(locked), True
            self._locked_boxes_xyxy[cam_idx] = None
            self._lock_missing_count[cam_idx] = 0
            return torch.zeros((0, 4), device=self.device, dtype=self.geom_dtype), False

        # First frame for this camera: initialize lock from highest confidence.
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
        if self._lock_missing_count[cam_idx] <= LOCK_FRAMES:
            return self._xyxy_to_xywh(locked), True

        # Re-acquire only after lock is considered lost.
        j_conf = int(torch.argmax(conf).item())
        chosen = boxes_xyxy[j_conf]
        self._locked_boxes_xyxy[cam_idx] = chosen
        self._lock_missing_count[cam_idx] = 0
        return self._xyxy_to_xywh(chosen), False

    def _leave_empty_boxes(self, lost, boxless):
        """Leave the box of a view where the model has found nobody for
        :data:`LOCK_FRAMES` frames (see the class), given this frame's ``lost``
        views (:meth:`_lost_views`) and those without a box."""
        for i in range(self.C):
            if i in boxless or (i in lost and i in self.held_views):
                continue
            locked, nobody = self._locked_boxes_xyxy[i], self._nobody_boxes[i]
            if i not in lost:
                self._nobody_count[i] = 0
                if nobody is not None and float(
                        self._box_iou_single_to_many(nobody, locked[None])[0]) >= SAME_THING_IOU:
                    self._nobody_boxes[i] = None        # someone is there now
                continue
            self._nobody_count[i] += 1
            if self._nobody_count[i] >= LOCK_FRAMES:
                self._nobody_boxes[i], self._locked_boxes_xyxy[i] = locked, None
                self._nobody_count[i] = self._lock_missing_count[i] = 0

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
            tuple: ``(out, timings, detections, boxes)``. ``out`` is the
            model's output (:meth:`landmarks`), from which
            :func:`~rtcosmik.front_end.views.extract_views` takes the per-view
            landmarks. ``timings`` gives the duration of each step in
            milliseconds, ``detections`` the detector's results per view
            (:meth:`detect`), and ``boxes`` the box tracked in each view.

        When the detector misses the tracked person in a view, the view's box
        from an earlier frame is kept for up to ten frames, and the model
        estimates a pose from it. ``held_views`` then lists, for this call, the
        cameras whose box was held in this way. A view whose output says its
        box holds nobody (:meth:`_lost_views`), held or not, is dropped.

        The model is always given one box per camera: NLF's TorchScript model
        compiles itself again for each new number of boxes, which stops the
        pipeline for seconds (measured: 3.8 s the first time 3 boxes out of 4
        were given). A view without a box gets the whole image instead, and
        the model's output for it is dropped: ``out`` is as if it had had none.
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

        # The model, on one box per camera (see the docstring)
        boxless = [i for i, box in enumerate(boxes) if len(box) == 0]
        whole_image = boxless and torch.tensor([[0.0, 0.0, self.W - 1.0, self.H - 1.0]],
                                               device=self.device, dtype=self.geom_dtype)
        out = self.landmarks(
            imgs, [whole_image if i in boxless else crop for i, crop in enumerate(crops)])
        out = {key: [view[:0] if i in boxless else view for i, view in enumerate(views)]
               for key, views in out.items()}
        # Lost views dropped, then the boxes of the keypoints for the next
        # frame. Timed with the model: they read its output, so wait for it on the GPU.
        lost = self._lost_views(out["uncertainties"])
        self._leave_empty_boxes(lost, boxless)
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
        """Optional helper to draw the top-1 bbox the model used."""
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
    ):
        """Return a list of frames with the projected keypoints drawn.

        - frames_bgr: list of BGR images
        - nlf_outputs: list aligned with frames (the `out` from estimate_from_frames)
        - boxes: optional list of bbox tensors aligned with frames
        - draw_boxes: if True, draws the bbox the model used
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

            out_frames.append(img)
        return out_frames


class EstimatorFrontEnd:
    """The default front end: person detection and a pose estimator, then
    per-view ``Views``; the one way to run an estimator on frames.

    Args:
        settings: the settings; their ``pose_estimator`` unless one is given.
        intrinsics: per-camera 3x3 K matrices, in camera order; their number is
            the number of cameras.
        image_size: ``(width, height)`` of the frames; None for the settings' size.
        surface: also locate on demand (:meth:`surface`) the person's surface:
            True for the points of their collision body
            (:func:`~rtcosmik.human_model.collision_body.surface_points`), or a
            sequence of SMPL-X template vertices.
        pose_estimator: ``"nlf"`` or ``"instanthmr"``; None for
            ``settings.pose_estimator``. Placing the cameras asks for NLF.

    Raises:
        RuntimeError: a camera was calibrated on images of another size
            (:func:`~rtcosmik.calibration.files.check_image_size`).
    """

    def __init__(self, settings, intrinsics, image_size=None, surface=False, pose_estimator=None):
        pose_estimator = pose_estimator or settings.pose_estimator
        self._num_cameras = len(intrinsics)
        image_size = image_size or (settings.width, settings.height)
        # First: it must not wait for the models to load.
        for index, matrix in enumerate(intrinsics, start=1):
            check_image_size(matrix, image_size, f"camera {index} of the run's {len(intrinsics)}")
        if pose_estimator != "nlf" and settings.fusion == "invvar":
            LOGGER.info("[INFO] fusion 'invvar': %s gives no uncertainties, so the views are "
                        "weighted equally, as fusion 'mean' weights them", pose_estimator)
        self.estimator = estimator_class(settings, pose_estimator)(
            **estimator_arguments(settings, self._num_cameras, pose_estimator),
            image_size=image_size,
            cam_Ks=intrinsics,
            surface_indices=(surface_points()[0] if surface is True else list(surface) if surface
                             else None),
        )
        self._last = None    # the last call's estimator output and tracked boxes

    def __call__(self, frames):
        out, infer_ms, _, boxes = self.estimator.estimate_from_frames(frames)
        self._last = (out, boxes)
        return (extract_views(out, self._num_cameras, held=self.estimator.held_views),
                dict(infer_ms))

    def surface(self):
        """The person's surface points in the last frame's views, as ``Views``."""
        return extract_views(self.estimator.surface(), self._num_cameras,
                             held=self.estimator.held_views)

    def draw(self, frames):
        """``frames`` with the last call's landmarks and tracked box drawn over
        each view: the frames that call took.

        Raises:
            RuntimeError: no frame was estimated yet.
        """
        if self._last is None:
            raise RuntimeError("draw() needs a frame estimated first")
        out, boxes = self._last
        return self.estimator.visualize_frames(frames, out, boxes=boxes, draw_boxes=True)
