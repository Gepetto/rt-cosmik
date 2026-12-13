"""NLF, the default pose estimator: its landmarks after the shared detection.

:class:`NLFEstimator` queries NLF (Neural Localizer Fields) at the points of
the SMPL-X template that stand for RT-COSMIK's landmarks, in the boxes
:class:`~rtcosmik.front_end.estimator.PoseEstimator` tracks.
:class:`DisplayConsumer` shows what it sees on a live rig.
"""
import logging
from multiprocessing import Process
from pathlib import Path

import cv2
import meshcat
import meshcat.geometry as g
import numpy as np
import torch
# NLF's TorchScript model calls torchvision::nms, an operator that only exists
# once torchvision is imported. Import it here instead of relying on ultralytics
# to have done it: recent ultralytics releases no longer import torchvision.
import torchvision  # noqa: F401

from rtcosmik.front_end.estimator import PoseEstimator
from rtcosmik.front_end.nlf import crops
from rtcosmik.front_end.views import extract_views
from rtcosmik.model_weights import estimator_arguments
from rtcosmik.fusion import Fusion
from rtcosmik.utils.mp_utils import StopRequest

LOGGER = logging.getLogger(__name__)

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
                                        "scripts/python/core/export_nlf_engine.py")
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

    def _lost_views(self, uncertainties):
        """The views with an output whose median NLF uncertainty is above
        :data:`LOST_UNCERTAINTY`: their box holds nobody."""
        seen = [i for i, u in enumerate(uncertainties) if len(u)]
        if not seen:
            return []
        medians = torch.stack([uncertainties[i][0].float().median() for i in seen]).tolist()
        return [i for i, median in zip(seen, medians) if median > LOST_UNCERTAINTY]


class DisplayConsumer(Process):
    """Run NLF live on the cameras' images and show what it sees, to check a rig.

    Without ``with_triangul``, the landmarks of every view are drawn over its
    image in an OpenCV window. With it, the views are fused into 3D points
    (:class:`~rtcosmik.fusion.Fusion`, by ``settings.fusion``) and drawn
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

        self.estimator_args = estimator_arguments(settings, num_cameras, "nlf")
        self.marker_names=settings.marker_names
        self.fusion_rule = settings.fusion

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

            if self.dists is None or self.projections is None:
                raise TypeError("For triangulation, please provide dists and projections")
            # The fused points come in the world frame.
            from rtcosmik.pipeline.frame_pipeline import Calibration
            fusion = Fusion(Calibration(intrinsics=self.mtxs, projections=self.projections,
                                        world_R=self.world_R1_cam, world_T=self.world_T1_cam),
                            len(self.marker_names), self.fusion_rule)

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

                    fused = fusion(extract_views(nlf_out, self.num_cameras))
                    if not fused.views:
                        continue
                    p3d = fused.points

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
