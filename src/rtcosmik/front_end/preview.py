"""A live preview of the pose estimator, to check a rig before a session.

:class:`DisplayConsumer` reads the camera processes' shared memory, runs the
front end of the settings (:class:`~rtcosmik.front_end.estimator.EstimatorFrontEnd`)
and shows each view's landmarks over its image, or the fused points in 3D.
"""
import logging
from multiprocessing import Process

import cv2
import meshcat
import meshcat.geometry as g
import numpy as np
import torch

from rtcosmik.front_end.estimator import EstimatorFrontEnd
from rtcosmik.fusion import Fusion
from rtcosmik.utils.mp_utils import StopRequest

LOGGER = logging.getLogger(__name__)


class DisplayConsumer(Process):
    """Run the pose estimator live on the cameras' images and show what it sees,
    to check a rig: ``settings.pose_estimator``, as the pipeline will run it.

    Without ``with_triangul``, the landmarks of every view are drawn over its
    image in an OpenCV window. With it, the views are fused into 3D points
    (:class:`~rtcosmik.fusion.Fusion`, by ``settings.fusion``) and drawn
    in the 3D viewer, in the world frame: midline blue, right side green,
    left side red, medial arm points black. Used by
    ``run_pose_estimation.py`` and ``run_triangulation.py``.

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

        self.settings = settings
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
        front_end = EstimatorFrontEnd(self.settings, self.mtxs,
                                      image_size=(self.frame_shape[1], self.frame_shape[0]))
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

                    fused = fusion(front_end(frames)[0])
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
                self.logger.info("[INFO] Preview process (3D) terminated")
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
                            self.logger.debug("[WARN] one of the camera frames is missing, skip")
                        continue

                    self.last_frame_counters = new_counters.copy()

                    _, infer_ms = front_end(frames)

                    print(f"Timings to perform inference = {infer_ms}")

                    vis_frames = front_end.draw(frames)
                    vis = np.hstack(vis_frames)

                    cv2.imshow("Visualization", vis)
                        
                    # Break on 'q' key press
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
            finally:        
                cv2.destroyAllWindows()
                self.logger.info("[INFO] Preview process terminated")
