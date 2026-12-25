#!/usr/bin/env python3
"""ROS 2 bridge: publish RT-COSMIK outputs for visualization and control."""

from multiprocessing import Event as MPEvent
import os
import signal
import sys
import threading
import time
import traceback
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from rclpy.signals import SignalHandlerOptions
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from std_srvs.srv import Trigger

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import Pose, PoseArray, TransformStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Header, Float64MultiArray
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray
from builtin_interfaces.msg import Time as TimeMsg

from ament_index_python.packages import get_package_share_directory

from rtcosmik.camera.camera import Camera, NewestFrames
from rtcosmik.camera.cam_utils import (
    recorded_videos,
    select_live_cameras,
)
from rtcosmik.camera.recordings import paired_images
from rtcosmik.config_loader import settings
from rtcosmik.hands.stream import HAND_MARKERS
from rtcosmik.human_model.collision_body import LAYOUT
from rtcosmik.human_model.hand_chain import hand_links
from rtcosmik.calibration import Calibration
from rtcosmik.calibration.worn_camera import worn_calibration
from rtcosmik.pipeline.frame_pipeline import FramePipeline, FrameStatus
from rtcosmik.pipeline.worn_process import WornProcess
from rtcosmik.saver.csv_saver import status_values
from rtcosmik.saver.recorder import Recorder
from rtcosmik.utils.VideoReader import OfflineVideoSource
from rtcosmik.utils.mp_utils import create_camera_shared_ressources, stop_processes
from rtcosmik_ros.runtime_paths import default_scaled_urdf_path
from rtcosmik_ros.urdf_export import save_scaled_urdf

INIT_DONE_TOKEN = "RTCOSMIK_INIT_DONE"
# The launch file's robot_state_publisher, handed the new person's URDF after a
# recalibration: it reads its robot_description once, at start.
ROBOT_STATE_PUBLISHER = 'rtcosmik_robot_state_publisher'
# The worn camera on TF: x right, y down, z forward.
WORN_FRAME = 'worn_camera_optical_frame'


class CoreLogger:
    """The node's logger for the toolbox's code, which logs as the logging
    module does (``message % args``), where rclpy's takes one string."""

    def __init__(self, logger):
        self._logger = logger

    def debug(self, message, *args):
        self._logger.debug(message % args if args else message)

    def info(self, message, *args):
        self._logger.info(message % args if args else message)

    def warning(self, message, *args):
        self._logger.warning(message % args if args else message)

    def error(self, message, *args):
        self._logger.error(message % args if args else message)

    def exception(self, message, *args):
        self.error((message % args if args else message) + '\n' + traceback.format_exc())


# The status topic's levels: a lost person is an error for whoever relies on
# the tracking; a stalled pipeline publishes nothing, which monitoring tools call STALE.
STATUS_LEVELS = {
    FrameStatus.CALIBRATING: DiagnosticStatus.OK,
    FrameStatus.TRACKING: DiagnosticStatus.OK,
    FrameStatus.DEGRADED: DiagnosticStatus.WARN,
    FrameStatus.LOST: DiagnosticStatus.ERROR,
}


class RTCosmikMarkerBridge(Node):
    def __init__(self):
        super().__init__('rtcosmik_marker_bridge')

        self.enable_markers = True
        self.publish_base_tf = True
        # RT-COSMIK output is expressed in calibration world frame.
        self.world_frame_id = 'world'
        # The calibrated model, for robot_state_publisher, where the user can
        # write (the launch file passes the same path to robot_state_publisher).
        self.declare_parameter('scaled_urdf_path', str(default_scaled_urdf_path()))
        self.scaled_urdf_output_path = Path(self.get_parameter('scaled_urdf_path').value)
        self.joint_names = self._load_joint_names_from_urdf(self._default_human_urdf_path())
        self.base_frame_id = self._load_root_link_from_urdf(self._default_human_urdf_path())
        self._reliable_qos = QoSProfile(
            depth=20,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )

        self.q_publisher_ = self.create_publisher(Float64MultiArray, '/rtcosmik/q', self._reliable_qos)
        self.joint_state_publisher_ = self.create_publisher(
            JointState,
            '/rtcosmik/joint_states',
            self._reliable_qos,
        )
        self.marker_publisher_ = self.create_publisher(
            MarkerArray,
            '/rtcosmik/markers',
            self._reliable_qos,
        )
        self.collision_pose_array_publisher_ = self.create_publisher(
            PoseArray,
            '/rtcosmik/collision_poses',
            self._reliable_qos,
        )
        self.collision_marker_publisher_ = self.create_publisher(
            MarkerArray,
            '/rtcosmik/collision_markers',
            self._reliable_qos,
        )
        # With hands, each seen hand's measured joints; its fitted fingers are in
        # the joint states and the URDF (docs/howto/ros2.md, "The hands").
        self._hands = settings.hand_estimator is not None
        self.hand_marker_publisher_ = self.create_publisher(
            MarkerArray, '/rtcosmik/hand_markers', self._reliable_qos) if self._hands else None
        # Every processed frame's status, lost ones too: no message means no
        # frame processed (docs/howto/ros2.md, "The status").
        self.status_publisher_ = self.create_publisher(
            DiagnosticArray, '/rtcosmik/status', self._reliable_qos)
        # Calibrates the model anew, for a new person, on the next frame they
        # are tracked in (FramePipeline.recalibrate), as 'c' in a live session.
        self._recalibrate = threading.Event()
        self.create_service(Trigger, '/rtcosmik/recalibrate', self._on_recalibrate)
        self._description_client = self.create_client(
            SetParameters, f'/{ROBOT_STATE_PUBLISHER}/set_parameters')
        self._core_logger = CoreLogger(self.get_logger())
        self.tf_broadcaster_ = TransformBroadcaster(self) if self.publish_base_tf else None

        self.stop_event = None
        self.processes = []
        self._camera_barrier = None
        self._runtime_thread = None
        # Set when the processing loop fails: main() then ends the node with an error.
        self.failed = threading.Event()
        self._init_done_announced = False
        self._frame_shape = (settings.height, settings.width, 3)
        self._num_cameras = 0
        self._camera_buffers = []
        self._camera_timestamps = []
        self._camera_locks = []
        self._frame_counters = []
        self._calibration = None
        self._worn_intrinsics = None
        self._has_freeflyer_model = False
        self._last_invalid_warn_t = 0.0
        self._ff_rotation_correction = pin.utils.rotate('x', np.pi / 2.0)
        self._collision_segment_pose_publishers = [
            self.create_publisher(
                Pose, f'/rtcosmik/collision_pose/{bone.name}', self._reliable_qos)
            for bone in LAYOUT
        ]
        # The person's collision body, fitted 2 s after each calibration
        # (FramePipeline's collision_body): nothing is published until then.
        self._collision_body = None
        self._capsule_messages = None
        self._landmark_markers = {}     # by namespace and id, made once (_landmark_marker)

        self._start_rtcosmik_runtime()

        self._runtime_thread = threading.Thread(target=self._processing_loop, daemon=True)
        self._runtime_thread.start()

        self.get_logger().info(
            'RT-COSMIK bridge started in initialization mode. '
            'Publishers and RViz are deferred until calibration is finished.'
        )

    def _default_human_urdf_path(self):
        try:
            share_dir = Path(get_package_share_directory('rtcosmik_ros'))
            return share_dir / 'urdf' / 'human.urdf'
        except Exception:
            return Path(__file__).resolve().parents[1] / 'urdf' / 'human.urdf'

    def _load_joint_names_from_urdf(self, urdf_path: Path):
        if not urdf_path.exists():
            self.get_logger().warning(f'Could not find URDF at {urdf_path} to auto-load joint names.')
            return []

        root = ET.fromstring(urdf_path.read_text())
        names = []
        for joint in root.findall('joint'):
            joint_type = joint.attrib.get('type', '')
            if joint_type in {'revolute', 'continuous', 'prismatic'}:
                names.append(joint.attrib['name'])
        return names

    def _load_root_link_from_urdf(self, urdf_path: Path):
        if not urdf_path.exists():
            self.get_logger().warning(f'Could not find URDF at {urdf_path} to auto-load root link.')
            return 'middle_pelvis'

        root = ET.fromstring(urdf_path.read_text())
        link_names = [link.attrib['name'] for link in root.findall('link') if 'name' in link.attrib]
        child_links = set()
        for joint in root.findall('joint'):
            child = joint.find('child')
            if child is not None and 'link' in child.attrib:
                child_links.add(child.attrib['link'])

        roots = [name for name in link_names if name not in child_links]
        if roots:
            return roots[0]
        return 'middle_pelvis'

    def _start_rtcosmik_runtime(self):
        width, height = settings.width, settings.height
        self._frame_shape = (height, width, 3)

        # Replaying recordings through the live path is how this node is tested
        # without a rig. A path, so it is a node parameter; recording itself is
        # configuration and stays in settings.py.
        self.declare_parameter('replay_dir', '')
        replay_dir = self.get_parameter('replay_dir').value or ''
        # Every frame of the recordings, in order, at processing speed, as
        # run_pipeline.py processes a trial offline: the same results, frame for
        # frame. A live replay is paced as cameras are, and skips frames when it
        # falls behind.
        self.declare_parameter('replay_every_frame', False)
        self._replay_every_frame = bool(self.get_parameter('replay_every_frame').value)
        if self._replay_every_frame and not replay_dir:
            raise ValueError('replay_every_frame needs replay_dir: the recordings to replay')

        # The launch file always forwards this argument, so an override that was
        # not given arrives as an empty string rather than as an unset variable.
        # Treating that as a path silently rebases the whole calibration on the
        # working directory, where it is only found by accident.
        # A local path: the settings are not rewritten after loading (ADR-0002).
        cam_calib_path = os.getenv('RTCOSMIK_CAM_CALIB_PATH') or settings.cam_calib_path
        if cam_calib_path != settings.cam_calib_path:
            self.get_logger().info(
                f'Overriding RT-COSMIK camera calibration path from environment: {cam_calib_path}'
            )

        # settings.cameras names calibrated cameras: the camera_<id> of the
        # calibration files. The reference camera is the first with a world
        # pose (Calibration.load), and the cameras run in that order. As
        # run_pipeline.py: a calibration without a world pose for it puts
        # positions in that camera's frame (the toolbox warns); a pose file that
        # cannot be read stops the node at startup.
        if not settings.cameras:
            raise RuntimeError('settings.cameras is empty; at least one camera is required.')
        self._calibration = Calibration.load(cam_calib_path, settings.cameras)
        cam_ids = list(self._calibration.cameras)
        self._num_cameras = len(cam_ids)
        # A camera the person wears comes last, after the calibrated rig's.
        if settings.worn_camera is not None:
            if settings.worn_camera in cam_ids:
                raise ValueError(f'camera {settings.worn_camera} is both worn '
                                 '(settings.worn_camera) and fixed (settings.cameras)')
            self._worn_intrinsics = worn_calibration(cam_calib_path, settings.worn_camera)
            cam_ids.append(settings.worn_camera)
        if replay_dir:
            sources = recorded_videos(replay_dir, cam_ids)
            self.get_logger().info(
                f'Replaying {len(sources)} recordings from {replay_dir} as live cameras')
        else:
            # Open the device behind each requested camera -- recognised by its
            # USB port when the calibration records one, so a recabled rig keeps
            # its calibration -- and nothing else that happens to be plugged in.
            sources = [f'/dev/video{index}'
                       for index in select_live_cameras(cam_calib_path, cam_ids)]
        self._camera_ids = cam_ids
        self.get_logger().info(
            f'Using {len(cam_ids)} camera(s): calibrated cameras {cam_ids} '
            f'from {", ".join(sources)}'
            + ('' if self._worn_intrinsics is None else f'; {cam_ids[-1]} is worn')
        )

        self._replay_sources = sources

        if self._replay_every_frame:
            # The processing loop reads the recordings itself: no camera process.
            self.stop_event = MPEvent()
            self._calibrated_event = MPEvent()
            return

        (
            self._camera_buffers,
            self._camera_timestamps,
            self._camera_locks,
            self._frame_counters,
            camera_barrier,
            self.stop_event,
        ) = create_camera_shared_ressources(len(cam_ids), self._frame_shape)
        self._camera_barrier = camera_barrier

        # Replay sources hold their first frame until the model is calibrated:
        # a real subject stands still for it, so a recording must not run on.
        self._calibrated_event = MPEvent()

        # Video recording is a stream copy alongside capture, so it costs no
        # decode and no re-encode.
        record_paths = [None] * len(cam_ids)
        if settings.SAVE_VID:
            os.makedirs(settings.SAVE_DIR, exist_ok=True)
            record_paths = [os.path.join(settings.SAVE_DIR, f'camera_{c}.mkv')
                            for c in self._camera_ids]
            self.get_logger().info(f'Recording video to {settings.SAVE_DIR}')

        images = paired_images(sources, self._core_logger) if replay_dir else None
        camera_processes = [
            # Named by calibrated camera; the device (or recording) it reads
            # is its source.
            Camera(
                cam_id=self._camera_ids[i],
                shared_buffer=self._camera_buffers[i],
                timestamp_buffer=self._camera_timestamps[i],
                lock=self._camera_locks[i],
                frame_counter=self._frame_counters[i],
                barrier=camera_barrier,
                stop_event=self.stop_event,
                frame_shape=self._frame_shape,
                cam_fps=settings.fs,
                cam_fourcc=settings.fourcc,
                source=sources[i],
                record_path=record_paths[i],
                realtime=bool(replay_dir),
                images=None if images is None else images[i],
                calibrated_event=self._calibrated_event if replay_dir else None,
            )
            for i in range(len(cam_ids))
        ]

        self.processes = camera_processes
        for process in self.processes:
            process.start()

    def _assert_camera_processes_alive(self):
        dead = []
        for process in self.processes:
            if not process.is_alive() and process.exitcode is not None:
                dead.append((process.name, process.exitcode))

        if dead:
            if self.stop_event is not None:
                self.stop_event.set()
            raise RuntimeError(f'Camera process failure detected: {dead}')

    def _bundle_stamp(self, stamps):
        """A frame set's stamp: its cameras' mean capture time (offline ones
        left out), or now when none has one."""
        known = [stamp for stamp in stamps if np.isfinite(stamp)]
        if not known:
            return self.get_clock().now().to_msg()
        mean = sum(known) / len(known)
        return TimeMsg(sec=int(mean), nanosec=int((mean - int(mean)) * 1e9))

    def _write_scaled_urdf_from_pin_model(
        self,
        human_model,
        urdf_output_path: Path,
        human_visual_model=None,
        human_collision_model=None,
        human_hand_links=(),
    ):
        """Serialize calibrated Pinocchio model to URDF used by robot_state_publisher."""
        urdf_output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path = save_scaled_urdf(
            new_model_name='human_scaled',
            new_model_path=urdf_output_path,
            scaled_model=human_model,
            visual_model=human_visual_model,
            collision_model=human_collision_model,
            hand_links=human_hand_links,
        )
        self.get_logger().info(f'Scaled URDF generated at {output_path}')

    def _model_has_freeflyer(self, model):
        if model is None or model.njoints <= 1:
            return False
        shortname_j1 = model.joints[1].shortname()
        return ("FreeFlyer" in shortname_j1) or ("FF" in shortname_j1)

    def _announce_initialization_done(self):
        if self._init_done_announced:
            return

        loaded_joint_names = self._load_joint_names_from_urdf(self.scaled_urdf_output_path)
        if loaded_joint_names:
            self.joint_names = loaded_joint_names
        self.base_frame_id = self._load_root_link_from_urdf(self.scaled_urdf_output_path)

        self._init_done_announced = True
        self.get_logger().info('Calibration and model initialization completed.')
        # Plain stdout token used by launch OnProcessIO to trigger RViz and robot_state_publisher.
        print(INIT_DONE_TOKEN, flush=True)

    def _warn_throttled(self, message: str, period_s: float = 1.0):
        now_t = time.monotonic()
        if now_t - self._last_invalid_warn_t > period_s:
            self._last_invalid_warn_t = now_t
            self.get_logger().warning(message)

    def _quat_xyzw_from_two_vectors(self, vec_from, vec_to):
        a = np.asarray(vec_from, dtype=float)
        b = np.asarray(vec_to, dtype=float)
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na < 1e-12 or nb < 1e-12:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        a /= na
        b /= nb
        dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
        if dot > 1.0 - 1e-10:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        if dot < -1.0 + 1e-10:
            ortho = np.array([1.0, 0.0, 0.0], dtype=float)
            if abs(a[0]) > 0.9:
                ortho = np.array([0.0, 1.0, 0.0], dtype=float)
            axis = np.cross(a, ortho)
            axis /= np.linalg.norm(axis)
            return np.array([axis[0], axis[1], axis[2], 0.0], dtype=float)

        axis = np.cross(a, b)
        s = np.sqrt((1.0 + dot) * 2.0)
        invs = 1.0 / s
        q = np.array([axis[0] * invs, axis[1] * invs, axis[2] * invs, 0.5 * s], dtype=float)
        q /= np.linalg.norm(q)
        return q

    def _publish_collision_capsules(self, model, data, q_array, stamp):
        if model is None or data is None or self._collision_body is None:
            return
        if q_array.size < model.nq or not np.all(np.isfinite(q_array[:model.nq])):
            return

        q_model = np.array(q_array[:model.nq], dtype=float, copy=True)
        try:
            q_model = pin.normalize(model, q_model)
            pin.forwardKinematics(model, data, q_model)
            pin.updateFramePlacements(model, data)
        except Exception as exc:
            self._warn_throttled(f'Skipping collision capsule update: {exc}')
            return

        pose_array, marker_array = self._capsule_messages
        pose_array.header.stamp = stamp         # the markers' header too
        axis_z = np.array([0.0, 0.0, 1.0], dtype=float)
        for idx, ((start, end), publisher) in enumerate(zip(
                self._collision_body.ends(data), self._collision_segment_pose_publishers)):
            # Its pose: the axis's middle, with z along the axis (any, for a
            # capsule without straight part: a sphere).
            center = 0.5 * (start + end)
            length = float(np.linalg.norm(end - start))
            axis_dir = (end - start) / length if length > 1e-9 else axis_z
            quat_xyzw = self._quat_xyzw_from_two_vectors(axis_z, axis_dir)

            pose_msg = pose_array.poses[idx]    # the cylinder's too
            self._set_position(pose_msg, center)
            pose_msg.orientation.x = float(quat_xyzw[0])
            pose_msg.orientation.y = float(quat_xyzw[1])
            pose_msg.orientation.z = float(quat_xyzw[2])
            pose_msg.orientation.w = float(quat_xyzw[3])
            cylinder, *balls = marker_array.markers[3 * idx:3 * idx + 3]
            cylinder.scale.z = length
            for ball, point in zip(balls, (start, end)):
                self._set_position(ball.pose, point)

            publisher.publish(pose_msg)

        self.collision_pose_array_publisher_.publish(pose_array)
        self.collision_marker_publisher_.publish(marker_array)

    def _make_capsule_messages(self, body):
        """The capsules' ``(PoseArray, MarkerArray)``, for _publish_collision_capsules
        to place in every frame: made once a body, as making them takes longer than
        publishing them. Each capsule's markers are its cylinder and its two ends."""
        pose_array = PoseArray(header=Header(frame_id=self.world_frame_id))
        marker_array = MarkerArray()
        for idx, capsule in enumerate(body.capsules):
            pose_msg = Pose()
            pose_array.poses.append(pose_msg)

            marker = Marker()
            marker.header = pose_array.header
            marker.ns = 'rtcosmik_collision'
            marker.id = idx
            marker.type = Marker.CYLINDER
            marker.action = Marker.ADD
            marker.pose = pose_msg
            marker.scale.x = float(2.0 * capsule.radius)
            marker.scale.y = float(2.0 * capsule.radius)
            marker.color.r = 0.15
            marker.color.g = 0.55
            marker.color.b = 1.0
            marker.color.a = 0.65
            marker_array.markers.append(marker)
            # Its rounded ends, in their own namespace: the cylinders keep the
            # ids subscribers read (0, 1, 2: the right arm).
            for cap in range(2):
                ball = Marker()
                ball.header = marker.header
                ball.ns = 'rtcosmik_collision_caps'
                ball.id = 2 * idx + cap
                ball.type = Marker.SPHERE
                ball.action = Marker.ADD
                ball.pose.orientation.w = 1.0
                ball.scale.x = ball.scale.y = ball.scale.z = float(2.0 * capsule.radius)
                ball.color = marker.color
                marker_array.markers.append(ball)
        return pose_array, marker_array

    @staticmethod
    def _set_position(pose, xyz):
        position = pose.position
        position.x, position.y, position.z = float(xyz[0]), float(xyz[1]), float(xyz[2])

    def _clear_collision_markers(self, stamp):
        array = MarkerArray()
        for ns in ('rtcosmik_collision', 'rtcosmik_collision_caps'):
            marker = Marker(action=Marker.DELETEALL, ns=ns)
            marker.header = Header(stamp=stamp, frame_id=self.world_frame_id)
            array.markers.append(marker)
        self.collision_marker_publisher_.publish(array)

    def _frames(self):
        """The frames to process: each a (frames, stamp, counters, capture times,
        advance) tuple, or None when no new set is ready yet. The frames are every
        camera's, the worn one's last; the rest is the fixed ones'. ``advance``: how many
        camera frames went by since the last set. With ``replay_every_frame``,
        every frame of the recordings in order, then the end; otherwise the newest
        frames of the camera processes."""
        if not self._replay_every_frame:
            # As the standalone live process: a camera the others went on
            # without is offline, and the frames are processed without it.
            reader = NewestFrames(self._frame_counters, self._camera_buffers, self._camera_locks,
                                  self._camera_timestamps, self._frame_shape,
                                  logger=self._core_logger)
            last_health_check_t = 0.0
            while self.stop_event is not None and not self.stop_event.is_set():
                now_t = time.monotonic()
                if now_t - last_health_check_t > 1.0:
                    self._assert_camera_processes_alive()
                    last_health_check_t = now_t
                frame_set = reader.read()
                if frame_set is None:
                    yield None
                    continue
                stamps, counters = (entries[:self._num_cameras]
                                    for entries in (frame_set.stamps, frame_set.counters))
                yield (frame_set.frames, self._bundle_stamp(stamps), counters, stamps,
                       frame_set.advance or 1)
            return
        width, height = self._frame_shape[1], self._frame_shape[0]
        source = OfflineVideoSource(paths=self._replay_sources, size_wh=(width, height))
        count = 0
        try:
            while not self.stop_event.is_set():
                frames = source.read()
                if frames is None:
                    break
                count += 1
                yield (frames, self.get_clock().now().to_msg(), [count] * self._num_cameras,
                       [float('nan')] * self._num_cameras, 1)
        finally:
            source.release()
            self.get_logger().info(f'Replay of every frame finished: {count} frames processed')

    def _processing_loop(self):
        # This thread owns the recorder: it records every frame, and closes it
        # once it stops processing (destroy_node waits for that).
        recorder = Recorder(settings, self._num_cameras,
                            logger=self._core_logger).start()
        human_model = None
        human_data = None
        worn = None

        try:
            # The per-frame chain run_pipeline.py runs too: front end, fusion,
            # world transform, filter, inverse kinematics and the frame's status
            # (docs/adr/0005-one-per-frame-pipeline-shared-by-standalone-and-ros.md).
            # Imported here, as FramePipeline does: importing this module does
            # not load the GPU stack.
            from rtcosmik.front_end.estimator import EstimatorFrontEnd
            calibration = self._calibration
            if self._worn_intrinsics is not None:
                worn = WornProcess(calibration, *self._worn_intrinsics, settings.fs,
                                   self._frame_shape, self._core_logger)
            pipeline = FramePipeline(
                settings, calibration,
                front_end=EstimatorFrontEnd(settings, calibration.intrinsics,
                                            image_size=(self._frame_shape[1], self._frame_shape[0]),
                                            surface=True),
                logger=self._core_logger, collision_body=True)

            for frame_bundle in self._frames():
                if frame_bundle is None:
                    time.sleep(0.001)
                    continue
                frames, frame_stamp, counters, capture_times, advance = frame_bundle

                if self._recalibrate.is_set():
                    self._recalibrate.clear()
                    pipeline.recalibrate()
                if worn is None:
                    result = pipeline.process(frames, advance)
                else:
                    result, view = worn.process(pipeline, frames[:-1], frames[-1], advance)
                    self._publish_worn_transform(view, frame_stamp)
                if result.collision_body is not self._collision_body:
                    if result.collision_body is None:
                        # Recalibrated: the previous person's capsules go.
                        self._clear_collision_markers(frame_stamp)
                    else:
                        self._capsule_messages = self._make_capsule_messages(result.collision_body)
                    self._collision_body = result.collision_body
                # Every processed frame is recorded and its status published, lost ones too.
                recorder.record(counters, capture_times, result)
                self._publish_status(result, frame_stamp, capture_times,
                                     None if worn is None else self._worn_status(
                                         frames[-1], view, worn.marker))
                if result.status is FrameStatus.LOST:
                    continue

                if result.status is FrameStatus.CALIBRATING:
                    calibrated = result.calibrated_model
                    human_model, human_data = calibrated.model, calibrated.data
                    self._has_freeflyer_model = self._model_has_freeflyer(human_model)
                    # The model as it moves: with its hands when they are estimated.
                    self._write_scaled_urdf_from_pin_model(
                        calibrated.hand_model if self._hands else human_model,
                        self.scaled_urdf_output_path,
                        human_visual_model=(calibrated.hand_visual_model if self._hands
                                            else calibrated.visual_model),
                        human_collision_model=calibrated.collision_model,
                        human_hand_links=hand_links(calibrated.hand_model) if self._hands else (),
                    )
                    if self._init_done_announced:
                        self._update_robot_description()
                    self._announce_initialization_done()
                    # Lets the replay sources advance past their held frame.
                    self._calibrated_event.set()
                    continue

                self._publish_outputs(
                    dict(zip(settings.marker_names, result.markers)),
                    result.q,
                    stamp=frame_stamp,
                    human_model=human_model,
                    human_data=human_data,
                    # Not the result's, NaN for a hand not seen: left out of the
                    # joint states, its TF would stay behind in the room.
                    fingers=pipeline.solver.fingers if self._hands else None,
                )
                if self._hands:
                    self._publish_hand_markers(result.hands, frame_stamp)

        except Exception as exc:
            if self.stop_event is not None:
                self.stop_event.set()
            self.get_logger().error(
                f'RT-COSMIK runtime loop crashed: {exc}\n{traceback.format_exc()}'
            )
            self.failed.set()
        finally:
            if worn is not None:
                worn.close()
            recorder.close()
            self.get_logger().info('RT-COSMIK runtime loop terminated.')

    def _on_recalibrate(self, request, response):
        self._recalibrate.set()
        response.success = True
        response.message = ('recalibrating on the next frame the person is tracked in: '
                            'they should stand still, in full view of the cameras')
        self.get_logger().info(response.message)
        return response

    def _update_robot_description(self):
        """Hand robot_state_publisher the recalibrated person's URDF."""
        if not self._description_client.service_is_ready():
            self.get_logger().warning(
                f'{ROBOT_STATE_PUBLISHER} not found: the robot description keeps the '
                'previous calibration\'s segment lengths')
            return
        urdf = self.scaled_urdf_output_path.read_text()
        future = self._description_client.call_async(SetParameters.Request(parameters=[
            Parameter(name='robot_description', value=ParameterValue(
                type=ParameterType.PARAMETER_STRING, string_value=urdf))]))
        future.add_done_callback(lambda done: None if done.result().results[0].successful
                                 else self.get_logger().warning(
                                     'robot_state_publisher refused the new robot description: '
                                     f'{done.result().results[0].reason}'))

    @staticmethod
    def _worn_status(image, view, marker):
        """What locates the worn camera, or why nothing does."""
        if image is None:
            return 'no image'
        if view is not None and view.pose is not None:
            return view.by
        return 'not placed' if view is not None and marker is None else 'lost'

    def _publish_status(self, result, stamp, capture_times, worn=None):
        """The frame's status on /rtcosmik/status: the status word, a level for
        monitoring tools, and the recording's status columns as values; then, with a
        worn camera, what locates it (``worn``)."""
        values = status_values(result, settings.marker_names, self._num_cameras, capture_times,
                               hands=self._hands)
        if worn is not None:
            values['worn_camera'] = worn
        level = STATUS_LEVELS[result.status]
        if result.person_changed and level == DiagnosticStatus.OK:
            # Tracked with the model of someone who may have left.
            level = DiagnosticStatus.WARN
        status = DiagnosticStatus(
            level=level, name='rtcosmik: person tracking', message=result.status.value,
            values=[KeyValue(key=key, value=str(value)) for key, value in values.items()])
        self.status_publisher_.publish(DiagnosticArray(header=Header(stamp=stamp), status=[status]))

    def _landmark_marker(self, ns, idx, name, xyz, stamp, size=0.02, rgb=(1.0, 0.2, 0.2)):
        """A landmark's marker, at ``xyz``: made the first time, then moved."""
        marker = self._landmark_markers.get((ns, idx))
        if marker is None:
            marker = self._landmark_markers[ns, idx] = Marker()
            marker.header.frame_id = self.world_frame_id
            marker.ns = ns
            marker.id = idx
            marker.type = Marker.SPHERE
            marker.pose.orientation.w = 1.0
            marker.scale.x = marker.scale.y = marker.scale.z = size
            marker.color.r, marker.color.g, marker.color.b = rgb
            marker.color.a = 1.0
            marker.text = name
        marker.header.stamp = stamp
        marker.action = Marker.ADD
        self._set_position(marker.pose, xyz)
        return marker

    def _publish_hand_markers(self, hands, stamp):
        """Each hand's 21 measured joints, filtered as the landmarks are; those
        of a hand no camera sees are deleted, not left where they last were."""
        points = np.full((len(HAND_MARKERS), 3), np.nan) if hands is None else hands.points
        marker_array = MarkerArray()
        for idx, (name, xyz) in enumerate(zip(HAND_MARKERS, points)):
            seen = bool(np.all(np.isfinite(xyz)))
            marker = self._landmark_marker('rtcosmik_hand_markers', idx, name,
                                           xyz if seen else np.zeros(3), stamp, size=0.012,
                                           rgb=(1.0, 0.8, 0.0))
            if not seen:
                marker.action = Marker.DELETE
            marker_array.markers.append(marker)
        self.hand_marker_publisher_.publish(marker_array)

    def _publish_outputs(self, markers, q_values, stamp=None, human_model=None, human_data=None,
                         fingers=None):
        now = stamp if stamp is not None else self.get_clock().now().to_msg()

        try:
            q_array = np.asarray(q_values, dtype=float).flatten()
        except Exception as exc:
            self._warn_throttled(f'Skipping q publish, invalid q payload type: {exc}')
            q_array = np.array([], dtype=float)
        q_is_valid = q_array.size > 0 and np.all(np.isfinite(q_array))
        if q_array.size > 0:
            if q_is_valid:
                q_msg = Float64MultiArray()
                q_msg.data = [float(v) for v in q_array]
                self.q_publisher_.publish(q_msg)

                if self.joint_names:
                    q_joints = self._extract_joint_positions(
                        q_array if fingers is None else np.concatenate([q_array, fingers]))
                    joint_count = min(len(self.joint_names), len(q_joints))
                    js_msg = JointState()
                    js_msg.header = Header(stamp=now, frame_id=self.world_frame_id)
                    js_msg.name = self.joint_names[:joint_count]
                    js_msg.position = q_joints[:joint_count]
                    self.joint_state_publisher_.publish(js_msg)

                if self.publish_base_tf:
                    self._publish_base_transform(q_array, now)
            else:
                self._warn_throttled('Skipping non-finite q sample.')

        if self.enable_markers:
            marker_array = MarkerArray()
            for idx, (name, xyz) in enumerate(markers.items()):
                if not np.all(np.isfinite(xyz)):
                    continue
                marker_array.markers.append(self._landmark_marker('rtcosmik_markers', idx, name, xyz, now))
            self.marker_publisher_.publish(marker_array)

        if q_is_valid:
            self._publish_collision_capsules(human_model, human_data, q_array, now)

    def _extract_joint_positions(self, q_array):
        """
        Map full configuration to articulated joint values expected by JointState.
        If a free-flyer is present, RT-COSMIK q layout is [x y z qx qy qz qw joints...].
        The hands' joints follow the body's in both (hand_chain.with_hands).
        """
        if not self.joint_names:
            return []

        expected = len(self.joint_names)
        if self._has_freeflyer_model and q_array.size >= expected + 7:
            return [float(v) for v in q_array[7:7 + expected]]
        return [float(v) for v in q_array[:expected]]

    def _publish_base_transform(self, q_array, stamp):
        if self.tf_broadcaster_ is None:
            return
        if not self._has_freeflyer_model:
            return
        if q_array.size < 7:
            return

        quat = np.asarray(q_array[3:7], dtype=float)
        if not np.all(np.isfinite(quat)) or not np.all(np.isfinite(q_array[:3])):
            self._warn_throttled('Skipping non-finite base transform sample.')
            return
        quat_norm = np.linalg.norm(quat)
        if quat_norm < 1e-12:
            return
        quat /= quat_norm

        # Apply a fixed freeflyer correction so RViz axes follow project convention.
        t_current = np.asarray(q_array[:3], dtype=float).reshape(3)
        q_current = pin.Quaternion(float(quat[3]), float(quat[0]), float(quat[1]), float(quat[2]))
        t_current_se3 = pin.SE3(q_current.matrix(), t_current)
        t_correction = pin.SE3(self._ff_rotation_correction, np.zeros(3))
        t_corrected = t_correction * t_current_se3
        q_corrected = pin.Quaternion(t_corrected.rotation)

        msg = TransformStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = self.world_frame_id
        msg.child_frame_id = self.base_frame_id
        msg.transform.translation.x = float(t_corrected.translation[0])
        msg.transform.translation.y = float(t_corrected.translation[1])
        msg.transform.translation.z = float(t_corrected.translation[2])
        msg.transform.rotation.x = float(q_corrected.x)
        msg.transform.rotation.y = float(q_corrected.y)
        msg.transform.rotation.z = float(q_corrected.z)
        msg.transform.rotation.w = float(q_corrected.w)
        self.tf_broadcaster_.sendTransform(msg)

    def _publish_worn_transform(self, view, stamp):
        """Where the worn camera is, on TF; nothing in a frame it is not located in."""
        if view is None or view.pose is None or self.tf_broadcaster_ is None:
            return
        camera = pin.SE3(view.pose[:, :3], view.pose[:, 3]).inverse()       # to the world
        quaternion = pin.Quaternion(camera.rotation)
        msg = TransformStamped()
        msg.header = Header(stamp=stamp, frame_id=self.world_frame_id)
        msg.child_frame_id = WORN_FRAME
        for axis, value in zip('xyz', camera.translation):
            setattr(msg.transform.translation, axis, float(value))
        for axis in 'xyzw':
            setattr(msg.transform.rotation, axis, float(getattr(quaternion, axis)))
        self.tf_broadcaster_.sendTransform(msg)

    def destroy_node(self):
        """Stop in order: the processing, which records and publishes (its
        thread closes the recorder as it ends), then the camera processes, as
        run_pipeline.py stops them, then the node. ROS itself is shut down
        last, by main(): a publisher never outlives its context mid-frame."""
        if self.stop_event is not None:
            self.stop_event.set()
        if self._runtime_thread is not None and self._runtime_thread.is_alive():
            self._runtime_thread.join(timeout=30.0)
            if self._runtime_thread.is_alive():
                self.get_logger().warning('The processing did not stop within 30 s.')
        if self.processes:
            stop_processes(self.processes, self.stop_event, self._camera_barrier)
        super().destroy_node()


def main(args=None):
    # Ctrl-C and SIGTERM handled here, not by rclpy, whose handler would shut
    # ROS down while the processing thread still publishes.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    stop = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())
    node = RTCosmikMarkerBridge()
    try:
        while not stop.is_set() and not node.failed.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if node.failed.is_set():
        # A non-zero exit, which the launch reports and shuts down on.
        sys.exit(1)


if __name__ == '__main__':
    main()
