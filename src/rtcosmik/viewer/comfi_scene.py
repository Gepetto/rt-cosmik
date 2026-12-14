"""The scene of a run in Rerun: the COMFI room, the cameras, bodies and markers.

Ported from the dataset's own example code (Gepetto/comfi-examples,
``scripts/visualization/viz_all_data.py`` and ``comfi_examples/viz_utils.py``:
``define_scene``, ``draw_table``, ``add_markers_to_meshcat``,
``make_visuals_gray``, ``load_robot_panda``, ``load_robot_base_pose``), so a
replayed trial is shown in the room it was recorded in. The room is resolved
from the dataset root, the participant id and the task name:

==================  =========================================================
floor               the 3D view's grid at z = 0 (the world frame is z up)
cameras             the run's own calibration, each camera with its image and
                    the markers projected into it; on COMFI's two supports
force plates        the five plates of comfi-examples, flush with the floor
                    (only the plates: forces are not drawn)
tables              two different tables, neither recorded by the dataset: the
                    robot is mounted on its own table, placed here relative to
                    the robot base (it moves with the robot between sessions);
                    the tasks done at a work bench use comfi-examples' fixed
                    table pose, at the bench's height
robot               the Franka Panda (example-robot-data), placed by
                    ``robot/robot_in_world/<id>/robot_base_pose.yaml`` and
                    driven by ``robot/aligned/<id>/<id>_<task>.csv``, matched to
                    video frames by camera-0 timestamp
bodies              any number of human models, each with its own colour and
                    opacity; the model itself is the caller's (the pipeline's
                    calibrated model, or a run's model rebuilt for a figure)
markers             point sets, drawn in 3D and projected into each image
==================  =========================================================

The force arrows of the original viewer are not ported.

Every dataset asset is optional. :meth:`TrialAssets.resolve` records what it
could not find and the scene simply leaves it out, so the same code draws a
bare floor for a live run on cameras that belong to no dataset.

Bodies and the robot are drawn from the meshes pinocchio loaded for their
models, already scaled, whatever their file format (the robot's are Collada,
which Rerun cannot read itself).
"""

from dataclasses import dataclass, field
import logging
from pathlib import Path

import cv2
import numpy as np
import pinocchio as pin
import rerun as rr

LOGGER = logging.getLogger(__name__)

#: The robot's table (m): long side along the robot's x axis, the robot base
#: this far from its back edge and centred across it, top at the base's height.
#: Sized and placed by projecting it onto the videos of several participants;
#: the width is kept just inside the operators' closest approach (the front of
#: the pelvis and the knees come within 0.37 m of the robot's axis) so the body
#: does not sink into it.
ROBOT_TABLE_LENGTH, ROBOT_TABLE_WIDTH, ROBOT_TABLE_BACK = 1.20, 0.70, 0.18
#: The work bench of the tasks below: comfi-examples' table pose and size (x, y
#: extent), at the bench's height, checked the same way.
WORK_TABLE_TASKS = ("Screwing", "ScrewingSat", "Polishing", "PolishingSat",
                    "Hammering", "HammeringSat", "Welding", "WeldingSat")
WORK_TABLE_CENTRE_XY, WORK_TABLE_SIZE, WORK_TABLE_HEIGHT = (0.9, -0.6), (0.90, 1.80), 0.75
TABLE_THICKNESS, TABLE_LEG, TABLE_INSET = 0.04, 0.05, 0.05
#: Force plates, from comfi-examples: (x, y) size and centre (m), on the floor.
FORCE_PLATES = (((0.5, 0.6), (-0.83, -0.3)), ((0.5, 0.6), (-0.25, -0.3)), ((0.5, 0.6), (0.39, -0.3)),
                ((0.9, 1.8), (-1.68, -0.3)), ((0.5, 0.6), (-0.25, 0.3)))
FORCE_PLATE_THICKNESS = 0.01
FORCE_PLATE_RGBA = (0.5, 0.5, 0.5, 1.0)
#: Default colours, from comfi-examples: brown top, grey legs.
TABLE_TOP_RGBA = (0.80, 0.60, 0.40, 1.0)
TABLE_LEG_RGBA = (0.45, 0.45, 0.45, 1.0)
#: The two camera supports of COMFI hold cameras 0-2 and 4-6.
CAMERA_SUPPORTS = ((0, 2), (4, 6))
#: Camera images are shown this wide (px), as JPEG of this quality: four
#: 1280 x 720 views cost about 2.5 ms per frame on the display thread.
IMAGE_WIDTH, JPEG_QUALITY = 640, 80


def is_comfi(root):
    """A COMFI dataset root: it carries the robot's placement in the mocap world."""
    return (Path(root) / "robot" / "robot_in_world").is_dir()


def task_has_robot(task):
    """Whether a COMFI task involves the robot: its name contains \"robot\"."""
    return task is not None and "robot" in task.lower()


def robot_joints_by_frame(dataset, participant, task):
    """Video frame index -> the Panda's 7 joint positions, for one trial.

    COMFI's robot rows carry camera 0's own timestamps, so a row is matched to
    the video frame whose timestamp is within 1 ms; recordings that start late
    simply cover fewer frames. Empty when the trial has no robot states.
    """
    import pandas as pd
    path = Path(dataset) / "robot" / "aligned" / participant / f"{participant}_{task}.csv"
    stamps = Path(dataset) / "videos" / participant / task / "camera_0_timestamps.csv"
    if not (path.is_file() and stamps.is_file()):
        return {}
    robot = pd.read_csv(path)
    if robot.empty:
        return {}
    video = pd.read_csv(stamps)
    video_ns = pd.to_datetime(video["timestamp"], utc=True).astype("int64").to_numpy()
    robot_ns = pd.to_datetime(robot["_cam_time"], utc=True).astype("int64").to_numpy()
    index = np.clip(np.searchsorted(video_ns, robot_ns), 0, len(video_ns) - 1)
    exact = np.abs(video_ns[index] - robot_ns) < 1_000_000
    joints = robot[[f"panda_joint{i}_position[rad]" for i in range(1, 8)]].to_numpy(float)
    return {int(video["frame_index"].iloc[i]): joints[k]
            for k, i in enumerate(index) if exact[k] and np.isfinite(joints[k]).all()}


def robot_table(world_T_robot):
    """The robot's table, from the robot base pose: only the base's heading and
    position are used, so a slightly tilted base calibration leaves it level."""
    R, t = world_T_robot[:3, :3], world_T_robot[:3, 3]
    yaw = np.arctan2(R[1, 0], R[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    pose = np.eye(4)
    pose[:2, :2] = [[c, -s], [s, c]]
    pose[:2, 3] = t[:2] + (ROBOT_TABLE_LENGTH / 2 - ROBOT_TABLE_BACK) * np.array([c, s])
    return {"pose": pose, "size": (ROBOT_TABLE_LENGTH, ROBOT_TABLE_WIDTH), "height": float(t[2])}


@dataclass
class TrialAssets:
    """What the scene of one trial needs, resolved from the dataset layout."""

    participant: str = None
    task: str = None
    comfi: bool = False                              # COMFI's room: its camera supports
    robot_base: np.ndarray = None                    # 4x4 world_T_robot
    robot_joints: dict = field(default_factory=dict)  # video frame -> 7 joint positions
    table: dict = None      # pose (4x4, floor under the top's centre, x along size[0]), size, height
    force_plates: tuple = ()                         # ((size x, size y), (centre x, centre y))
    missing: list = field(default_factory=list)

    @classmethod
    def resolve(cls, dataset, participant, task):
        """Find every asset of a trial; whatever is absent is left out and listed."""
        assets = cls(participant=str(participant), task=task)
        if dataset is None or participant is None:
            assets.missing.append("dataset")
            return assets
        root = Path(dataset)
        assets.comfi = is_comfi(root)

        # The room itself -- robot, tables, force plates -- is COMFI's lab: only
        # drawn for COMFI, recognised by the robot calibration it ships. Another
        # dataset in the same layout gets its cameras and the floor.
        if not is_comfi(root):
            assets.missing.append("COMFI room (not a COMFI dataset)")
        elif task_has_robot(task):
            base = root / "robot" / "robot_in_world" / str(participant) / "robot_base_pose.yaml"
            if base.is_file():
                import yaml
                pose = yaml.safe_load(base.read_text())["world_T_robot"]
                assets.robot_base = np.asarray(pose["matrix_4x4"], dtype=float)
                assets.robot_joints = robot_joints_by_frame(root, str(participant), task)
                if not assets.robot_joints:
                    assets.missing.append("robot joint states")
            else:
                assets.missing.append("robot base pose")
        if assets.robot_base is not None:
            assets.table = robot_table(assets.robot_base)
        elif task in WORK_TABLE_TASKS and is_comfi(root):
            pose = np.eye(4)
            pose[:2, 3] = WORK_TABLE_CENTRE_XY
            assets.table = {"pose": pose, "size": WORK_TABLE_SIZE, "height": WORK_TABLE_HEIGHT}
        if is_comfi(root) and (root / "forces").is_dir():
            assets.force_plates = FORCE_PLATES
        if assets.missing:
            LOGGER.info("[SCENE] %s/%s: not found, left out: %s", participant, task,
                        ", ".join(assets.missing))
        return assets


def _rgba8(rgba):
    return [int(round(255 * float(channel))) for channel in rgba]


def _vertex_normals(vertices, triangles):
    """Each vertex's normal: the area-weighted mean of its triangles'."""
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    faces = np.cross(b - a, c - a)
    normals = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(normals, triangles[:, k], faces)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.where(length > 0, length, 1.0)


def camera_in_world(calibration, index):
    """Camera ``index``'s axes (columns, OpenCV's: x right, y down, z ahead) and
    centre in the world, from a :class:`~rtcosmik.calibration.Calibration`."""
    R, T = calibration.projections[index][:, :3], calibration.projections[index][:, 3]
    return calibration.world_R @ R.T, calibration.world_R @ (-R.T @ T) + calibration.world_T


class _Posed:
    """A model in the recording under ``root``: each mesh once, placed from q."""

    def __init__(self, recording, root, model, visual_model, rgba=None):
        self.recording, self.root = recording, root
        self.model, self.data = model, model.createData()
        self.visual_model = visual_model
        self.placements = pin.GeometryData(visual_model)
        self.drawn = []      # (index, entity) of the geometries that are meshes
        for index, geometry in enumerate(visual_model.geometryObjects):
            shape = geometry.geometry
            if not hasattr(shape, "tri_indices"):
                continue
            vertices = np.asarray(shape.vertices(), dtype=np.float32)
            triangles = np.array([[shape.tri_indices(i)[k] for k in range(3)]
                                  for i in range(shape.num_tris)], dtype=np.uint32)
            entity = f"{root}/{geometry.name}"
            recording.log(entity, rr.Mesh3D(
                vertex_positions=vertices, triangle_indices=triangles,
                vertex_normals=_vertex_normals(vertices, triangles),
                albedo_factor=_rgba8(geometry.meshColor if rgba is None else rgba)), static=True)
            self.drawn.append((index, entity))

    def pose(self, q):
        pin.forwardKinematics(self.model, self.data, np.asarray(q, dtype=float))
        pin.updateGeometryPlacements(self.model, self.data, self.visual_model, self.placements)
        for index, entity in self.drawn:
            placement = self.placements.oMg[index]
            self.recording.log(entity, rr.Transform3D(translation=placement.translation,
                                                      mat3x3=placement.rotation))


class ComfiScene:
    """The scene of one run in a Rerun recording.

    Typical use, one body tracked::

        scene = ComfiScene(recording, calibration, TrialAssets.resolve(root, "1012", "RobotWelding"))
        scene.add_body("estimate", model, visual_model)
        for frame, (q, images) in enumerate(stream):
            recording.set_time("frame", sequence=frame)
            scene.show_images(images)
            scene.show(frame, {"estimate": q})

    Every call logs at the recording's current time, which the caller sets.

    Args:
        recording: a ``rerun.RecordingStream``.
        calibration: the run's :class:`~rtcosmik.calibration.Calibration`: its
            cameras are drawn, with their images; None draws no camera.
        assets: a :class:`TrialAssets`, or None for a bare floor.
        cameras: without a calibration, the ids of the cameras whose images
            :meth:`show_images` shows, unplaced.
        table_rgba, robot_rgba: override the table and robot colours (e.g. a
            light grey so bodies stand out); None keeps the dataset's look.
    """

    def __init__(self, recording, calibration=None, assets=None, cameras=None, table_rgba=None,
                 robot_rgba=None):
        self.recording = recording
        self.calibration = calibration
        self._cameras = list(cameras or ())
        self.assets = assets or TrialAssets()
        self.bodies = {}
        self.robot = None
        self._robot_q = None
        self._image_scale = {}      # camera id -> image shrink factor, once an image is shown
        recording.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        if calibration is not None:
            self._draw_cameras()
        self._draw_force_plates()
        if self.assets.table is not None:
            self._draw_table(self.assets.table, table_rgba)
        if self.assets.robot_base is not None:
            self._load_robot(robot_rgba)

    # -- static elements ---------------------------------------------------

    def _camera_ids(self):
        if self.calibration is None:
            return self._cameras
        cameras = self.calibration.cameras
        return list(cameras) if cameras is not None else list(range(self.calibration.num_cameras))

    def _draw_cameras(self):
        centres = {}
        for index, camera_id in enumerate(self._camera_ids()):
            axes, centre = camera_in_world(self.calibration, index)
            self.recording.log(f"world/cameras/camera_{camera_id}",
                               rr.Transform3D(translation=centre, mat3x3=axes), static=True)
            centres[camera_id] = centre
        if self.assets.comfi:
            for a, b in CAMERA_SUPPORTS:           # the bar each pair is mounted on
                if a in centres and b in centres:
                    self.recording.log(f"world/cameras/support_{a}_{b}", rr.LineStrips3D(
                        [[centres[a], centres[b]]], radii=0.025, colors=[[3, 3, 3]]), static=True)

    def _draw_table(self, table, rgba=None):
        """comfi-examples' draw_table, for any size and height: a top and four legs."""
        top_rgba, leg_rgba = (rgba, rgba) if rgba is not None else (TABLE_TOP_RGBA, TABLE_LEG_RGBA)
        (length, width), height = table["size"], table["height"]
        leg_height = height - TABLE_THICKNESS
        xs = (length / 2 - TABLE_INSET - TABLE_LEG / 2, -length / 2 + TABLE_INSET + TABLE_LEG / 2)
        ys = (width / 2 - TABLE_INSET - TABLE_LEG / 2, -width / 2 + TABLE_INSET + TABLE_LEG / 2)
        centres = [(0.0, 0.0, height - TABLE_THICKNESS / 2)] + [
            (x, y, leg_height / 2) for x in xs for y in ys]
        half_sizes = [(length / 2, width / 2, TABLE_THICKNESS / 2)] + [
            (TABLE_LEG / 2, TABLE_LEG / 2, leg_height / 2)] * 4
        self.recording.log("world/room/table", rr.Transform3D(
            translation=table["pose"][:3, 3], mat3x3=table["pose"][:3, :3]), static=True)
        self.recording.log("world/room/table", rr.Boxes3D(
            centers=centres, half_sizes=half_sizes, colors=[_rgba8(top_rgba)] + [_rgba8(leg_rgba)] * 4,
            fill_mode="solid"), static=True)

    def _draw_force_plates(self):
        plates = self.assets.force_plates
        if not plates:
            return
        self.recording.log("world/room/force_plates", rr.Boxes3D(
            centers=[(cx, cy, FORCE_PLATE_THICKNESS / 2) for _, (cx, cy) in plates],
            half_sizes=[(sx / 2, sy / 2, FORCE_PLATE_THICKNESS / 2) for (sx, sy), _ in plates],
            colors=[_rgba8(FORCE_PLATE_RGBA)] * len(plates), fill_mode="solid"), static=True)

    def _load_robot(self, rgba=None):
        import example_robot_data as erd
        panda = erd.load("panda")
        base = self.assets.robot_base
        self.recording.log("world/room/robot", rr.Transform3D(
            translation=base[:3, 3], mat3x3=base[:3, :3]), static=True)
        self.robot = _Posed(self.recording, "world/room/robot", panda.model, panda.visual_model,
                            rgba)
        self._robot_q = pin.neutral(panda.model)

    # -- bodies, markers and images ----------------------------------------

    def add_body(self, name, model, visual_model, rgba=None):
        """Draw a human model under ``world/bodies/<name>``, posed by :meth:`show`;
        ``rgba`` colours it uniformly (alpha < 1 makes it translucent), None keeps
        its own colours. Adding a name again replaces the body."""
        self.bodies[name] = _Posed(self.recording, f"world/bodies/{name}", model, visual_model,
                                   rgba)
        return self.bodies[name]

    def show_images(self, images):
        """Each camera's image (BGR, in the calibration's camera order), shrunk
        to IMAGE_WIDTH px wide; None for a camera without one."""
        for index, (camera_id, image) in enumerate(zip(self._camera_ids(), images)):
            if image is None:
                continue
            height, width = image.shape[:2]
            scale = IMAGE_WIDTH / width
            size = (IMAGE_WIDTH, int(round(height * scale)))
            entity = f"world/cameras/camera_{camera_id}/image"
            if camera_id not in self._image_scale and self.calibration is not None:
                K = np.array(self.calibration.intrinsics[index], dtype=float)
                K[:2] *= scale
                self.recording.log(entity, rr.Pinhole(
                    image_from_camera=K, resolution=list(size),
                    camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=0.4), static=True)
            self._image_scale[camera_id] = scale
            small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            _, jpeg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            self.recording.log(entity, rr.EncodedImage(contents=jpeg.tobytes(),
                                                       media_type="image/jpeg"))

    def set_markers(self, name, positions, rgba=(0.5, 0.5, 0.5, 1.0), radius=0.012,
                    in_images=True):
        """Draw a marker set: (n, 3) world positions, non-finite rows left out,
        under ``world/markers/<name>``, and projected into each camera's image
        once it has one (points behind a camera left out), unless ``in_images``
        is False (no new image this frame). ``rgba``: one colour, or one per point."""
        positions = np.asarray(positions, dtype=float).reshape(-1, 3)
        shown = np.isfinite(positions).all(axis=1)
        positions = positions[shown]
        rgba = np.asarray(rgba, dtype=float)
        colours = (np.array([_rgba8(c) for c in rgba[shown]], dtype=np.uint8).reshape(-1, 4)
                   if rgba.ndim == 2 else np.array([_rgba8(rgba)], dtype=np.uint8))
        self.recording.log(f"world/markers/{name}",
                           rr.Points3D(positions, radii=radius, colors=colours))
        if self.calibration is None or not in_images:
            return
        reference = (positions - self.calibration.world_T) @ self.calibration.world_R
        distortions = self.calibration.distortions or [None] * self.calibration.num_cameras
        for index, camera_id in enumerate(self._camera_ids()):
            scale = self._image_scale.get(camera_id)
            if scale is None:
                continue
            R, T = self.calibration.projections[index][:, :3], self.calibration.projections[index][:, 3]
            in_front = (reference @ R.T + T)[:, 2] > 0
            ahead = reference[in_front]
            pixels = np.empty((0, 2))
            if len(ahead):
                K = np.array(self.calibration.intrinsics[index], dtype=float)
                K[:2] *= scale
                dist = distortions[index]
                projected, _ = cv2.projectPoints(
                    ahead, cv2.Rodrigues(np.asarray(R, dtype=float))[0], np.asarray(T, dtype=float),
                    K, None if dist is None else np.asarray(dist, dtype=float))
                pixels = projected.reshape(-1, 2)
            self.recording.log(f"world/cameras/camera_{camera_id}/image/{name}", rr.Points2D(
                pixels, radii=2.5, colors=colours[in_front] if len(colours) > 1 else colours))

    def clear_markers(self, name):
        """Remove a marker set, in 3D and from the images, from now on."""
        self.recording.log(f"world/markers/{name}", rr.Clear(recursive=False))
        for camera_id in self._image_scale:
            self.recording.log(f"world/cameras/camera_{camera_id}/image/{name}",
                               rr.Clear(recursive=False))

    def show(self, frame=None, configurations=None):
        """Pose the bodies (name -> q) and put the robot in its state at video
        ``frame``; the robot keeps its last state on frames without one."""
        for name, q in (configurations or {}).items():
            self.bodies[name].pose(q)
        if self.robot is not None:
            joints = None if frame is None else self.assets.robot_joints.get(int(frame))
            if joints is not None:
                self._robot_q[:7] = joints
            self.robot.pose(self._robot_q)
