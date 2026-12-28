"""The room a COMFI trial was recorded in: its robot, tables and force plates.

Ported from the dataset's own example code (Gepetto/comfi-examples,
``scripts/visualization/viz_all_data.py`` and ``comfi_examples/viz_utils.py``:
``define_scene``, ``draw_table``, ``add_markers_to_meshcat``,
``make_visuals_gray``, ``load_robot_panda``, ``load_robot_base_pose``), so a
replayed trial is shown in the room it was recorded in. The room is resolved
from the dataset root, the participant id and the task name:

==================  =========================================================
camera supports     the bars COMFI's two pairs of cameras are mounted on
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
==================  =========================================================

The force arrows of the original viewer are not ported.

Every dataset asset is optional. :meth:`TrialAssets.resolve` records what it
could not find and the scene simply leaves it out, so the same code draws a
bare floor for a run on cameras that belong to no dataset.
"""

from dataclasses import dataclass, field
import logging
from pathlib import Path

import numpy as np
import pinocchio as pin

from rtcosmik.viewer.page import Body, camera_in_world, wxyz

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
    video_ns = pd.to_datetime(video["timestamp"], utc=True).dt.as_unit("ns").astype("int64").to_numpy()
    robot_ns = pd.to_datetime(robot["_cam_time"], utc=True).dt.as_unit("ns").astype("int64").to_numpy()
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


def _rgb8(rgba):
    return tuple(int(round(255 * float(channel))) for channel in rgba[:3])


class Room:
    """What ``assets`` (a :class:`TrialAssets`, or None for nothing) found of a
    trial's room, on a page; :meth:`show` moves the robot.

    Args:
        scene: the page's ``server.scene``.
        calibration: the run's :class:`~rtcosmik.calibration.Calibration`, to
            draw COMFI's camera supports between its cameras.
    """

    def __init__(self, scene, assets=None, calibration=None):
        self.scene, self.assets = scene, assets or TrialAssets()
        self.robot = None
        if self.assets.comfi and calibration is not None and calibration.cameras is not None:
            self._draw_supports(calibration)
        for i, ((sx, sy), (cx, cy)) in enumerate(self.assets.force_plates):
            scene.add_box(f"/room/force_plates/{i}", _rgb8(FORCE_PLATE_RGBA),
                          (sx, sy, FORCE_PLATE_THICKNESS),
                          position=(cx, cy, FORCE_PLATE_THICKNESS / 2))
        if self.assets.table is not None:
            self._draw_table(self.assets.table)
        if self.assets.robot_base is not None:
            self._load_robot(self.assets.robot_base)

    def _draw_supports(self, calibration):
        centres = {camera: camera_in_world(calibration, i)[1]
                   for i, camera in enumerate(calibration.cameras)}
        for a, b in CAMERA_SUPPORTS:
            if a in centres and b in centres:
                self.scene.add_line_segments(f"/room/support_{a}_{b}",
                                             np.array([[centres[a], centres[b]]], np.float32),
                                             (3, 3, 3), thickness=0.02)

    def _draw_table(self, table):
        """comfi-examples' draw_table, for any size and height: a top and four legs."""
        (length, width), height = table["size"], table["height"]
        leg_height = height - TABLE_THICKNESS
        xs = (length / 2 - TABLE_INSET - TABLE_LEG / 2, -length / 2 + TABLE_INSET + TABLE_LEG / 2)
        ys = (width / 2 - TABLE_INSET - TABLE_LEG / 2, -width / 2 + TABLE_INSET + TABLE_LEG / 2)
        self.scene.add_frame("/room/table", show_axes=False, wxyz=wxyz(table["pose"][:3, :3]),
                             position=table["pose"][:3, 3])
        self.scene.add_box("/room/table/top", _rgb8(TABLE_TOP_RGBA),
                           (length, width, TABLE_THICKNESS),
                           position=(0.0, 0.0, height - TABLE_THICKNESS / 2))
        for i, (x, y) in enumerate((x, y) for x in xs for y in ys):
            self.scene.add_box(f"/room/table/leg_{i}", _rgb8(TABLE_LEG_RGBA),
                               (TABLE_LEG, TABLE_LEG, leg_height), position=(x, y, leg_height / 2))

    def _load_robot(self, base):
        import example_robot_data as erd
        panda = erd.load("panda")
        self.scene.add_frame("/room/robot", show_axes=False, wxyz=wxyz(base[:3, :3]),
                             position=base[:3, 3])
        self.robot = Body(self.scene, "/room/robot", panda.model, panda.visual_model)
        self._robot_q = pin.neutral(panda.model)
        self.robot.pose(self._robot_q)

    def show(self, frame):
        """Put the robot in its state at video ``frame``; it keeps its last state
        on frames without one."""
        joints = None if self.robot is None else self.assets.robot_joints.get(int(frame))
        if joints is not None:
            self._robot_q[:7] = joints
            self.robot.pose(self._robot_q)
