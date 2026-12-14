"""COMFI's robot and a run's skeleton, for the distance from each hand to the robot's end effector.

The robot (a Franka Panda) is placed in the world from its base pose and its recorded
joint states (COMFI's ``robot/`` folder), matched to the videos' frames by their
timestamps. A run's skeleton is the human model scaled to the run's first frame of
estimated landmarks, posed by its joint angles; a hand's centre lies past the wrist, along the
forearm, at a fixed share of the subject's height.
"""
from pathlib import Path

import numpy as np

from rtcosmik_paper.landmarks import PARITY_DROPPED

#: The robot tasks of COMFI.
ROBOT_TASKS = ("RobotPolishing", "RobotWelding")
#: Hand length and ankle height, as shares of the subject's height.
HAND_LENGTH_H, ANKLE_HEIGHT_H = 0.108, 0.039
#: (segment, from joint, to joint): joint centres of the scaled model.
SEGMENTS = (
    ("pelvis_left", "root_joint", "left_hip_Z"),
    ("pelvis_right", "root_joint", "right_hip_Z"),
    ("left_thigh", "left_hip_Z", "left_knee_Z"),
    ("left_shank", "left_knee_Z", "left_ankle_Z"),
    ("right_thigh", "right_hip_Z", "right_knee_Z"),
    ("right_shank", "right_knee_Z", "right_ankle_Z"),
    ("lumbar", "middle_lumbar_Z", "middle_thoracic_Z"),
    ("thorax", "middle_thoracic_Z", "middle_cervical_Z"),
    ("left_clavicle", "left_clavicle_joint_X", "left_shoulder_Z"),
    ("right_clavicle", "right_clavicle_joint_X", "right_shoulder_Z"),
    ("left_upperarm", "left_shoulder_Z", "left_elbow_Z"),
    ("left_forearm", "left_elbow_Z", "left_wrist_Z"),
    ("right_upperarm", "right_shoulder_Z", "right_elbow_Z"),
    ("right_forearm", "right_elbow_Z", "right_wrist_Z"),
)
#: (segment, distal joint, proximal joint): extensions past a distal joint.
HANDS = (("left_hand", "left_wrist_X", "left_elbow_Z"),
         ("right_hand", "right_wrist_X", "right_elbow_Z"))
SEGMENT_NAMES = tuple(s[0] for s in SEGMENTS) + tuple(h[0] for h in HANDS) + ("head",)


class Robot:
    """The Panda in the world, for one participant's rig."""

    def __init__(self, participant, dataset):
        import example_robot_data as erd
        import yaml
        panda = erd.load("panda")
        self.model, self.geometry = panda.model, panda.collision_model
        self.data = self.model.createData()
        self.geometry_data = self.geometry.createData()
        pose = yaml.safe_load((Path(dataset) / "robot" / "robot_in_world" / participant
                               / "robot_base_pose.yaml").read_text())["world_T_robot"]
        self.world_T_robot = np.asarray(pose["matrix_4x4"], dtype=float)
        self.hand_frame = self.model.getFrameId("panda_hand")

    def place(self, joints):
        """World placements (R, t) of every collision object, and the hand frame's origin,
        for 7 joint positions."""
        import pinocchio as pin
        q = pin.neutral(self.model)
        q[:7] = joints
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateGeometryPlacements(self.model, self.data, self.geometry, self.geometry_data)
        pin.updateFramePlacement(self.model, self.data, self.hand_frame)
        R0, t0 = self.world_T_robot[:3, :3], self.world_T_robot[:3, 3]
        placements = [(R0 @ m.rotation, R0 @ m.translation + t0) for m in self.geometry_data.oMg]
        return placements, R0 @ self.data.oMf[self.hand_frame].translation + t0


def robot_frames(participant, task, dataset):
    """Video frame index -> 7 joint positions, from COMFI's aligned robot states."""
    import pandas as pd
    dataset = Path(dataset)
    path = dataset / "robot" / "aligned" / participant / f"{participant}_{task}.csv"
    if not path.exists():
        return {}
    robot = pd.read_csv(path)
    if robot.empty:
        return {}
    video = pd.read_csv(dataset / "videos" / participant / task / "camera_0_timestamps.csv")
    video_ns = pd.to_datetime(video["timestamp"], utc=True).astype("int64").to_numpy()
    robot_ns = pd.to_datetime(robot["_cam_time"], utc=True).astype("int64").to_numpy()
    index = np.clip(np.searchsorted(video_ns, robot_ns), 0, len(video_ns) - 1)
    exact = np.abs(video_ns[index] - robot_ns) < 1_000_000          # 1 ms
    joints = robot[[f"panda_joint{i}_position[rad]" for i in range(1, 8)]].to_numpy(float)
    return {int(video["frame_index"].iloc[i]): joints[k]
            for k, i in enumerate(index) if exact[k] and np.isfinite(joints[k]).all()}


class Skeleton:
    """A run's scaled human model, posed frame by frame into world segments.

    ``q``: the run's joint angles by video frame (``rtcosmik_paper.scoring.by_frame``).
    """

    def __init__(self, run_dir, height, weight, gender, q):
        import csv
        import example_robot_data as robex
        import pinocchio as pin
        from rtcosmik.human_model.model_utils import scale_human_model

        with open(Path(run_dir) / "markers.csv") as handle:
            reader = csv.reader(handle)
            header, first = next(reader), next(reader)
        # The landmarks the run estimated: not the stand-ins of the untracked ones
        # (rtcosmik_paper.landmarks), which the scaling would otherwise read.
        names = sorted({c[:-2] for c in header if c.endswith("_x")} - set(PARITY_DROPPED))
        first = {n: np.array([float(first[header.index(f"{n}_{a}")]) for a in "xyz"]) for n in names}
        model = robex.human.HumanLoader(height=height, weight=weight, gender=gender).robot.model
        self.model = scale_human_model(model, first, gender=gender, subject_height=height)
        self.data = self.model.createData()
        self.q = q
        self.ids = {name: self.model.getJointId(name) for name in self.model.names}

        # Extensions are fixed in their joint's frame; take them in the neutral pose.
        pin.forwardKinematics(self.model, self.data, pin.neutral(self.model))
        o = lambda j: self.data.oMi[self.ids[j]]
        self.hands = []
        for _, distal, proximal in HANDS:
            direction = o(distal).translation - o(proximal).translation
            direction /= np.linalg.norm(direction)
            self.hands.append((self.ids[distal], o(distal).rotation.T @ direction * HAND_LENGTH_H * height))
        ankle = 0.5 * (o("left_ankle_Z").translation[2] + o("right_ankle_Z").translation[2])
        cervical = o("middle_cervical_Y")
        head = height - (cervical.translation[2] - ankle + ANKLE_HEIGHT_H * height)
        self.head = (self.ids["middle_cervical_Y"], cervical.rotation.T @ np.array([0.0, 0.0, head]))

    def segments(self, row):
        """(n, 2, 3) world endpoints of every segment at one frame."""
        import pinocchio as pin
        pin.forwardKinematics(self.model, self.data, self.q[row])
        at = lambda j: self.data.oMi[self.ids[j]].translation
        out = [(at(a), at(b)) for _, a, b in SEGMENTS]
        for joint, local in self.hands + [self.head]:
            m = self.data.oMi[joint]
            out.append((m.translation, m.translation + m.rotation @ local))
        return np.asarray(out)
