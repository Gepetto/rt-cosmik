"""A rig's calibration, as the per-frame chain uses it, loaded in one place.

:class:`Calibration` holds each camera's intrinsics and distortion, its pose
relative to the reference camera, and the reference camera's pose in the
world; :meth:`Calibration.load` reads them from a calibration folder in the
layout :mod:`rtcosmik.camera.cam_utils` reads and
:mod:`rtcosmik.calibration.files` writes.
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from rtcosmik.camera.cam_utils import anchor_first, load_camera_parameters, load_world_transformation


@dataclass(frozen=True)
class Calibration:
    """The camera calibration of one rig.

    Attributes:
        intrinsics: per-camera 3x3 K matrices, in reference order; only the
            front end uses them.
        projections: (C, 3, 4) ``[R | T]`` mapping the reference camera frame
            to each camera.
        world_R: (3, 3) rotation from the reference camera frame to the world.
        world_T: (3,) translation of the same transform.
        distortions: per-camera distortion coefficients, or None.
        cameras: the calibration ids of the cameras, in the order of the other
            fields (the reference camera first), or None.
    """
    intrinsics: Optional[list]
    projections: np.ndarray
    world_R: np.ndarray
    world_T: np.ndarray
    distortions: Optional[list] = None
    cameras: Optional[tuple] = None

    @property
    def num_cameras(self):
        return len(self.projections)

    def with_camera(self, camera_matrix, dist_coeffs, pose):
        """This calibration with one more camera, the last, at ``pose``: (3, 4),
        world to camera (m). ``dist_coeffs``: its distortion, or None."""
        pose = np.asarray(pose, dtype=float)
        world = np.c_[np.reshape(self.world_R, (3, 3)), np.ravel(self.world_T)]
        projection = pose @ np.vstack([world, [0.0, 0.0, 0.0, 1.0]])
        none = np.zeros(5)
        return Calibration(
            intrinsics=[*self.intrinsics, camera_matrix],
            projections=np.concatenate([self.projections, projection[None]]),
            world_R=self.world_R, world_T=self.world_T,
            distortions=[*(self.distortions if self.distortions is not None
                           else [none] * self.num_cameras),
                         none if dist_coeffs is None else dist_coeffs])

    @classmethod
    def load(cls, folder, cameras, require_world_pose=False):
        """The calibration of ``cameras`` (calibration ids) in ``folder``.

        The reference camera, the one every pose is relative to, is the first
        of ``cameras`` with a pose in the world: only its pose is read, a wand
        anchors a single camera, and one further down the list is moved to the
        front (:func:`~rtcosmik.camera.cam_utils.anchor_first`); ``cameras``
        then says the order used. Without a world pose for it, its own frame is
        the world, as the log warns: joint angles hold, positions are in that
        camera's frame.

        Raises:
            ValueError: no camera given.
            FileNotFoundError: a calibration file is missing; with
                ``require_world_pose``, the reference camera has no world pose.
        """
        cameras = anchor_first(folder, cameras)
        if not cameras:
            raise ValueError("no camera to load the calibration of")
        intrinsics, distortions, projections, _, _ = load_camera_parameters(folder, cameras)
        world_R, world_T = load_world_transformation(folder, cameras[0], required=require_world_pose)
        return cls(intrinsics=intrinsics, projections=projections, world_R=world_R, world_T=world_T,
                   distortions=distortions, cameras=tuple(cameras))
