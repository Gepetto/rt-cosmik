"""Where a camera a person wears is, image by image, from the wand's marker.

The marker (:mod:`rtcosmik.calibration.world_frame`) lies in the scene. The fixed
cameras, whose calibration is known, place it in the world (:func:`place_marker`);
each image of the worn camera that shows it then gives that camera's pose
(:class:`WornCamera`).
"""
from typing import NamedTuple, Optional

import cv2
import numpy as np

from rtcosmik.calibration.world_frame import marker_fits

#: Two tilts of the marker whose errors (rms, px) are this close cannot be told apart.
SAME_PX = 0.5
#: Tilts closer than this (deg) are one.
SAME_DEG = 1.0
#: The marker's corners are found to a fraction of a pixel: past this error (rms, px),
#: something else was taken for one, or hides it.
MAX_PX = 3.0
#: How long after a pose (s) it still tells two tilts apart. A head turns at some
#: 40 deg/s (95th percentile on COMFI), and the two tilts are often 30 deg apart.
RECENT = 0.2


class Marker(NamedTuple):
    """The marker where it lies: a point ``p`` of it is ``R @ p + t`` in the world
    (m); ``error_px`` is how far (rms) its corners are there from those seen."""
    R: np.ndarray
    t: np.ndarray
    error_px: float


class WornView(NamedTuple):
    """One image of the worn camera, for the hands
    (:class:`~rtcosmik.hands.stream.HandStream`): the image as it came, the
    camera's calibration (``dist_coeffs`` or None), and its ``pose`` then
    (:meth:`WornCamera.pose`), None when it is not known: the image is not used."""
    image: np.ndarray
    camera_matrix: np.ndarray
    dist_coeffs: Optional[np.ndarray]
    pose: Optional[np.ndarray]


def _turn(a, b):
    return np.degrees(np.linalg.norm(cv2.Rodrigues(a @ b.T)[0]))


def _rms(errors):
    return float(np.sqrt(np.mean(np.sum(np.square(errors), axis=-1))))


def _likely(fits):
    """The marker's poses, ``(R, t, error_px)``, that its corners allow, best first."""
    fits = sorted(((R, t, _rms(errors)) for errors, R, t in fits), key=lambda fit: fit[2])
    best = fits[0]
    if best[2] > MAX_PX:
        return []
    return [best] + [fit for fit in fits[1:]
                     if fit[2] < best[2] + SAME_PX and _turn(fit[0], best[0]) > SAME_DEG]


def place_marker(corners, calibration):
    """Where the marker lies in the world, from the fixed cameras that see it.

    Args:
        corners: per camera of ``calibration``, the marker's corners
            (:func:`~rtcosmik.calibration.world_frame.wand_corners`), or None.
            The marker does not move: give their mean over several images.
        calibration: the rig's :class:`~rtcosmik.calibration.Calibration`.

    Returns:
        The :class:`Marker`, or None when no camera sees it, or its tilt is not
        sure (seen by a single camera, or by cameras side by side).
    """
    views = []
    for c, found in enumerate(corners):
        if found is not None:
            P = np.asarray(calibration.projections[c], dtype=float)
            distortion = None if calibration.distortions is None else calibration.distortions[c]
            views.append((np.asarray(found, dtype=float).reshape(4, 2),
                          (calibration.intrinsics[c], distortion), (P[:, :3], P[:, 3])))
    likely = _likely(marker_fits(views)) if views else []
    if len(likely) != 1:
        return None
    (R, t, error_px), = likely
    world_R = np.asarray(calibration.world_R, dtype=float).reshape(3, 3)
    return Marker(world_R @ R, world_R @ t + np.ravel(calibration.world_T), error_px)


class WornCamera:
    """The pose of a camera that moves, from the marker it sees.

    A square seen alone has two likely tilts, mirrored; close by, its
    perspective tells them apart. Where it does not, the one nearer to the last
    pose is taken, if that is recent, and otherwise neither.

    Args:
        camera_matrix, dist_coeffs: its calibration (``dist_coeffs`` or None).
        fs: its frame rate.
    """

    def __init__(self, camera_matrix, dist_coeffs, fs):
        self._camera = (np.asarray(camera_matrix, dtype=float), dist_coeffs)
        self._fs = fs
        self._last = None
        self._since = np.inf

    def pose(self, corners, marker, advance=1):
        """The camera's pose in one image: (3, 4), world to camera (m), or None.

        Args:
            corners: the marker's corners in the image, or None when it is not seen.
            marker: the :class:`Marker`, or None when it is not placed.
            advance: the camera frames since the previous call.
        """
        self._since += advance
        if corners is None or marker is None:
            return None
        corners = np.asarray(corners, dtype=float).reshape(4, 2)
        likely = _likely(marker_fits([(corners, self._camera, (np.eye(3), np.zeros(3)))]))
        poses = [np.c_[R @ marker.R.T, t - R @ marker.R.T @ marker.t] for R, t, _ in likely]
        if len(poses) > 1:
            poses = ([min(poses, key=lambda pose: _turn(pose[:, :3], self._last[:, :3]))]
                     if self._since <= RECENT * self._fs else [])
        if not poses:
            return None
        self._last, self._since = poses[0], 0
        return poses[0]
