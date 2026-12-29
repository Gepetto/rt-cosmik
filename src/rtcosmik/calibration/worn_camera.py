"""Where a camera a person wears is, image by image, from the wand's marker.

The marker (:mod:`rtcosmik.calibration.world_frame`) lies in the scene. The fixed
cameras, whose calibration is known, place it in the world (:func:`place_marker`);
each image of the worn camera that shows it then gives that camera's pose
(:class:`WornCamera`), and between them the scene around it does
(:class:`~rtcosmik.calibration.scene_tracker.SceneTracker`). :class:`WornTracker` does it
all through a run, from the images.
"""
import logging
import os
from collections import deque
from typing import NamedTuple, Optional

import cv2
import numpy as np

from rtcosmik.calibration.scene_tracker import SceneTracker
from rtcosmik.calibration.world_frame import (STILL_PX, expected_marker, marker_fits, wand_corners,
                                              wand_detector)
from rtcosmik.calibration.files import intrinsics_path, load_cam_params

LOGGER = logging.getLogger(__name__)

#: Two tilts of the marker whose errors (rms, px) are this close cannot be told apart.
SAME_PX = 0.5
#: Tilts closer than this (deg) are one.
SAME_DEG = 1.0
#: The marker's corners are found to a fraction of a pixel: past this error (rms, px),
#: something else was taken for one, or hides it.
MAX_PX = 3.0
#: In the worn camera's image, close by, they fit a square to 0.1 % of its side. Past this
#: share of it, and this error (rms, px), a hand covers one: the camera would be centimetres off.
MISFIT, MISFIT_PX = 0.006, 0.9
#: How long after a pose (s) it still tells two tilts apart. A head turns at some
#: 40 deg/s (95th percentile on COMFI), and the two tilts are often 30 deg apart.
RECENT = 0.2
#: The fit's iterations, one image at a time: converged in 3 on OakInk2's images.
FITTED = 8
#: The marker is placed from this many images of each fixed camera that sees it,
#: in a row, in which it is still.
PLACED_FROM = 10
#: Farther than this (px, the mean of its corners) from where it was placed, in
#: this many images in a row, the marker was moved.
MOVED_PX, MOVED_IMAGES = 4.0, 3
#: Not placed after this long (s), the marker is said to be missing.
MISSING = 5.0


class Marker(NamedTuple):
    """The marker where it lies: a point ``p`` of it is ``R @ p + t`` in the world
    (m); ``error_px`` is how far (rms) its corners are there from those seen."""
    R: np.ndarray
    t: np.ndarray
    error_px: float


class WornView(NamedTuple):
    """One image of the worn camera, for the hands
    (:class:`~rtcosmik.hands.stream.HandStream`): the image as it came, the
    camera's calibration (``dist_coeffs`` or None), and its ``pose`` then, (3, 4), world
    to camera (m), None when it is not known: the image is not used. ``by``: what it
    comes from, the "marker" or the "scene".
    ``scene``: the points it is followed by, (n, 3) in the world (m)."""
    image: np.ndarray
    camera_matrix: np.ndarray
    dist_coeffs: Optional[np.ndarray]
    pose: Optional[np.ndarray]
    by: Optional[str] = None
    scene: Optional[np.ndarray] = None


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
    pose is taken, if that is recent, and otherwise neither. Corners that make
    no square give none (:data:`MISFIT`): a hand covers one.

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
        likely = _likely(marker_fits([(corners, self._camera, (np.eye(3), np.zeros(3)))],
                                     iterations=FITTED))
        side = np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1).mean()
        if likely and likely[0][2] > max(MISFIT * side, MISFIT_PX):
            return None
        poses = [np.c_[R @ marker.R.T, t - R @ marker.R.T @ marker.t] for R, t, _ in likely]
        if len(poses) > 1:
            poses = ([min(poses, key=lambda pose: _turn(pose[:, :3], self._last[:, :3]))]
                     if self._since <= RECENT * self._fs else [])
        if not poses:
            return None
        self._last, self._since = poses[0], 0
        return poses[0]


def worn_calibration(folder, camera_id):
    """The worn camera's ``(camera_matrix, dist_coeffs)``, from the calibration
    ``folder``; FileNotFoundError when it has none."""
    path = intrinsics_path(folder, camera_id)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"the worn camera {camera_id} is not calibrated: no {path}. Show it the "
            f"checkerboard: ./rtcosmik calibrate cameras --cameras {camera_id} --no-pairs")
    return load_cam_params(path)


class WornTracker:
    """The worn camera followed through a run: the marker placed, watched, and seen, and
    the scene around it when it is not.

    Each :meth:`view` looks at the worn camera's image; then :meth:`rest` looks at one
    fixed camera's, in turn, and adds to the scene. The marker is placed once it has
    lain still in the fixed cameras that see it, and placed again when they see it
    elsewhere; hidden from them, it is taken to be where it was.

    Args:
        calibration: the fixed cameras' :class:`~rtcosmik.calibration.Calibration`.
        camera_matrix, dist_coeffs: the worn camera's.
        fs: the cameras' frame rate.
        logger: optional logger.
    """

    def __init__(self, calibration, camera_matrix, dist_coeffs, fs, logger=None):
        self.marker = None      # where it lies (Marker), None until placed
        self._calibration = calibration
        self._intrinsics = (camera_matrix, dist_coeffs)
        self._camera = WornCamera(camera_matrix, dist_coeffs, fs)
        self._fs = fs
        self._scene = None                                      # made for the first image's size
        self._lay = None                                        # the marker where it was last placed
        self._detector = wand_detector()
        self._logger = logger or LOGGER
        self._turn = -1                                         # the fixed camera looked at
        self._unwatched = False                                 # its image, kept for rest
        self._image = None
        self._seen = [deque(maxlen=PLACED_FROM) for _ in range(calibration.num_cameras)]
        self._looks = [0] * calibration.num_cameras             # since the marker was last sought
        self._placed_at = [None] * calibration.num_cameras      # its corners there (px)
        self._away = 0                                          # images in a row it was elsewhere in
        self._last = None                                       # its corners in the last worn image
        self._unsure = False                                    # said that its tilt is not sure
        self._wait_frames = MISSING * fs
        self._waited = self._glimpsed = 0       # frames it is not placed for, and since a fixed camera saw it
        self._missing = False                                   # said that it is not placed

    def view(self, images, worn_image, advance=1, hands=()):
        """The :class:`WornView` of one frame set.

        Args:
            images: the fixed cameras' images (BGR), in the calibration's order,
                None for one that gave none.
            worn_image: the worn camera's, or None when it gave none: so is the view.
            advance: the camera frames since the previous call.
            hands: the hands found in the last worn image, (21, 2) joints each (px): they
                are no scene.
        """
        self.rest()
        self._turn = (self._turn + 1) % len(images)
        image = images[self._turn]                              # the caller may write over it
        self._image, self._unwatched = None if image is None else image.copy(), True
        if worn_image is not None:
            if self._scene is None:
                self._scene = SceneTracker(*self._intrinsics, worn_image.shape[1::-1], self._fs)
            look = self._scene.look(worn_image, hands)
        self._last = None if worn_image is None else self._find(worn_image, self._last, small=True)
        if self.marker is None:
            self._miss(advance)
        pose = self._camera.pose(self._last, self.marker, advance)
        if worn_image is None:
            return None
        # A marker moved and not placed yet is no more where it was; its scene still is.
        self._lay = self.marker or self._lay
        by_marker = pose
        pose = self._scene.pose(look, by_marker, self._lay, advance)
        by = None if pose is None else "marker" if pose is by_marker else "scene"
        return WornView(worn_image, *self._intrinsics, pose, by, self._scene.points)

    def rest(self):
        """What the last :meth:`view` left, once nobody waits for it: the next one does it
        otherwise."""
        if not self._unwatched:
            return
        self._unwatched = False
        self._watch(self._turn, self._image)
        if self._scene is not None:
            self._scene.grow()

    def _watch(self, c, image):
        """Look for the marker in fixed camera ``c``'s image: place it, or see that it moved."""
        found = None if image is None else self._find(image, self._placed_at[c])
        self._looks[c] += 1
        if self.marker is not None:
            if found is None or self._placed_at[c] is None:
                return
            if np.linalg.norm(found - self._placed_at[c], axis=1).mean() < MOVED_PX:
                self._away = 0
                return
            self._away += 1
            if self._away < MOVED_IMAGES:
                return
            self._logger.info("[WORN] the marker was moved: placing it again")
            self.marker = None
            self._forget()
        seen = self._seen[c]
        if found is None or (seen and np.linalg.norm(found - seen[-1], axis=1).mean() > STILL_PX):
            seen.clear()
        if found is not None:
            seen.append(found)
            self._glimpsed = 0
        if min(self._looks) >= PLACED_FROM and c == len(self._seen) - 1:
            self._place()

    def _forget(self):
        self._away, self._unsure = 0, False
        self._waited, self._glimpsed, self._missing = 0, 0, False
        for c, seen in enumerate(self._seen):
            seen.clear()
            self._looks[c], self._placed_at[c] = 0, None

    def _miss(self, advance):
        """Say once that the marker is not placed after :data:`MISSING`, and why."""
        self._waited += advance
        self._glimpsed += advance
        if self._waited < self._wait_frames or self._missing or self._unsure:
            return
        self._missing = True
        if self._glimpsed < min(self._waited, self._wait_frames / 5):
            why = "a fixed camera sees it, but not still: let it lie, well lit"
        else:
            why = ("no fixed camera sees it whole, with its white border"
                   + ("" if self._last is None else " (the worn camera does)")
                   + ": move it into their view")
        self._logger.warning(f"[WORN] the marker{expected_marker()} is not placed, so the worn "
                             f"camera is not used: {why}")

    def _place(self):
        """Place the marker, once every fixed camera that sees it has seen it still."""
        if not any(self._seen) or any(0 < len(seen) < PLACED_FROM for seen in self._seen):
            return
        corners = [np.mean(seen, axis=0) if seen else None for seen in self._seen]
        self.marker = place_marker(corners, self._calibration)
        if self.marker is not None:
            self._placed_at = corners
            self._logger.info(
                f"[WORN] the marker is placed, seen by {sum(c is not None for c in corners)} fixed "
                f"camera(s), {self.marker.error_px:.1f} px off: leave it where it lies")
        elif not self._unsure:
            self._unsure = True
            self._logger.warning(
                f"[WORN] the marker{expected_marker()} is seen, but not surely enough to be "
                "placed: turn it a little, or bring it nearer to the fixed cameras")

    def _find(self, image, near=None, small=False):
        """The marker's corners in ``image``, (4, 2) px, or None. Looked for around
        ``near``, where it was, then in the whole image; ``small``, at half its
        size, its corners then found at full size: for a marker close by."""
        if near is not None:
            margin = max(40.0, 0.6 * np.ptp(near, axis=0).max())
            x, y = np.maximum(near.min(axis=0) - margin, 0).astype(int)
            right, bottom = (near.max(axis=0) + margin).astype(int)
            found = self._detect(cv2.cvtColor(image[y:bottom, x:right], cv2.COLOR_BGR2GRAY)
                                 if right > x and bottom > y else None)
            if found is not None:
                return found + [x, y]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if not small:
            return self._detect(gray)
        found = self._detect(cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
        if found is None:
            return None
        corners = (2 * found + 0.5).astype(np.float32).reshape(4, 1, 2)
        return cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)).reshape(4, 2).astype(float)

    def _detect(self, gray):
        if gray is None or not gray.size:
            return None
        corners, ids, _ = self._detector.detectMarkers(gray)
        found = wand_corners(corners, ids)
        return None if found is None else np.asarray(found, dtype=float).reshape(4, 2)
