"""World frame from a wand: an ArUco marker on a stick, pointed at known positions."""
import glob

import cv2 as cv
import numpy as np

from rtcosmik.config_loader import settings


def wand_detector():
    """Detector of the wand's marker (ArUco 4x4), its corners located to a fraction of a pixel."""
    parameters = cv.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv.aruco.CORNER_REFINE_SUBPIX
    return cv.aruco.ArucoDetector(
        cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50), parameters)


def wand_corners(corners, ids):
    """The wand marker's corners among ArUco's detections (``detectMarkers``'s
    corners and ids), or None: the marker of id ``settings.wand_marker_id``, or
    with None the only marker detected. Another marker in view, a tag on a wall
    or a robot base, is never taken for the wand: of two or more markers
    without an id set, or two of the wand's id, none is."""
    if ids is None:
        return None
    ids = np.ravel(ids)
    found = (np.arange(len(ids)) if settings.wand_marker_id is None
             else np.flatnonzero(ids == settings.wand_marker_id))
    return corners[found[0]] if len(found) == 1 else None


def several_markers(ids):
    """The ids in view, ``"3, 7"``, when several markers are and
    ``settings.wand_marker_id`` is None, none of them taken for the wand; else None."""
    if ids is None or settings.wand_marker_id is not None or len(np.ravel(ids)) < 2:
        return None
    return ", ".join(str(i) for i in sorted(np.ravel(ids).tolist()))


def expected_marker():
    """``" (marker 20)"``, for a message that the wand is not seen; empty without an id set."""
    return "" if settings.wand_marker_id is None else f" (marker {settings.wand_marker_id})"


def marker_points():
    """The four corners of the wand's marker in its own frame (m), in ArUco's order."""
    half = settings.wand_marker_size / 2
    return np.array([[-half, half, 0], [half, half, 0],
                     [half, -half, 0], [-half, -half, 0]], dtype=np.float32)


def wand_pose_in_camera(marker_corners, camera_matrix, dist_coeffs):
    """``(tip, rvec, tvec)`` of the wand in camera coordinates from its marker's four corners, or None."""
    ok, rvec, tvec = cv.solvePnP(
        marker_points(), np.asarray(marker_corners, dtype=np.float32).reshape(-1, 2),
        camera_matrix, dist_coeffs, False, cv.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None
    rotation, _ = cv.Rodrigues(rvec)
    tip = tvec.reshape(3) + rotation @ np.asarray(settings.wand_tip_offset, dtype=float)
    return tip, rvec, tvec


#: The wand is still while its marker's corners move less than this (px) on
#: average between consecutive frames, in every camera that sees it. Its tip,
#: estimated from the marker, jumps by centimetres from frame to frame even
#: on a still wand: stillness is judged on the corners.
STILL_PX = 2.0
#: A position is saved once the wand has been held still this long (s).
HOLD = 2.0


class WandHold:
    """When the wand is held at a position long enough to save it.

    ``offer`` takes each set of frames read as the marker's corners in each
    camera, None where it is not seen, with the time, and says whether to save
    them: once the wand has been still for HOLD seconds, any movement
    restarting the countdown. After a save, the next position counts only once
    the wand has moved away by its marker's width in some camera's image, so
    that holding on does not save the same point again.
    """

    def __init__(self):
        self.previous = {}
        self.since = None  # when the wand became still
        self.saved = None  # {camera_id: (marker centre, marker side)} at the last save
        self.away = True

    def offer(self, corners, now):
        """Take one set of frames' marker corners, ``{camera_id: corners or None}``: whether to save it."""
        seen = {camera_id: np.asarray(found, dtype=float).reshape(4, 2)
                for camera_id, found in corners.items() if found is not None}
        if not self.away:
            self.away = any(
                np.linalg.norm(points.mean(axis=0) - self.saved[camera_id][0])
                >= self.saved[camera_id][1]
                for camera_id, points in seen.items() if camera_id in self.saved)
        still = bool(seen) and all(
            camera_id in self.previous
            and np.linalg.norm(points - self.previous[camera_id], axis=1).mean() < STILL_PX
            for camera_id, points in seen.items())
        self.previous = seen
        if not (still and self.away):
            self.since = None
            return False
        if self.since is None:
            self.since = now
        if now - self.since < HOLD:
            return False
        self.saved = {camera_id: (points.mean(axis=0),
                                  np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1).mean())
                      for camera_id, points in seen.items()}
        self.away, self.since = False, None
        return True

    def progress(self, now):
        """How much of the hold is over, from 0 to 1: the countdown for the window."""
        return 0.0 if self.since is None else min(1.0, (now - self.since) / HOLD)


def wand_corners_in_images(images_pattern, expected):
    """The corners of the wand's marker, one (4, 2) array (px) per image, in sorted order."""
    names = sorted(glob.glob(images_pattern))
    if len(names) != expected:
        raise ValueError(
            f"need exactly {expected} images to define this frame, found {len(names)}")
    detector = wand_detector()
    found = []
    for name in names:
        gray = cv.cvtColor(cv.imread(name, 1), cv.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detectMarkers(gray)
        several = several_markers(ids)
        if several:
            raise ValueError(f"markers {several} in {name}: set wand_marker_id to the wand's")
        wand = wand_corners(corners, ids)
        if wand is None:
            raise ValueError(f"wand not found{expected_marker()} in {name}")
        found.append(np.asarray(wand, dtype=float).reshape(4, 2))
    return found


def _fit_marker(views, R, t, iterations=30):
    """``(errors, R, t)``: the marker's pose that best explains every view of it at
    once, by Levenberg-Marquardt from the pose ``R``, ``t``.

    ``views`` are ``(corners, (camera_matrix, dist_coeffs), (R_i, T_i))``, with
    ``p_i = R_i p + T_i`` in the frame the pose is in. ``errors`` (px), of shape
    (views, 4, 2), run from the corners seen to those of the marker at that pose.
    """
    def errors_at(R, t):
        arms = marker_points() @ R.T
        errors, jacobian = [], []
        for corners, (camera_matrix, dist_coeffs), (R_i, T_i) in views:
            projected, by = cv.projectPoints(
                arms + t, cv.Rodrigues(R_i)[0], T_i, camera_matrix, dist_coeffs)
            errors.append(corners - projected.reshape(4, 2))
            by_point = by[:, 3:6] @ R_i
            # A small rotation w of the marker moves a corner by w x arm.
            jacobian.append(np.hstack([np.cross(np.repeat(arms, 2, axis=0), by_point), by_point]))
        return np.array(errors), np.vstack(jacobian)

    errors, jacobian = errors_at(R, t)
    damping = 1e-3
    for _ in range(iterations):
        normal = jacobian.T @ jacobian
        # Damped: from one camera facing the marker, its tilt is hardly seen.
        step = np.linalg.solve(normal + damping * np.diag(np.diag(normal)),
                               jacobian.T @ errors.ravel())
        moved = cv.Rodrigues(step[:3])[0] @ R, t + step[3:]
        new_errors, new_jacobian = errors_at(*moved)
        if np.sum(new_errors ** 2) < np.sum(errors ** 2):
            (R, t), errors, jacobian = moved, new_errors, new_jacobian
            damping /= 10
        else:
            damping *= 10
    return errors, R, t


def marker_fits(views, iterations=30):
    """The marker's poses that explain ``views`` of it, as :func:`_fit_marker` takes
    and gives them: one from each start.

    A square seen from afar has two likely poses, its tilt mirrored: both are
    tried, from each view.
    """
    fits = []
    for seen, (camera_matrix, dist_coeffs), (R_i, T_i) in views:
        _, rvecs, tvecs, _ = cv.solvePnPGeneric(
            marker_points(), seen, camera_matrix, dist_coeffs, flags=cv.SOLVEPNP_IPPE_SQUARE)
        fits += [_fit_marker(views, R_i.T @ cv.Rodrigues(rvec)[0],
                             R_i.T @ (tvec.reshape(3) - T_i), iterations)
                 for rvec, tvec in zip(rvecs, tvecs)]
    return fits


def wand_positions(corners, intrinsics, relative_poses):
    """The wand's tip at each pointed position, from all the cameras together.

    From one camera the marker's distance and tilt, so the tip, are uncertain
    by centimetres, mostly along the line of sight. Here each position is the
    one marker pose that best explains its corners in every camera: what is
    uncertain from one is seen from the side by another.

    Args:
        corners (dict): ``{camera_id: [corners]}``, the marker's corners at each
            position (:func:`wand_corners_in_images`).
        intrinsics (dict): ``{camera_id: (camera_matrix, dist_coeffs)}``.
        relative_poses (dict): ``{camera_id: (R, T)}`` with ``p_cam = R @ p_ref + T``.

    Returns:
        tuple: the (3,) positions in the reference camera's frame, and
        ``{camera_id: error}``, the rms distance (px) from the corners each
        camera saw to the fitted marker's.
    """
    relative = {c: (np.asarray(R, dtype=float).reshape(3, 3), np.asarray(T, dtype=float).reshape(3))
                for c, (R, T) in relative_poses.items()}
    positions, errors = [], []
    for at_position in zip(*corners.values()):
        views = [(seen, intrinsics[c], relative[c]) for c, seen in zip(corners, at_position)]
        error, R, t = min(marker_fits(views), key=lambda fit: np.sum(fit[0] ** 2))
        positions.append(R @ np.asarray(settings.wand_tip_offset, dtype=float) + t)
        errors.append(error)
    rms = np.sqrt(np.mean(np.sum(np.square(errors), axis=-1), axis=(0, 2)))
    return positions, dict(zip(corners, rms.tolist()))


def frame_from_directions(origin, x_direction, in_plane_direction):
    """Right-handed frame at ``origin``: x along the first direction, z normal to both.

    Returns ``(origin, R)``; the columns of ``R`` are the axes, in the frame the
    directions are given in.
    """
    x = np.asarray(x_direction, dtype=float)
    z = np.cross(x, np.asarray(in_plane_direction, dtype=float))
    y = np.cross(z, x)
    return np.asarray(origin, dtype=float), np.column_stack(
        [axis / np.linalg.norm(axis) for axis in (x, y, z)])


def ground_frame(points):
    """Frame from 3 pointed positions: the origin, a point along x, a point fixing the plane."""
    origin, along_x, in_plane = points
    return frame_from_directions(origin, along_x - origin, in_plane - origin)


def robot_frame(points):
    """Frame from 4 pointed positions: two pairs, each straddling an axis of the robot base.

    The origin is the middle of the first pair; x runs from the middle of the
    second pair towards the origin.
    """
    first_a, first_b, second_a, second_b = points
    origin = (first_a + first_b) / 2
    return frame_from_directions(origin, origin - (second_a + second_b) / 2, first_a - origin)


def off_square(points):
    """How far from square the 4 pointed positions of :func:`robot_frame` are (deg): the
    worst angle, less 90, between a pair's line and the line joining the two pairs' middles,
    which is x. 0 on a base pointed right; x turns with a point pointed wrong."""
    first_a, first_b, second_a, second_b = np.asarray(points, dtype=float)
    x = (first_a + first_b) / 2 - (second_a + second_b) / 2
    cosines = [abs(line @ x) / (np.linalg.norm(line) * np.linalg.norm(x))
               for line in (first_a - first_b, second_a - second_b)]
    return float(np.degrees(np.arcsin(min(max(cosines), 1.0))))


def invert_pose(R, T):
    """Given ``p_b = R @ p_a + T``, the ``(R, T)`` of ``p_a = R @ p_b + T``."""
    R = np.asarray(R, dtype=float).reshape(3, 3)
    T = np.asarray(T, dtype=float).reshape(3)
    return R.T, -R.T @ T
