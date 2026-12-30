"""Checkerboard calibration: intrinsics per camera, pose per camera pair."""
import glob

import cv2 as cv
import numpy as np

from rtcosmik.config_loader import settings

_CORNER_CRITERIA = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
_STEREO_CRITERIA = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 100, 0.0001)


def checkerboard_grid():
    """The board of the settings: ``((rows, columns), corners)``, corners (N, 3) in metres."""
    rows = settings.checkerboard_rows
    columns = settings.checkerboard_columns
    objp = np.zeros((rows * columns, 3), np.float32)
    objp[:, :2] = np.mgrid[0:rows, 0:columns].T.reshape(-1, 2)
    return (rows, columns), objp * settings.checkerboard_square_size


def read_image_folder(pattern):
    """The images matching a glob, in sorted order: shot n must have the same name in every camera."""
    return [cv.imread(name, 1) for name in sorted(glob.glob(pattern))]


def find_checkerboard(image, size, refine=True, fast=False):
    """The board's corners in one image, or None when it is not visible.

    ``fast`` gives up early on an image without the board, for live views: on
    a rendered 1280 x 720 image, 6 ms instead of 170 ms.
    """
    if image is None:
        return None
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    flags = cv.CALIB_CB_ADAPTIVE_THRESH | cv.CALIB_CB_NORMALIZE_IMAGE
    if fast:
        flags |= cv.CALIB_CB_FAST_CHECK
    found, corners = cv.findChessboardCorners(gray, size, None, flags)
    if not found:
        return None
    if refine:
        corners = cv.cornerSubPix(gray, corners, (11, 11), (-1, -1), _CORNER_CRITERIA)
    return corners.reshape(-1, 1, 2)       # OpenCV 5 gives (N, 2)


def board_bulge(board):
    """How far (m) a board's corners, as :func:`calibrate_intrinsics` finds them, spread off a plane."""
    return float(np.ptp(board[:, 2]))


def _board_deformations(objp):
    """How a board departs from its grid, (4, N, 3): bent along x, along y and twisted
    (1 at the edges), and its rows and columns not quite at a right angle."""
    centred = objp.astype(float) - (objp.min(axis=0) + objp.max(axis=0)) / 2
    x, y = centred[:, 0], centred[:, 1]
    u, v = x / x.max(), y / y.max()
    zero = np.zeros_like(x)
    return np.stack([np.column_stack([zero, zero, bend]) for bend in (u * u, v * v, u * v)]
                    + [np.column_stack([y, x, zero])])


def _refine_with_board(objp, imgpoints, mtx, dist, rvecs, tvecs, iterations=15):
    """``(rmse, matrix, distortion, board)``: a calibration solved again together with
    the board's deformations, by Gauss-Newton from the flat board's solution."""
    shapes = _board_deformations(objp)
    views, rows, first_pose = len(imgpoints), 2 * len(objp), 9 + len(shapes)
    camera = np.concatenate([[mtx[0, 0], mtx[1, 1], mtx[0, 2], mtx[1, 2]], dist.ravel()])
    poses = np.hstack([np.reshape(rvecs, (views, 3)), np.reshape(tvecs, (views, 3))])
    amounts = np.zeros(len(shapes))

    def solution():
        fx, fy, cx, cy = camera[:4]
        return (np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]]), camera[4:].copy(),
                objp + np.tensordot(amounts, shapes, axes=1))

    def errors(jacobian=None):
        mtx, dist, board = solution()
        error = np.empty(views * rows)
        for view, (pose, seen) in enumerate(zip(poses, imgpoints)):
            projected, by = cv.projectPoints(board, pose[:3], pose[3:], mtx, dist)
            at = slice(view * rows, (view + 1) * rows)
            error[at] = (seen - projected).ravel()
            if jacobian is None:
                continue
            # by's columns: rotation, translation, focal lengths, centre, distortion.
            jacobian[at, :9] = by[:, 6:15]
            jacobian[at, first_pose + 6 * view:first_pose + 6 * view + 6] = by[:, :6]
            R = cv.Rodrigues(pose[:3])[0]
            for index, shape in enumerate(shapes):
                moved = np.repeat(shape @ R.T, 2, axis=0)
                jacobian[at, 9 + index] = (by[:, 3:6] * moved).sum(axis=1)
        return error

    for _ in range(iterations):
        jacobian = np.zeros((views * rows, first_pose + 6 * views))
        error = errors(jacobian)
        scale = np.linalg.norm(jacobian, axis=0)
        step = np.linalg.lstsq(jacobian / scale, error, rcond=None)[0] / scale
        camera += step[:9]
        amounts += step[9:first_pose]
        poses += step[first_pose:].reshape(views, 6)
        if np.abs(step[:4]).max() < 1e-3:      # px
            break
    rmse = float(np.sqrt(2 * np.mean(errors() ** 2)))
    mtx, dist, board = solution()
    return rmse, mtx, dist.reshape(1, -1), board.astype(np.float32)


def calibrate_intrinsics(images_pattern, show=True):
    """One camera's ``(reprojection error in px, matrix, distortion, board)`` from its board images.

    ``board`` (N, 3) is where the corners really are, in metres, estimated with
    the camera: a large board is seldom flat, and taking a 4 mm bulge for flat
    moves the focal length by 3 % with a reprojection error that stays low.
    """
    images = read_image_folder(images_pattern)
    size, objp = checkerboard_grid()

    objpoints, imgpoints = [], []
    for frame in images:
        corners = find_checkerboard(frame, size)
        if corners is None:
            continue
        if show:
            cv.drawChessboardCorners(frame, size, corners, True)
            cv.imshow("img", frame)
            cv.waitKey(50)
        objpoints.append(objp)
        imgpoints.append(corners)
    if show:
        cv.destroyAllWindows()
    if not objpoints:
        raise ValueError(f"no checkerboard found in {images_pattern}")

    height, width = images[0].shape[:2]
    _, mtx, dist, rvecs, tvecs = cv.calibrateCamera(
        objpoints, imgpoints, (width, height), None, None)
    return _refine_with_board(objp, imgpoints, mtx, dist, rvecs, tvecs)


def corners_consistently_ordered(corners1, corners2):
    """Whether two detections run the same way along the board's diagonal."""
    diagonal1 = corners1[-1][0] - corners1[0][0]
    diagonal2 = corners2[-1][0] - corners2[0][0]
    cosine = np.dot(diagonal1, diagonal2) / (
        np.linalg.norm(diagonal1) * np.linalg.norm(diagonal2))
    return cosine > 0.9


def calibrate_stereo_pair(mtx1, dist1, mtx2, dist2, images_pattern_1, images_pattern_2,
                          show=True, board=None):
    """Pose of camera 2 relative to camera 1 from the shots both see, intrinsics held fixed.

    ``board``: where its corners are (:func:`calibrate_intrinsics`), None for the
    flat grid of the settings.

    Returns ``(rmse, R, T)`` in OpenCV's convention, ``p_2 = R @ p_1 + T``.
    """
    c1_images = read_image_folder(images_pattern_1)
    c2_images = read_image_folder(images_pattern_2)
    size, objp = checkerboard_grid()
    if board is not None:
        objp = board

    objpoints, imgpoints1, imgpoints2 = [], [], []
    for frame1, frame2 in zip(c1_images, c2_images):
        corners1 = find_checkerboard(frame1, size)
        corners2 = find_checkerboard(frame2, size)
        if corners1 is None or corners2 is None:
            continue
        if not corners_consistently_ordered(corners1, corners2):
            continue
        if show:
            cv.drawChessboardCorners(frame1, size, corners1, True)
            cv.imshow("img", frame1)
            cv.drawChessboardCorners(frame2, size, corners2, True)
            cv.imshow("img2", frame2)
            cv.waitKey(50)
        objpoints.append(objp)
        imgpoints1.append(corners1)
        imgpoints2.append(corners2)
    if show:
        cv.destroyAllWindows()
    if not objpoints:
        raise ValueError("no shot shows the checkerboard to both cameras")

    height, width = c1_images[0].shape[:2]
    rmse, _, _, _, _, R, T, _, _ = cv.stereoCalibrate(
        objpoints, imgpoints1, imgpoints2, mtx1, dist1, mtx2, dist2,
        (width, height), criteria=_STEREO_CRITERIA, flags=cv.CALIB_FIX_INTRINSIC)
    return rmse, R, T


def count_shared_checkerboard_views(images_pattern_1, images_pattern_2):
    """``(shared, total)``: how many shots show the board to both cameras."""
    images_1 = read_image_folder(images_pattern_1)
    images_2 = read_image_folder(images_pattern_2)
    size, _ = checkerboard_grid()
    shared = sum(1 for f1, f2 in zip(images_1, images_2)
                 if find_checkerboard(f1, size, refine=False) is not None
                 and find_checkerboard(f2, size, refine=False) is not None)
    return shared, min(len(images_1), len(images_2))


# --- the views to keep while the board moves in front of the cameras ---------
#
# A view's x, y, size and skew, the distance between two views and the goals for
# size and skew follow ROS's camera_calibration (image_pipeline, calibrator.py, BSD).

#: A view is new when its x, y, size and skew differ by more than this in all,
#: summed, from every view kept.
NEW_VIEW = 0.2
#: The coverage reached: the spread of x and of y, the largest size and skew.
#: ROS asks for 0.7 in x and y, which 59 views of a 0.9 m board in front of two
#: cameras did not reach (0.53 to 0.66). Stopping those views at 0.5 moved points
#: of the room by 12 mm (median) from where all of them put the points; at 0.4, 17 mm.
COVERAGE_GOALS = (0.5, 0.5, 0.4, 0.5)
#: A board with a corner closer to the image's edge (px) is not new: its outer
#: corners may be cut off or misplaced.
EDGE = 8
#: The board is still once its corners have moved less than STILL_PX on
#: average between consecutive frames, STILL_FRAMES times in a row. The
#: cameras are not synchronised: only a still board shows every camera the
#: same pose, without blur.
STILL_PX = 2.0
STILL_FRAMES = 3
#: Views a pair shares for its calibration to be enough; calibrate_cameras.py
#: solves a pair from fewer (its MIN_SHARED_VIEWS).
PAIR_VIEWS_GOAL = 15


def board_view(corners, size, image_size):
    """A detection's ``[x, y, size, skew]``, each between 0 and 1.

    x and y place the board's centre in the image shrunk by half the board;
    size is the square root of the share of the image the board covers; skew
    grows with the angle at its second outer corner away from a right angle,
    as the board tilts.
    """
    width, height = image_size
    points = corners.reshape(-1, 2).astype(float)
    per_row = size[0]
    up_left, up_right = points[0], points[per_row - 1]
    down_right, down_left = points[-1], points[-per_row]
    diagonal, other = down_right - up_left, down_left - up_right
    area = abs(diagonal[0] * other[1] - diagonal[1] * other[0]) / 2.0
    border = np.sqrt(area)
    x = np.clip((points[:, 0].mean() - border / 2) / (width - border), 0.0, 1.0)
    y = np.clip((points[:, 1].mean() - border / 2) / (height - border), 0.0, 1.0)
    along, down = up_left - up_right, down_right - up_right
    angle = np.arccos(np.clip(along @ down / (np.linalg.norm(along) * np.linalg.norm(down)),
                              -1.0, 1.0))
    skew = min(1.0, 2.0 * abs(np.pi / 2 - angle))
    return np.array([x, y, np.sqrt(area / (width * height)), skew])


def _is_new(view, kept):
    return all(np.abs(view - other).sum() > NEW_VIEW for other in kept)


class ShotSelector:
    """Which sets of frames to save while a checkerboard moves in front of the cameras.

    ``offer`` takes each set of frames read, one per camera, as the board's
    corners in each, None where it is not seen, and says whether to save it:
    when the board is still in every camera that sees it, and new to at least
    one camera, or to a pair whose two cameras both see it. A saved set counts
    for every camera that sees the board, and every pair that does, as the
    calibration will use it.
    """

    def __init__(self, image_sizes, pairs, size):
        """``image_sizes``: ``{camera_id: (width, height)}``; ``pairs``: the pairs to calibrate."""
        self.image_sizes, self.size = image_sizes, size
        self.views = {camera_id: [] for camera_id in image_sizes}
        self.shared = {tuple(pair): [] for pair in pairs}
        self.previous = dict.fromkeys(image_sizes)
        self.still_for = dict.fromkeys(image_sizes, 0)

    def still(self, camera_id):
        """Whether the board is held still in this camera."""
        return self.still_for[camera_id] >= STILL_FRAMES

    def offer(self, corners):
        """Take one set of frames' corners, ``{camera_id: corners or None}``: whether to save it."""
        for camera_id, found in corners.items():
            previous = self.previous[camera_id]
            moving = (found is None or previous is None
                      or np.linalg.norm((found - previous).reshape(-1, 2), axis=1).mean()
                      >= STILL_PX)
            self.still_for[camera_id] = 0 if moving else self.still_for[camera_id] + 1
            self.previous[camera_id] = found

        seen = [camera_id for camera_id, found in corners.items() if found is not None]
        if not seen or not all(self.still(camera_id) for camera_id in seen):
            return False
        views = {camera_id: board_view(corners[camera_id], self.size, self.image_sizes[camera_id])
                 for camera_id in seen if self._clear_of_the_edge(camera_id, corners[camera_id])}
        shared = {(a, b): (views[a], views[b]) for a, b in self.shared
                  if a in views and b in views}
        new = (any(_is_new(view, self.views[camera_id]) for camera_id, view in views.items())
               or any(self._new_to_pair(pair, view) for pair, view in shared.items()))
        if not new:
            return False
        for camera_id, view in views.items():
            self.views[camera_id].append(view)
        for pair, view in shared.items():
            self.shared[pair].append(view)
        return True

    def progress(self):
        """Each camera's ``[x, y, size, skew]`` coverage as shares of the goals, capped at 1,
        and the views each pair shares."""
        bars = {}
        for camera_id, views in self.views.items():
            if not views:
                bars[camera_id] = [0.0] * 4
                continue
            views = np.array(views)
            reached = np.r_[np.ptp(views[:, :2], axis=0), views[:, 2:].max(axis=0)]
            bars[camera_id] = [float(min(1.0, value / goal))
                               for value, goal in zip(reached, COVERAGE_GOALS)]
        return bars, {pair: len(views) for pair, views in self.shared.items()}

    def enough(self):
        """Whether every camera's coverage is full and every pair shares enough views."""
        bars, pairs = self.progress()
        return (all(value == 1.0 for values in bars.values() for value in values)
                and all(count >= PAIR_VIEWS_GOAL for count in pairs.values()))

    def _clear_of_the_edge(self, camera_id, corners):
        width, height = self.image_sizes[camera_id]
        points = corners.reshape(-1, 2)
        return bool(np.all(points >= EDGE) and np.all(points < [width - EDGE, height - EDGE]))

    def _new_to_pair(self, pair, view):
        # New when, against every shared view kept, one of the two cameras sees
        # the board as differently as a new view of its own.
        return all(max(np.abs(view[0] - kept[0]).sum(), np.abs(view[1] - kept[1]).sum()) > NEW_VIEW
                   for kept in self.shared[pair])
