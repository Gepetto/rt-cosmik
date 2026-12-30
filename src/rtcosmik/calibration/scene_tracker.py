"""Where a camera a person wears is, from the scene it sees, once the marker is out of view.

A single camera that moves tells its motion from fixed points, but neither the
metres nor the world's frame. The wand's marker
(:mod:`rtcosmik.calibration.worn_camera`) gives both: while it is seen, the points
around it are placed in the world, and :class:`SceneTracker` then follows the camera
on that map, adds to it, and corrects it each time the marker is seen again. It is a
SLAM by keyframes: corners (ORB) followed from image to image and matched to the map,
the map refined over the last keyframes (bundle adjustment). The person's hands and
arms are hidden from it, and what moves in the scene drops out of the map.

On OakInk2 (8 people seated, hands at work, 848 x 480 at 30 fps), the marker seen in
the first 3 s only, the camera is 0.8 deg and 7 mm off (median) more than 10 s after it.
"""
from concurrent.futures import Future, ThreadPoolExecutor
from typing import NamedTuple, Optional

import cv2
import numpy as np

from rtcosmik.calibration.world_frame import marker_points

#: The image is brought to this width (px), at which the pixels below are counted.
WIDTH = 848
#: How a head moves: its turn (deg/s) and its speed (m/s), one standard deviation. It
#: only counts when few points are seen.
TURN_RATE, SPEED = 36.0, 0.36
#: The corners looked for in an image.
CORNERS = 900
#: The marker's corners weigh this many points each: they alone tell the world's frame.
MARKER_WEIGHT = 50.0
#: The marker is not believed at once when it puts the camera this far (deg, m) from where
#: at least ``FEW`` points of the scene surely do, but once it has so this long (s): a corner
#: hidden, or the marker pushed, and one image would move the whole map.
DOUBT_TURN, DOUBT_MOVE, DOUBT = 2.0, 0.02, 0.25
#: A new point is first put on the marker's plane, the work surface, this sure of it (m)
#: up to ``AROUND`` it (m), and less and less farther, where the table may end and the
#: floor be seen; out of its reach (m along the ray), at ``FAR``, sure of nothing.
SURFACE, AROUND, REACH, FAR, FAR_SURE = 0.05, 0.2, (0.15, 1.6), 1.8, 0.8
#: A point agrees with a pose within this many standard deviations of where it lands.
AGREES = 3.0
#: No pose from fewer points than this, nor from points all along a line (px, their
#: spread across it), nor unsure of its turn by more than this (deg).
LEAST, SPREAD, UNSURE = 12, 15.0, 2.0
#: From fewer than this, a pose, but no change to the map.
FEW = 25
#: A keyframe is made when the camera has turned (deg) or moved (m) this much since the
#: last, or sees this share of its points no more, or after this long (s); no sooner (s).
NEW_TURN, NEW_MOVE, NEW_SHARE, NEW_AFTER, NEW_SOONEST = 4.0, 0.03, 0.6, 1.5, 0.12
#: The last keyframes are refined together with their points, and tied to the older ones
#: that share the most of these.
REFINED, TIED = 8, 6
#: The most keyframes kept: past it, of the older ones, the one nearest to another goes,
#: those that saw the marker last: they hold the map in the world.
KEYFRAMES = 40

_BITS = np.array([bin(byte).count("1") for byte in range(256)], np.int32)
_FINGERS = [(0, base) for base in (1, 5, 9, 13, 17)] + [
    (base + k, base + k + 1) for base in (1, 5, 9, 13, 17) for k in range(3)]
_PALM = [0, 1, 5, 9, 13, 17]


class _Keyframe(NamedTuple):
    """An image kept: the camera's pose, the map points seen (ids) and where (px), the
    marker's corners there and in the world or None, and the points it was located by."""
    pose: np.ndarray
    ids: np.ndarray
    pixels: np.ndarray
    marker: Optional[tuple]
    time: float
    matched: int


class _Look(NamedTuple):
    """An image being looked at: as worked on (``gray``), where it is not hidden, and its
    corners to come, ``(px, descriptors)``."""
    gray: np.ndarray
    free: np.ndarray
    corners: Future


class _Map:
    """The points, one row each of every array; ``live`` ones are used."""

    def __init__(self):
        self.at = np.zeros((0, 3))              # in the world (m)
        self.cov = np.zeros((0, 3, 3))
        self.first = np.zeros((0, 3))           # where it was first put, and how sure (information)
        self.first_info = np.zeros((0, 3, 3))
        self.descriptor = np.zeros((0, 32), np.uint8)
        self.live = np.zeros(0, bool)
        self.agreed = np.zeros(0)               # how often lately it was where expected, and was not
        self.missed = np.zeros(0)

    def add(self, **rows):
        first = len(self.at)
        for name, values in rows.items():
            setattr(self, name, np.concatenate([getattr(self, name), values]))
        return np.arange(first, len(self.at))

    def keep(self, kept):
        for name, values in vars(self).items():
            setattr(self, name, values[kept])


def _moved(pose, step):
    """``pose`` turned by ``step[:3]`` (rad) and moved by ``step[3:]`` (m), in the camera."""
    R = cv2.Rodrigues(step[:3])[0]
    return np.c_[R @ pose[:, :3], R @ pose[:, 3] + step[3:]]


def _step_between(pose, other):
    """The step from ``pose`` to ``other`` (:func:`_moved`)."""
    R = other[:, :3] @ pose[:, :3].T
    return np.r_[cv2.Rodrigues(R)[0].ravel(), other[:, 3] - R @ pose[:, 3]]


def _centre(pose):
    return -pose[:, :3].T @ pose[:, 3]


def _pixels(camera, K):
    z = np.where(np.abs(camera[:, 2]) < 1e-6, 1e-6, camera[:, 2])
    return np.stack([K[0, 0] * camera[:, 0] / z + K[0, 2], K[1, 1] * camera[:, 1] / z + K[1, 2]], 1)


def _slopes(camera, K):
    """How the pixels of points in the camera's frame change: with the point, (n, 2, 3),
    and with the camera's step, (n, 2, 6)."""
    x, y, z = camera.T
    z = np.where(np.abs(z) < 1e-3, 1e-3, z)
    point = np.zeros((len(camera), 2, 3))
    point[:, 0, 0], point[:, 0, 2] = K[0, 0] / z, -K[0, 0] * x / z ** 2
    point[:, 1, 1], point[:, 1, 2] = K[1, 1] / z, -K[1, 1] * y / z ** 2
    cross = np.zeros((len(camera), 3, 3))
    cross[:, 0, 1], cross[:, 0, 2], cross[:, 1, 2] = z, -y, x
    cross -= np.swapaxes(cross, 1, 2)
    return point, np.concatenate([point @ cross, point], axis=2)


def _fit(pose, points, pixels, variance, K, before=None):
    """The camera's pose from points of the world and their pixels (robust Gauss-Newton).

    Args:
        pose: where to start.
        variance: (n, 2, 2) of each pixel (px2).
        before: ``(pose, information)`` known otherwise, (6, 6), or None.

    Returns:
        ``(pose, agrees, information)``: which points agree with it, and what they
        alone tell of it; None when it diverges.
    """
    L = np.linalg.inv(variance)                 # W with W'W = L
    W = np.zeros_like(L)
    W[:, 0, 0] = np.sqrt(L[:, 0, 0])
    W[:, 0, 1] = L[:, 0, 1] / W[:, 0, 0]
    W[:, 1, 1] = np.sqrt(np.maximum(L[:, 1, 1] - W[:, 0, 1] ** 2, 1e-12))

    def errors(pose):
        camera = points @ pose[:, :3].T + pose[:, 3]
        off = np.einsum("nij,nj->ni", W, pixels - _pixels(camera, K))
        return camera, off, np.sqrt((off * off).sum(axis=1))

    for iteration in range(10):
        camera, off, size = errors(pose)
        cut = AGREES * max(1.0, 4.0 * 0.5 ** iteration)
        weight = np.where((size < cut) & (camera[:, 2] > 0.05), (1 - (size / cut) ** 2) ** 2, 0.0)
        J = (W @ _slopes(camera, K)[1]).reshape(-1, 6)
        weighted = J * np.repeat(weight, 2)[:, None]
        information = weighted.T @ J
        H, g = information + 1e-6 * np.eye(6), weighted.T @ off.ravel()
        if before is not None:
            H, g = H + before[1], g + before[1] @ _step_between(pose, before[0])
        step = np.linalg.solve(H, g)
        if not np.linalg.norm(step) < 1.0:
            return None
        pose = _moved(pose, step)
        if iteration > 4 and np.linalg.norm(step) < 1e-6:
            break
    camera, _, size = errors(pose)
    return pose, (size < AGREES) & (camera[:, 2] > 0.05), information


class _Refining(NamedTuple):
    """What a bundle adjustment works on, copied from the map: the points ``ids`` (where
    they are, where they were first put and how sure), the poses of the keyframes, the
    first ``free`` of them to refine, what these saw (keyframe, point, px), their markers."""
    ids: np.ndarray
    at: np.ndarray
    first: np.ndarray
    first_info: np.ndarray
    poses: np.ndarray
    free: int
    seen: tuple
    markers: list


def _sums(values, starts, rows, count):
    """The sums of runs of ``values``, one run per row of ``rows``, into (count, ...)."""
    total = np.zeros((count,) + values.shape[1:])
    if len(values):
        total[rows] = np.add.reduceat(values, starts, axis=0)
    return total


def _refine(work, K, iterations=5):
    """Bundle adjustment: ``(poses, points, their covariances, wrong)`` of a
    :class:`_Refining`, ``wrong`` marking the points that do not hold together.

    Reads and changes nothing else: it can run beside the tracking."""
    order = np.lexsort((work.seen[0], work.seen[1]))
    frame, point, pixels = (values[order] for values in work.seen)
    poses, at, free, n = work.poses.copy(), work.at.copy(), work.free, len(work.at)
    starts = np.flatnonzero(np.r_[True, point[1:] != point[:-1]])
    rows = point[starts]
    own = [np.flatnonzero(frame == k) for k in range(free)]
    # Without the marker nor older keyframes, the first pose holds the frame.
    anchored = len(poses) > free or any(marker is not None for marker in work.markers)
    for iteration in range(iterations):
        R, t = poses[frame, :, :3], poses[frame, :, 3]
        camera = np.einsum("nij,nj->ni", R, at[point]) + t
        camera[:, 2] = np.maximum(camera[:, 2], 0.05)
        off = pixels - _pixels(camera, K)
        size = np.linalg.norm(off, axis=1)
        root = 1 / (1 + (size / 2.0) ** 2) if iteration else 1 / np.sqrt(1 + (size / 6.0) ** 2)
        Jp, Jc = _slopes(camera, K)
        Jp, Jc, off = (Jp @ R) * root[:, None, None], Jc * root[:, None, None], off * root[:, None]
        Hpp = (_sums(np.swapaxes(Jp, 1, 2) @ Jp, starts, rows, n)
               + work.first_info + np.eye(3))
        gp = (_sums(np.einsum("nij,ni->nj", Jp, off), starts, rows, n)
              + np.einsum("nij,nj->ni", work.first_info, work.first - at))
        inverse = np.linalg.inv(Hpp)
        cross = np.zeros((free, n, 6, 3))
        S, g = np.zeros((free, 6, free, 6)), np.zeros((free, 6))
        for k, mine in enumerate(own):
            A = Jc[mine].reshape(-1, 6)
            S[k, :, k] += A.T @ A
            g[k] += A.T @ off[mine].ravel()
            cross[k, point[mine]] = np.swapaxes(Jc[mine], 1, 2) @ Jp[mine]
            if work.markers[k] is not None:
                corners, world = work.markers[k]
                there = world @ poses[k, :, :3].T + poses[k, :, 3]
                A = _slopes(there, K)[1].reshape(-1, 6)
                S[k, :, k] += MARKER_WEIGHT * A.T @ A
                g[k] += MARKER_WEIGHT * A.T @ (corners - _pixels(there, K)).ravel()
        if not anchored:
            S[0, :, 0] += 1e9 * np.eye(6)
        through = cross @ inverse               # the points eliminated: only poses are left
        g -= np.einsum("kpac,pc->ka", through, gp)
        flat = np.swapaxes(cross, 1, 2).reshape(free * 6, n * 3)
        S = (S.reshape(free * 6, free * 6)
             - np.swapaxes(through, 1, 2).reshape(free * 6, n * 3) @ flat.T)
        steps = np.linalg.solve(S + 1e-3 * np.eye(len(S)), g.ravel())
        moves = np.einsum("pij,pj->pi", inverse, gp - (steps @ flat).reshape(n, 3))
        at += moves * np.minimum(1, 0.1 / np.maximum(np.linalg.norm(moves, axis=1), 1e-9))[:, None]
        for k, step in enumerate(steps.reshape(free, 6)):
            poses[k] = _moved(poses[k], step)
    wrong = np.bincount(point, size > 4, n)
    return poses, at, inverse, (wrong >= 2) & (wrong > 0.5 * np.bincount(point, minlength=n))


class SceneTracker:
    """The pose of a camera that moves, from the scene, in the marker's frame and scale.

    For each image, :meth:`look` at it, then ask for the :meth:`pose`: the marker can be
    sought between the two, while the corners are. Then :meth:`grow` the map, once
    nobody waits for the pose.

    Args:
        camera_matrix, dist_coeffs: its calibration (``dist_coeffs`` or None).
        image_size: (width, height) of its images.
        fs: its frame rate.
    """

    def __init__(self, camera_matrix, dist_coeffs, image_size, fs):
        width, height = image_size
        scale = min(1.0, WIDTH / width)
        self._lens = (np.asarray(camera_matrix, dtype=float), dist_coeffs)
        self._size = (round(width * scale), round(height * scale))
        self._K = self._lens[0].copy()          # of the image worked on: no lens, smaller
        self._K[:2] *= scale
        self._K[:2, 2] += (scale - 1) / 2
        self._straighten = cv2.initUndistortRectifyMap(
            self._lens[0], dist_coeffs, None, self._K, self._size, cv2.CV_16SC2)
        self._fs = fs
        self._orb = cv2.ORB_create(CORNERS, 1.2, 4, edgeThreshold=12, patchSize=25, fastThreshold=6)
        self._seeker = ThreadPoolExecutor(1)    # seeks the corners
        self._map = _Map()
        self._keyframes = []
        self._pose = None                       # the last image's, None when lost
        self._gray = None
        self._tracks = np.zeros(0, int), np.zeros((0, 2), np.float32)   # its points (ids, px)
        self._time = 0.0
        self._agreeing = 0                      # points that agree with the last pose
        self._new = None                        # what the last image adds to the map (grow)
        self._doubted = 0.0                     # how long the marker has not agreed with them (s)

    @property
    def points(self):
        """The map: the points of the scene, (n, 3) in the world (m)."""
        return self._map.at[self._map.live]

    @property
    def keyframes(self):
        """How many images the map is made from."""
        return len(self._keyframes)

    def look(self, image, hands=()):
        """Start on an image, for :meth:`pose`: its corners are sought meanwhile.

        Args:
            image: as it came (BGR).
            hands: the person's hands in it, or in the image before: (21, 2) joints
                each (px), in the estimator's order.
        """
        gray = cv2.remap(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), *self._straighten, cv2.INTER_LINEAR)
        free = cv2.erode(255 - self.hidden(hands), np.ones((5, 5), np.uint8))
        return _Look(gray, free, self._seeker.submit(self._corners, gray, free))

    def _corners(self, gray, free):
        found, descriptors = self._orb.detectAndCompute(gray, free)
        return np.array([corner.pt for corner in found], np.float32).reshape(-1, 2), descriptors

    def pose(self, look, marker_pose=None, marker=None, advance=1):
        """The camera's pose in one image: (3, 4), world to camera (m), or None when it
        is lost, until it finds the map again or the marker is seen. While the marker is
        seen, and believed (:data:`DOUBT`), it is ``marker_pose`` itself, nearer to the
        truth than with the scene (OakInk2: 0.1 deg off for 0.4).

        Args:
            look: the image, as :meth:`look` gave it.
            marker_pose: the pose the marker gives, or None when it is not seen.
            marker: the :class:`~rtcosmik.calibration.worn_camera.Marker`, None until
                it is placed: there is then no pose.
            advance: the camera frames since the previous call.
        """
        self.grow()
        gray, free, corners_found = look
        elapsed = advance / self._fs
        self._time += elapsed
        if marker is None or (marker_pose is None and not self._keyframes):
            return None
        world = marker_points() @ marker.R.T + marker.t
        corners = None
        if marker_pose is not None:
            corners = _pixels(world @ marker_pose[:, :3].T + marker_pose[:, 3], self._K), world
        followed = self._follow(gray, free)
        if corners is not None and self._doubts(marker_pose, self._expect(followed), elapsed):
            marker_pose = corners = None
        before = expected = None
        if corners is None and self._pose is not None:
            before = self._pose, np.diag(np.repeat(
                [(np.radians(TURN_RATE) * elapsed) ** -2, (SPEED * elapsed) ** -2], 3))
            expected = self._expect(followed, before)[0]
        found, descriptors = corners_found.result()
        located = self._locate(found, descriptors, followed, marker_pose, corners, expected, before)
        self._gray = gray
        if located is None:
            self._pose, self._tracks = None, (np.zeros(0, int), np.zeros((0, 2), np.float32))
            return None
        self._pose, ids, pixels, agrees, looked = located
        self._agreeing = int(agrees.sum())
        self._judge(ids, agrees, looked, free, corners is not None)
        ids, pixels = ids[agrees], pixels[agrees]
        self._tracks = ids, pixels.astype(np.float32)
        if self._is_new() and (self._agreeing >= FEW or corners is not None):
            self._new = ids, pixels, found, descriptors, corners, marker
        return self._pose if marker_pose is None else marker_pose

    def grow(self):
        """Add the last image to the map, if it showed enough that is new, and refine it:
        up to three times as long as a pose, and one waits. The next :meth:`pose` does it
        otherwise."""
        if self._new is None:
            return
        new, self._new = self._new, None
        self._add_keyframe(*new)
        work = self._to_refine()
        if len(work.ids):
            self._apply(work, _refine(work, self._K))

    def hidden(self, hands):
        """Where the ``hands`` and their arms are in the image worked on: nonzero there.
        The arm goes from the wrist, away from the hand, to the edge of the image."""
        mask = np.zeros(self._size[::-1], np.uint8)
        for joints in hands:
            joints = cv2.undistortPoints(np.asarray(joints, dtype=float).reshape(-1, 1, 2),
                                         *self._lens, P=self._K)[:, 0]
            along = joints[0] - joints[9]       # the middle finger's knuckle to the wrist
            palm = max(np.linalg.norm(along), 1e-6)
            if not np.isfinite(joints).all() or np.abs(joints).max() > 1e4:
                continue

            def line(a, b, width):
                a, b = (tuple(int(v) for v in np.clip(end, -3000, 3000)) for end in (a, b))
                cv2.line(mask, a, b, 255, max(3, int(width * palm)))

            outline = cv2.convexHull(joints[_PALM].astype(np.int32))
            cv2.fillConvexPoly(mask, outline, 255)
            cv2.polylines(mask, [outline], True, 255, max(3, int(0.35 * palm)))
            for a, b in _FINGERS:
                line(joints[a], joints[b], 0.32)
            for k in range(12):                 # wider and wider: the sleeve
                line(joints[0] + 0.6 * k * along, joints[0] + 0.6 * (k + 1) * along, 1.0 + 0.12 * k)
        return mask

    def _follow(self, gray, free):
        """The last image's points followed into this one: (ids, px)."""
        ids, before = self._tracks
        if self._gray is None or len(ids) < 6:
            return np.zeros(0, int), np.zeros((0, 2))
        look = dict(winSize=(17, 17), maxLevel=3)
        now, ok, _ = cv2.calcOpticalFlowPyrLK(self._gray, gray, before[:, None], None, **look)
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(gray, self._gray, now, None, **look)
        now = now[:, 0]
        kept = ((ok[:, 0] > 0) & (ok_back[:, 0] > 0) & self._map.live[ids]
                & (np.linalg.norm(back[:, 0] - before, axis=1) < 1)
                & (now >= 2).all(axis=1) & (now < np.subtract(self._size, 2)).all(axis=1))
        kept[kept] = free[tuple(now[kept].astype(int).T[::-1])] > 0
        return ids[kept], now[kept].astype(float)

    def _expect(self, followed, before=None):
        """The pose the points ``followed`` from the last image give, the last one when they
        do not (None when it was lost), and whether enough of them agree to be sure of it.
        ``before``: :func:`_fit`'s."""
        ids, pixels = followed
        if self._pose is not None and len(ids) >= 8:
            fit = _fit(self._pose, self._map.at[ids], pixels, self._variance(ids, self._pose),
                       self._K, before)
            if fit is not None and fit[1].sum() >= 8:
                pose, agrees, information = fit
                return pose, agrees.sum() >= FEW and self._sure(pixels[agrees], information)
        return self._pose, False

    def _doubts(self, marker_pose, expected, elapsed):
        """Whether the marker is not to be believed in this image (:data:`DOUBT`)."""
        pose, sure = expected
        if (not sure
                or (np.degrees(np.linalg.norm(_step_between(pose, marker_pose)[:3])) < DOUBT_TURN
                    and np.linalg.norm(_centre(pose) - _centre(marker_pose)) < DOUBT_MOVE)):
            self._doubted = 0.0
            return False
        self._doubted += elapsed
        return self._doubted < DOUBT

    def _locate(self, found, descriptors, followed, marker_pose, corners, expected, before):
        """``(pose, ids, pixels, agrees, looked)``: the pose, the map's points matched and
        where, which of them agree, and those that were looked for; or None. It starts from
        the marker's pose, or the one ``expected``."""
        pose = expected if marker_pose is None else marker_pose
        if pose is None:
            pose = self._found_again(found, descriptors)
        if pose is None:
            return None
        nothing = marker_pose, np.zeros(0, int), np.zeros((0, 2)), np.zeros(0, bool), np.zeros(0, int)
        if not self._map.live.any():
            return nothing if marker_pose is not None else None
        near = self._near(pose, found, descriptors, 25)
        looked = near[0]
        for radius in (25, 10):                 # px
            ids, at = self._match(pose, found, near, radius)
            others = ~np.isin(followed[0], ids)
            ids = np.r_[ids, followed[0][others]]
            pixels = np.concatenate([found[at], followed[1][others]]).astype(float)
            points, seen, variance = self._map.at[ids], pixels, self._variance(ids, pose)
            if corners is not None:
                points, seen = np.concatenate([points, corners[1]]), np.concatenate([seen, corners[0]])
                variance = np.concatenate([variance, np.repeat(np.eye(2)[None] / MARKER_WEIGHT, 4, 0)])
            fit = _fit(pose, points, seen, variance, self._K, before) if len(points) else None
            if fit is None:
                return nothing if marker_pose is not None else None
            pose, agrees, information = fit
        agrees = agrees[:len(ids)]
        if marker_pose is None and not self._sure(pixels[agrees], information):
            return None
        return pose, ids, pixels, agrees, looked

    @staticmethod
    def _sure(pixels, information):
        """Whether the points that agree, at ``pixels``, are enough to tell the pose."""
        if len(pixels) < LEAST or np.linalg.eigvalsh(np.cov(pixels.T))[0] < SPREAD ** 2:
            return False
        turn = np.diag(np.linalg.inv(information + 1e-9 * np.eye(6)))[:3]
        return np.degrees(np.sqrt(turn.max())) < UNSURE

    def _variance(self, ids, pose):
        """How far (px2) a point may be from where it lands: a pixel, and its own doubt."""
        camera = self._map.at[ids] @ pose[:, :3].T + pose[:, 3]
        J = _slopes(camera, self._K)[0] @ pose[:, :3]
        return J @ self._map.cov[ids] @ np.swapaxes(J, 1, 2) + np.eye(2)

    def _in_image(self, ids, pose):
        """Those of the points ``ids`` in the image at ``pose``, and where (px)."""
        camera = self._map.at[ids] @ pose[:, :3].T + pose[:, 3]
        pixels = _pixels(camera, self._K)
        there = (camera[:, 2] > 0.05) & (pixels >= 0).all(axis=1) & (pixels < self._size).all(axis=1)
        return ids[there], pixels[there]

    def _near(self, pose, found, descriptors, radius):
        """The map's points in the image at ``pose``, and the corners ``found`` within
        ``radius`` (px) of each: ``(ids looked for, point, corner, bits apart)``, the last
        three one per pair."""
        looked, pixels = self._in_image(np.flatnonzero(self._map.live), pose)
        point, corner = np.nonzero((pixels[:, :1] - found[None, :, 0]) ** 2
                                   + (pixels[:, 1:] - found[None, :, 1]) ** 2 < radius ** 2)
        if not len(point):
            return looked, point, corner, point
        return looked, point, corner, _BITS[
            self._map.descriptor[looked[point]] ^ descriptors[corner]].sum(axis=1)

    def _match(self, pose, found, near, radius):
        """The map's points among the corners ``found``: of the pairs ``near``
        (:meth:`_near`), those within ``radius`` (px) at ``pose``: ``(ids, corners)``."""
        looked, point, corner, apart = near
        camera = self._map.at[looked] @ pose[:, :3].T + pose[:, 3]
        there = ((_pixels(camera, self._K)[point] - found[corner]) ** 2).sum(axis=1) < radius ** 2
        point, corner, apart = point[there], corner[there], apart[there]
        if not len(point):
            return point, corner
        order = np.lexsort((apart, point))
        point, corner, apart = point[order], corner[order], apart[order]
        first = np.r_[True, point[1:] != point[:-1]]
        starts, run = np.flatnonzero(first), np.cumsum(first) - 1
        # The next best, elsewhere: ORB finds a corner at several scales.
        same = ((found[corner] - found[corner[starts]][run]) ** 2).sum(axis=1) < 9
        second = np.minimum.reduceat(np.where(same, 999, apart), starts)
        point, corner_of, best = point[starts], corner[starts], apart[starts]
        nearest = np.full(len(found), 999)
        np.minimum.at(nearest, corner, apart)
        good = (best < 60) & (best < 0.85 * second) & (nearest[corner_of] == best)
        return looked[point[good]], corner_of[good]

    def _found_again(self, found, descriptors):
        """A first pose from the map alone, the camera being lost; or None."""
        live = np.flatnonzero(self._map.live)
        if len(live) < 20 or len(found) < 20:
            return None
        pairs = [pair for pair in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(
            self._map.descriptor[live], descriptors, 2) if pair[0].distance < 0.8 * pair[1].distance]
        if len(pairs) < 15:
            return None
        points = self._map.at[live[[pair[0].queryIdx for pair in pairs]]]
        pixels = found[[pair[0].trainIdx for pair in pairs]].astype(float)
        ok, turn, t, agree = cv2.solvePnPRansac(
            points, pixels, self._K, None, iterationsCount=200, reprojectionError=4.0,
            confidence=0.999, flags=cv2.SOLVEPNP_AP3P)
        if not ok or agree is None or len(agree) < 15:
            return None
        return np.c_[cv2.Rodrigues(turn)[0], t]

    def _judge(self, ids, agrees, looked, free, anchored):
        """Drop from the map the points that are no more where they were."""
        points = self._map
        points.agreed *= 0.97
        points.missed *= 0.97
        points.agreed[ids[agrees]] += 1
        points.missed[ids[~agrees]] += 1
        looked, pixels = self._in_image(looked, self._pose)
        open_ = free[tuple(pixels.astype(int).T[::-1])] > 0
        points.missed[np.setdiff1d(looked[open_], ids[agrees])] += 0.35
        if self._agreeing >= FEW or anchored:
            points.live &= ~((points.missed > 4) & (points.missed > 2 * points.agreed))

    def _is_new(self):
        """Whether the last image shows enough that is new to be a keyframe."""
        if not self._keyframes:
            return True
        last = self._keyframes[-1]
        since = self._time - last.time
        if since < NEW_SOONEST:
            return False
        turn = np.degrees(np.linalg.norm(_step_between(last.pose, self._pose)[:3]))
        return (turn > NEW_TURN or since > NEW_AFTER or self._agreeing < NEW_SHARE * last.matched
                or np.linalg.norm(_centre(self._pose) - _centre(last.pose)) > NEW_MOVE)

    def _add_keyframe(self, ids, pixels, found, descriptors, corners, marker):
        """Keep the last image, and put its corners that are not in the map in it."""
        new = self._spread(found, pixels)
        rays = np.c_[(found[new] - self._K[:2, 2]) / np.diag(self._K)[:2],
                     np.ones(len(new))] @ self._pose[:, :3]
        length = np.linalg.norm(rays, axis=1)
        eye, up = _centre(self._pose), marker.R[:, 2]
        slope = rays @ up
        depth = (marker.t - eye) @ up / np.where(np.abs(slope) < 1e-6, 1e-6, slope)
        far = ~((depth > REACH[0]) & (depth < REACH[1]))
        depth = np.where(far, FAR, depth)
        away = np.linalg.norm(eye + rays * depth[:, None] - marker.t, axis=1)
        surface = np.minimum(SURFACE * np.maximum(away / AROUND, 1) ** 2, FAR_SURE)
        sure = np.where(far, FAR_SURE, surface / np.maximum(np.abs(slope) / length, 0.25))
        rays = rays / length[:, None]
        along = rays[:, :, None] * rays[:, None]
        at, fresh = eye + rays * (depth * length)[:, None], np.zeros(len(new))
        added = self._map.add(
            at=at, first=at, first_info=along / (sure ** 2)[:, None, None],
            cov=(along * (sure ** 2)[:, None, None]
                 + np.eye(3) * ((depth / self._K[0, 0]) ** 2)[:, None, None]),
            descriptor=descriptors[new] if len(new) else np.zeros((0, 32), np.uint8),
            live=fresh == 0, agreed=fresh + 1, missed=fresh)
        ids, seen = np.r_[ids, added], np.concatenate([pixels, found[new]]).astype(float)
        self._tracks = ids, seen.astype(np.float32)
        self._keyframes.append(_Keyframe(self._pose, ids, seen, corners, self._time,
                                         max(self._agreeing, 1)))

    @staticmethod
    def _spread(found, pixels):
        """The corners ``found`` to add to those already known at ``pixels``: 6 px apart,
        at most 4 in a cell of 40 px."""
        taken = [tuple(pixel) for pixel in pixels]
        cells = {}
        for x, y in taken:
            cells.setdefault((x // 40, y // 40), []).append((x, y))
        apart = (np.ones(len(found), bool) if not len(pixels) else
                 ((found[:, None] - pixels[None]) ** 2).sum(axis=2).min(axis=1) > 36)
        new = []
        for i in np.flatnonzero(apart):
            x, y = found[i]
            cell = cells.setdefault((x // 40, y // 40), [])
            if len(cell) < 4 and all((x - a) ** 2 + (y - b) ** 2 > 36 for a, b in cell):
                cell.append((x, y))
                new.append(i)
        return np.array(new, int)

    def _to_refine(self):
        """The last keyframes and their points, and the older ones that hold them."""
        last, older = self._keyframes[-REFINED:], self._keyframes[:-REFINED]
        ids = np.unique(np.concatenate([keyframe.ids for keyframe in last]))
        ids = ids[self._map.live[ids]]
        shared = [int(np.isin(keyframe.ids, ids).sum()) for keyframe in older]
        used = last + [older[k] for k in np.argsort(shared)[::-1][:TIED] if shared[k] > 15]
        row = np.full(len(self._map.at), -1)
        row[ids] = np.arange(len(ids))
        kept = [row[keyframe.ids] >= 0 for keyframe in used]
        return _Refining(
            ids, self._map.at[ids], self._map.first[ids], self._map.first_info[ids],
            np.array([keyframe.pose for keyframe in used]), len(last),
            (np.repeat(np.arange(len(used)), [k.sum() for k in kept]),
             np.concatenate([row[f.ids[k]] for f, k in zip(used, kept)]),
             np.concatenate([f.pixels[k] for f, k in zip(used, kept)])),
            [keyframe.marker for keyframe in last])

    def _apply(self, work, refined):
        """Put what :func:`_refine` found in the map; then drop what is too much of it."""
        poses, at, cov, wrong = refined
        self._map.at[work.ids], self._map.cov[work.ids] = at, cov
        self._map.live[work.ids[wrong]] = False
        first = len(self._keyframes) - work.free
        for k in range(work.free):
            self._keyframes[first + k] = self._keyframes[first + k]._replace(pose=poses[k])
        self._pose = self._keyframes[-1].pose
        if len(self._keyframes) > KEYFRAMES:
            self._forget()

    def _forget(self):
        """Drop the older keyframe nearest to another, rather one that did not see the
        marker, and the points no keyframe has."""
        eyes = np.array([_centre(keyframe.pose) for keyframe in self._keyframes])
        looks = np.array([keyframe.pose[2, :3] for keyframe in self._keyframes])
        apart = (np.linalg.norm(eyes[:, None] - eyes[None], axis=2) / NEW_MOVE
                 + np.linalg.norm(looks[:, None] - looks[None], axis=2) / np.radians(NEW_TURN))
        np.fill_diagonal(apart, np.inf)
        nearest = apart.min(axis=1) + [1e6 * (keyframe.marker is not None)
                                       for keyframe in self._keyframes]
        del self._keyframes[int(np.argmin(nearest[:-REFINED]))]
        used = np.zeros(len(self._map.at), bool)
        for keyframe in self._keyframes:
            used[keyframe.ids] = True
        used &= self._map.live
        now = np.cumsum(used) - 1
        self._map.keep(used)
        for k, keyframe in enumerate(self._keyframes):
            kept = used[keyframe.ids]
            self._keyframes[k] = keyframe._replace(ids=now[keyframe.ids[kept]],
                                                   pixels=keyframe.pixels[kept])
        ids, pixels = self._tracks
        self._tracks = now[ids[used[ids]]], pixels[used[ids]]
