"""Turning the landmarks of every view into one set of 3D points in the world.

:class:`Fusion` fuses the metric 3D landmarks each view regresses, the
pipeline's way: it owns the rules on what may be fused (ADR-0007), the fusion
rule (ADR-0004) and the world transform, and says what is missing.
:func:`triangulate_points` triangulates 2D keypoints instead, for pose
estimators that only give pixel positions, under the same contract. Both give
a :class:`Fused`.
"""
from typing import NamedTuple

import cv2
import numpy as np

#: The fusion rules (``settings.fusion``): inverse-variance weights from the
#: views' uncertainties, the plain mean, or the per-axis median (ADR-0004).
FUSION_RULES = ("invvar", "mean", "median")


class Fused(NamedTuple):
    """One frame's fused landmarks.

    ``points``: (J, 3) in the world frame, a row per landmark, NaN for a
    landmark too few views saw (every row when nobody was seen). ``missing``:
    (J,) True where ``points`` is NaN. ``views``: the cameras fused, in order;
    empty when nobody was. ``held``: the cameras among the views given whose
    detection box was held from an earlier frame, offline ones left out.
    """
    points: np.ndarray
    missing: np.ndarray
    views: tuple
    held: tuple


def _nobody(count, held=()):
    return Fused(np.full((count, 3), np.nan), np.ones(count, dtype=bool), (), tuple(held))


def _to_world(points, world_R, world_T):
    """Reference-camera frame to world frame, row by row; NaN rows stay NaN.
    The same sums as ``world_R @ point + world_T`` for each point, to the bit."""
    return np.einsum("ij,nj->ni", world_R, points) + world_T


class Fusion:
    """Fuses each frame's :class:`~rtcosmik.front_end.views.Views` into world points.

    Built once for the rig: ``calibration`` gives each camera's ``[R | T]``
    from the reference camera (``projections``) and the reference camera's pose
    in the world (``world_R``, ``world_T``), as
    :class:`~rtcosmik.calibration.Calibration` holds them.

    What it fuses, every frame (ADR-0007): the views that saw the person, but
    not the cameras the caller says are offline; a view whose detection box was
    held from an earlier frame only while another view sees the person afresh,
    so a frame whose every view was held fuses nothing. How: by ``rule``
    (:data:`FUSION_RULES`); "invvar" weights each view's landmark by
    ``1 / sigma**power``.

    Args:
        calibration: the rig's calibration.
        landmarks: J, the number of landmarks each view gives.
        rule: one of :data:`FUSION_RULES`.
        power: exponent of the inverse-uncertainty weighting.

    Raises:
        ValueError: ``rule`` is not one of :data:`FUSION_RULES`.
    """

    def __init__(self, calibration, landmarks, rule="invvar", power=2.0):
        if rule not in FUSION_RULES:
            raise ValueError(f"fusion rule {rule!r} is not one of {FUSION_RULES}")
        self._projections = calibration.projections
        self._world_R = np.asarray(calibration.world_R, dtype=np.float64).reshape(3, 3)
        self._world_T = np.asarray(calibration.world_T, dtype=np.float64).reshape(3)
        self._landmarks, self._rule, self._power = landmarks, rule, power

    def __call__(self, views, offline=()):
        """The :class:`Fused` landmarks of one frame's ``views``, leaving out the
        ``offline`` cameras.

        Raises:
            ValueError: a view gives another number of landmarks than ``landmarks``.
        """
        offline = set(offline)
        seen = [c for c in views.valid_cam_ids if c not in offline]
        held = tuple(c for c in views.held if c not in offline)
        if not seen or (held and set(seen) <= set(held)):
            return _nobody(self._landmarks, held)
        poses = [None if c in offline else pose for c, pose in enumerate(views.poses3d)]
        used = tuple(c for c, pose in enumerate(poses) if pose is not None and len(pose) > 0)
        if not used:
            return _nobody(self._landmarks, held)
        wrong = [c for c in used if len(poses[c]) != self._landmarks]
        if wrong:
            raise ValueError(f"cameras {wrong} give {[len(poses[c]) for c in wrong]} landmarks, "
                             f"not {self._landmarks}")
        uncertainties = views.uncertainties if self._rule == "invvar" else None
        points = _fuse(poses, self._projections, uncertainties=uncertainties,
                       power=self._power, median=self._rule == "median")
        points = _to_world(points, self._world_R, self._world_T)
        return Fused(points, ~np.isfinite(points).all(axis=1), used, held)


def triangulate_points(keypoints_list, calibration, dists, landmarks, uncertainties=None, power=2.0):
    """Triangulate 2D keypoints of several views into world points.

    For pose estimators that give pixel positions rather than metric 3D
    points. Each landmark is triangulated from every camera that saw it, each
    camera's contribution weighted by ``1 / sigma**power`` when
    ``uncertainties`` are given (an occluded limb in one view stops corrupting
    that limb while the view still helps everywhere else); without them, the
    plain DLT. A landmark fewer than two cameras contributed to has no
    position: NaN, never a point along one camera's ray.

    Args:
        keypoints_list: per-camera (J, 2) pixel keypoints, or None for a camera
            with no detection this frame.
        calibration: the rig's calibration (``intrinsics``, ``projections``,
            ``world_R``, ``world_T``), as for :class:`Fusion`.
        dists: per-camera distortion coefficients.
        landmarks: J, the number of landmarks each view gives.
        uncertainties: optional (C, J) per-landmark spread.
        power: exponent of the inverse-uncertainty weighting.

    Returns:
        Fused: in the world frame; ``views``, the cameras that contributed to
        a landmark that has a position; ``held`` empty.

    Raises:
        ValueError: a view gives another number of landmarks than ``landmarks``.
    """
    num_cams = len(keypoints_list)
    present = [k is not None and len(k) > 0 for k in keypoints_list]
    if not any(present):
        return _nobody(landmarks)
    wrong = [c for c, ok in enumerate(present) if ok and len(keypoints_list[c]) != landmarks]
    if wrong:
        raise ValueError(f"cameras {wrong} give {[len(keypoints_list[c]) for c in wrong]} "
                         f"landmarks, not {landmarks}")
    num_points = landmarks

    points_cj2 = np.full((num_cams, num_points, 2), np.nan, dtype=np.float64)
    for ii, ok in enumerate(present):
        if not ok:
            continue
        pts = np.asarray(keypoints_list[ii], dtype=np.float64)[:num_points]
        undistorted = cv2.undistortPoints(
            pts.reshape(-1, 1, 2), calibration.intrinsics[ii], np.asarray(dists[ii]).reshape(-1, 1))
        points_cj2[ii] = undistorted[:, 0, :]

    weights = _weights(uncertainties, num_cams, num_points, power=power)
    # A camera without a detection contributes nothing, whatever its weight.
    weights[~np.asarray(present)] = 0.0
    weights[~np.isfinite(points_cj2).all(axis=2)] = 0.0

    a = _build_dlt_system(points_cj2, np.asarray(calibration.projections, dtype=np.float64), weights)
    b = np.matmul(np.transpose(a, (0, 2, 1)), a)
    _, _, vh = np.linalg.svd(b, full_matrices=False)
    homog = vh[:, -1, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        points = homog[:, :3] / homog[:, 3:4]
    # Weights are normalised to a per-landmark peak of 1: a camera below this
    # share of the best view is not contributing.
    contributing = weights > 1e-6
    points[(contributing.sum(axis=0) < 2) | ~np.isfinite(points).all(axis=1)] = np.nan
    world = _to_world(points, np.asarray(calibration.world_R, dtype=np.float64).reshape(3, 3),
                      np.asarray(calibration.world_T, dtype=np.float64).reshape(3))
    missing = ~np.isfinite(world).all(axis=1)
    views = tuple(c for c in range(num_cams) if contributing[c, ~missing].any())
    return Fused(world, missing, views, ())



def _build_dlt_system(points_cj2: np.ndarray, projections_arr: np.ndarray,
                      weights: np.ndarray = None) -> np.ndarray:
    """Build batched DLT linear systems with shape (J, 2C, 4).

    ``weights`` is an optional (C, J) array scaling each camera's two rows for
    each joint. Scaling a camera's rows by w is a weighted least-squares on the
    algebraic DLT residual: w = 0 is exactly equivalent to leaving that camera
    out of the system, and uniform weights reproduce the unweighted solve.
    """
    if projections_arr.ndim != 3 or projections_arr.shape[1:] != (3, 4):
        raise ValueError("projections must be an array-like of shape (C, 3, 4)")

    num_cams = points_cj2.shape[0]
    if projections_arr.shape[0] != num_cams:
        raise ValueError("Number of projections must match number of camera observations")

    x = points_cj2[:, :, 0]
    y = points_cj2[:, :, 1]
    p0 = projections_arr[:, 0, :]
    p1 = projections_arr[:, 1, :]
    p2 = projections_arr[:, 2, :]

    a0 = y[:, :, None] * p2[:, None, :] - p1[:, None, :]
    a1 = p0[:, None, :] - x[:, :, None] * p2[:, None, :]

    if weights is not None:
        scale = np.asarray(weights, dtype=np.float64)[:, :, None]
        a0 = a0 * scale
        a1 = a1 * scale
        # A camera with no detection contributes NaN rows; zero weight is meant
        # to drop it, so clear the NaNs the multiply leaves behind (0 * NaN).
        a0 = np.nan_to_num(a0, nan=0.0, posinf=0.0, neginf=0.0)
        a1 = np.nan_to_num(a1, nan=0.0, posinf=0.0, neginf=0.0)

    num_points = points_cj2.shape[1]
    a = np.empty((num_points, 2 * num_cams, 4), dtype=np.float64)
    a[:, 0::2, :] = np.transpose(a0, (1, 0, 2))
    a[:, 1::2, :] = np.transpose(a1, (1, 0, 2))
    return a


def _weights(uncertainties, num_cams, num_points,
                               power=2.0, eps=1e-3):
    """Turn a pose estimator's per-joint uncertainties into per-camera, per-joint DLT weights.

    NLF reports a spread for every joint in every view, and it rises sharply when
    that joint is occluded or out of frame. Weighting each camera's contribution
    by ``1 / sigma**power`` is inverse-variance weighting: views that can see a
    joint well dominate its solve, while a view whose arm is hidden behind the
    torso is suppressed for *that joint only* and still contributes its good
    observations of every other joint.

    ``power=2`` is plain inverse-variance and needs no threshold to tune. Higher
    powers keep improving the random error slightly but concentrate the estimate
    on a single camera, which drags the result toward that camera's landmark
    convention, so the bias grows.

    Weights are normalised per joint so the largest is 1, which keeps the DLT
    system's scaling independent of the absolute uncertainty units. Cameras with
    a missing or non-finite uncertainty get weight 0.

    Returns:
        np.ndarray: (num_cams, num_points) weights in [0, 1].
    """
    if uncertainties is None:
        return np.ones((num_cams, num_points), dtype=np.float64)

    sigma = np.asarray(uncertainties, dtype=np.float64)
    if sigma.shape != (num_cams, num_points):
        raise ValueError(
            f"uncertainties must have shape {(num_cams, num_points)}, got {sigma.shape}")

    valid = np.isfinite(sigma) & (sigma > 0.0)
    weights = np.zeros_like(sigma)
    np.divide(1.0, np.maximum(sigma, eps) ** power, out=weights, where=valid)

    peak = weights.max(axis=0, keepdims=True)
    np.divide(weights, peak, out=weights, where=peak > 0.0)

    # A joint no camera reported an uncertainty for falls back to a plain solve
    # over whatever views did see it, rather than yielding an empty system.
    dead = ~(peak > 0.0)[0]
    if dead.any():
        weights[:, dead] = 1.0
    return weights


def _weighted_median(values, weights):
    """Weighted median over views, per landmark and axis: (C, J, 3), (C, J) -> (J, 3).

    Where the weights split evenly, the two middle values are averaged. A
    landmark no view has a weight for is NaN.
    """
    weight = np.broadcast_to(weights[:, :, None], values.shape)
    value = np.where(weight > 0.0, values, np.inf)      # weightless views sort last
    order = np.argsort(value, axis=0)
    value = np.take_along_axis(value, order, axis=0)
    cumulative = np.cumsum(np.take_along_axis(weight, order, axis=0), axis=0)
    half = 0.5 * cumulative[-1]
    tolerance = 1e-9 * cumulative[-1]
    at = (cumulative < half - tolerance).sum(axis=0)[None]
    above = np.minimum(at + 1, len(value) - 1)
    lower = np.take_along_axis(value, at, axis=0)[0]
    upper = np.take_along_axis(value, above, axis=0)[0]
    tie = np.take_along_axis(cumulative, at, axis=0)[0] <= half + tolerance
    with np.errstate(invalid="ignore"):
        median = np.where(tie, 0.5 * (lower + upper), lower)
    return np.where(cumulative[-1] > 0.0, median, np.nan)


def _fuse(poses3d_list, projections, uncertainties=None,
                        power=2.0, eps=1e-3, median=False):
    """Fuse each camera's monocular 3D pose into one estimate in the reference frame
    (:class:`Fusion`'s mechanism).

    An alternative to triangulating 2D keypoints. NLF regresses a metric 3D pose
    per view, and that pose is anatomically coherent: it comes from a body model,
    so its segment lengths stay near-constant. Triangulating the 43 markers
    independently throws that away -- nothing ties the markers together, so bone
    lengths wobble frame to frame, and many NLF landmarks are *internal* points
    (pelvis, hip centres, spine) that no camera truly observes, so each view
    guesses them differently and triangulation compounds the disagreement.

    Averaging the per-view 3D poses instead keeps each skeleton's coherence while
    still cancelling the depth bias that makes any single view inaccurate.

    Each view's pose is expressed in its own camera frame, so it is first mapped
    into the reference camera frame using that camera's ``[R | T]``, which takes
    reference-frame points into camera coordinates: ``p_ref = R.T @ (p_cam - T)``.

    Args:
        poses3d_list: per-camera (J, 3) poses in that camera's frame, or None
            for a camera with no detection.
        projections: per-camera 3x4 ``[R | T]`` mapping reference frame to camera.
        uncertainties: optional (C, J) per-joint spread from NLF; views are
            combined by inverse-variance weights when given, else by plain mean.
        power: exponent of the inverse-uncertainty weighting.
        eps: floor on sigma, guarding against a zero-uncertainty view dominating.
        median: take the weighted median of the views, per axis of the reference
            frame, instead of their weighted mean.

    Returns:
        np.ndarray: (J, 3) fused pose in the reference camera frame; NaN for a
        landmark no view has a finite value for.
    """
    num_cams = len(poses3d_list)
    present = [p is not None and len(p) > 0 for p in poses3d_list]
    num_points = min(len(p) for p, ok in zip(poses3d_list, present) if ok)

    in_ref = np.full((num_cams, num_points, 3), np.nan, dtype=np.float64)
    for ii, ok in enumerate(present):
        if not ok:
            continue
        pose = np.asarray(poses3d_list[ii], dtype=np.float64)[:num_points]
        rotation = np.asarray(projections[ii], dtype=np.float64)[:, :3]
        translation = np.asarray(projections[ii], dtype=np.float64)[:, 3]
        in_ref[ii] = (pose - translation) @ rotation

    weights = _weights(
        uncertainties, num_cams, num_points, power=power, eps=eps)
    weights[~np.asarray(present)] = 0.0
    weights[~np.isfinite(in_ref).all(axis=2)] = 0.0

    total = weights.sum(axis=0, keepdims=True)
    # A joint no view could contribute falls back to a plain mean of whatever
    # finite values exist, so the output always keeps one row per marker; one
    # with none at all is NaN (ADR-0007: missing, never a placeholder number).
    dead = (total <= 0.0)[0]
    if dead.any():
        weights[:, dead] = np.isfinite(in_ref[:, dead]).all(axis=2)
        total = weights.sum(axis=0, keepdims=True)

    if median:
        return _weighted_median(in_ref, weights)
    fused = np.nansum(np.nan_to_num(in_ref) * weights[:, :, None], axis=0)
    fused /= np.maximum(total.T, 1e-12)
    fused[total[0] <= 0.0] = np.nan
    return fused
