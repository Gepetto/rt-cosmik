"""What a front end gives for one frame set: each view's landmarks
(:class:`Views`), and how an estimator's output becomes it (:func:`extract_views`)."""
from collections import namedtuple

import numpy as np

Views = namedtuple("Views", "keypoints poses3d uncertainties valid_cam_ids held",
                   defaults=((),))
"""One frame's per-camera observations, the output of every front end.

``keypoints`` and ``poses3d`` hold one entry per camera, in calibration order:
(J, 2) pixel positions and (J, 3) positions in metres in that camera's frame
(x right, y down, z forward), for the J landmarks of ``settings.marker_names``
in that order, or None for a camera that saw nobody. ``keypoints`` may also be
None for a camera that saw the person, when its pixels are not known: nothing
downstream reads them. ``uncertainties`` is a (C, J) array, NaN where a view
reported none, or None. ``valid_cam_ids`` lists the cameras that saw the
person. ``held`` lists those of them whose detection box was held from an
earlier frame (see :meth:`rtcosmik.front_end.estimator.PoseEstimator.estimate_from_frames`);
it defaults to none.
"""


def check_views(views, cameras, landmarks):
    """Refuse ``views`` that break the contract above, for ``cameras`` cameras and ``landmarks`` landmarks.

    A front end's own tests call it on what it returns. Positions are checked
    to be metres (within 50 m) in front of the camera (positive median depth).

    Raises:
        ValueError: the first breach found, in words.
    """
    if not len(views.keypoints) == len(views.poses3d) == cameras:
        raise ValueError(f"{len(views.keypoints)} keypoint and {len(views.poses3d)} pose "
                         f"entries for {cameras} cameras")
    seen = list(views.valid_cam_ids)
    if seen != sorted(set(seen)) or any(not 0 <= c < cameras for c in seen):
        raise ValueError(f"valid_cam_ids {seen} are not sorted camera indices below {cameras}")
    for c in range(cameras):
        pose, pixels = views.poses3d[c], views.keypoints[c]
        if c not in seen:
            if pose is not None or pixels is not None:
                raise ValueError(f"camera {c} is not in valid_cam_ids but has landmarks")
            continue
        if pose is None or np.shape(pose) != (landmarks, 3):
            raise ValueError(f"camera {c}: poses3d is {None if pose is None else np.shape(pose)}, "
                             f"expected ({landmarks}, 3)")
        finite = np.asarray(pose, dtype=float)
        finite = finite[np.isfinite(finite).all(axis=1)]
        if len(finite) and (np.abs(finite).max() > 50.0 or np.median(finite[:, 2]) <= 0):
            raise ValueError(f"camera {c}: landmarks up to {np.abs(finite).max():.1f} from the "
                             f"camera, median depth {np.median(finite[:, 2]):.2f}: not metres in "
                             "front of it")
        if pixels is not None and np.shape(pixels) != (landmarks, 2):
            raise ValueError(f"camera {c}: keypoints is {np.shape(pixels)}, expected ({landmarks}, 2)")
    if views.uncertainties is not None and np.shape(views.uncertainties) != (cameras, landmarks):
        raise ValueError(f"uncertainties is {np.shape(views.uncertainties)}, "
                         f"expected ({cameras}, {landmarks})")
    if not set(views.held) <= set(seen):
        raise ValueError(f"held views {list(views.held)} are not all in valid_cam_ids {seen}")


def extract_views(out, num_cameras, held=()):
    """Pull per-camera landmarks and uncertainties out of an estimator's output.

    The output (:meth:`rtcosmik.front_end.estimator.PoseEstimator.landmarks`)
    holds one entry per camera, each a list of people. The pipeline tracks a
    single subject, so only the first person of each view is kept. A camera
    that detected nobody this frame yields ``None`` rather than being silently
    skipped, so the caller keeps the camera ordering that matches its
    projection matrices.

    Args:
        out: the estimator's output.
        num_cameras: how many cameras it was given.
        held: the cameras whose detection box was held from an earlier frame,
            as :attr:`~rtcosmik.front_end.estimator.PoseEstimator.held_views`
            gives them.

    Returns:
        Views: ``keypoints`` holds per-camera (J, 2) pixel arrays or None;
        ``poses3d`` holds per-camera (J, 3) metric poses **in metres, in that
        camera's own frame** (the estimators report millimetres) or None;
        ``uncertainties`` is a (C, J) array that is NaN wherever a view reported none, or None if
        no view did; ``valid_cam_ids`` lists the cameras that saw the subject;
        ``held`` lists those of them in ``held``.
    """
    poses_2d = out.get("poses2d") if out else None
    if poses_2d is None or len(poses_2d) < num_cameras:
        return Views([None] * num_cameras, [None] * num_cameras, None, [])

    spreads = out.get("uncertainties")
    poses_3d = out.get("poses3d")

    keypoints_list = [None] * num_cameras
    poses3d_list = [None] * num_cameras
    per_camera_sigma = [None] * num_cameras
    valid_cam_ids = []

    for ii in range(num_cameras):
        view = poses_2d[ii]
        if view is None or len(view) == 0 or view[0] is None:
            continue

        keypoints_list[ii] = view[0].detach().float().cpu().numpy()
        valid_cam_ids.append(ii)

        if poses_3d is not None and len(poses_3d) > ii:
            pose = poses_3d[ii]
            if pose is not None and len(pose) and pose[0] is not None:
                # The estimators report millimetres; the rest of the pipeline works in metres.
                poses3d_list[ii] = pose[0].detach().float().cpu().numpy() / 1000.0

        if spreads is None or len(spreads) <= ii:
            continue
        sigma = spreads[ii]
        if sigma is None or len(sigma) == 0 or sigma[0] is None:
            continue
        per_camera_sigma[ii] = sigma[0].detach().float().cpu().numpy().reshape(-1)

    held = tuple(ii for ii in valid_cam_ids if ii in held)
    if not valid_cam_ids or all(s is None for s in per_camera_sigma):
        return Views(keypoints_list, poses3d_list, None, valid_cam_ids, held)

    num_points = min(len(keypoints_list[ii]) for ii in valid_cam_ids)
    uncertainties = np.full((num_cameras, num_points), np.nan, dtype=np.float64)
    for ii, sigma in enumerate(per_camera_sigma):
        if sigma is not None and len(sigma) >= num_points:
            uncertainties[ii] = sigma[:num_points]

    return Views(keypoints_list, poses3d_list, uncertainties, valid_cam_ids, held)
