"""What a front end gives for one frame set: each view's landmarks."""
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
earlier frame (see :meth:`rtcosmik.front_end.nlf.estimator.NLFEstimator.estimate_from_frames`);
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
