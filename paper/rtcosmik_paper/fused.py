"""Recorded views fused into world landmarks, frame by frame, with the toolbox's fusion.

For the studies that feed the fused landmarks to the toolbox's filter and inverse
kinematics themselves (the second dataset, the robustness of the fusion rules), as
the published runs did: a frame no view saw is left out, rather than being a gap the
filter restarts after.
"""
from dataclasses import replace

import numpy as np

from rtcosmik_paper.landmarks import to_world


def fused_points(views_file, cam_dir, cameras, rule, edit=None):
    """``[(row, (M, 3) world landmarks)]`` of the rows some view saw.

    ``cameras``: the recorded cameras to fuse, in order, the first the reference (None:
    all, as recorded). ``rule``: the toolbox's fusion rule. ``edit`` maps the recorded
    ``(keypoints, poses3d, uncertainties)`` of these cameras to the arrays to fuse. The
    toolbox's fusion runs in the reference camera's frame, then the world transform with
    the published runs' arithmetic (rtcosmik_paper.landmarks.to_world).
    """
    from rtcosmik.calibration import Calibration
    from rtcosmik.front_end import Views
    from rtcosmik.fusion import Fusion
    with np.load(views_file) as data:
        recorded = [int(c) for c in data["cameras"]]
        cameras = recorded if cameras is None else list(cameras)
        rows = [recorded.index(c) for c in cameras]
        K, P, S = data["keypoints"][:, rows], data["poses3d"][:, rows], data["uncertainties"][:, rows]
    if edit is not None:
        K, P, S = edit(K, P, S)
    calibration = Calibration.load(cam_dir, cameras)
    fusion = Fusion(replace(calibration, world_R=np.eye(3), world_T=np.zeros(3)), P.shape[2], rule)
    frames = []
    for frame in range(len(K)):
        valid = [c for c in range(len(cameras)) if np.isfinite(K[frame, c]).all()]
        keypoints = [K[frame, c] if c in valid else None for c in range(len(cameras))]
        poses = [P[frame, c] if c in valid and np.isfinite(P[frame, c]).all() else None
                 for c in range(len(cameras))]
        sigma = S[frame].astype(np.float64)
        fused = fusion(Views(keypoints, poses, None if not valid or np.isnan(sigma).all() else sigma, valid))
        if not fused.views:
            continue
        frames.append((frame, to_world(fused.points, calibration)))
    return frames
