"""The paper's landmark sets, and its recorded NLF views as the toolbox's precomputed landmarks.

The paper tracks 35 of the toolbox's 43 landmarks: the 35 the RTMPose + LSTM
baseline also produces, with the 7 degrees of freedom that baseline cannot observe
locked. Its motion-capture reference tracks 32: the face has no motion-capture
marker but the head band (:mod:`rtcosmik_paper.reference`).

The toolbox attaches all 43 landmarks to the model when it calibrates, and calls a
frame with any landmark missing lost. The paper's estimates never had the others,
so they get stand-in positions built from tracked landmarks. They are not tracked,
so they do not move the joint angles: two different stand-in rules give the same
angles to the last digit (``tests/test_parity.py``).
"""
import json
from pathlib import Path

import numpy as np

#: Landmarks the paper does not track: T11, T6 and the hand points.
PARITY_DROPPED = ("T11", "T6", "RTHU", "LTHU", "RMID", "LMID", "RPIN", "LPIN")
#: The reference also lacks the face's landmarks.
MOCAP_DROPPED = PARITY_DROPPED + ("Nose", "REye", "LEye")
#: Degrees of freedom the paper locks: the baseline's landmarks cannot observe them.
PARITY_LOCKED_JOINTS = ("middle_thoracic_Z", "middle_thoracic_X", "middle_thoracic_Y",
                        "left_wrist_Z", "left_wrist_X", "right_wrist_Z", "right_wrist_X")


def kept(names, dropped):
    """``names`` without ``dropped``, in order."""
    return [name for name in names if name not in dropped]


def with_stand_ins(points, scale=1.0):
    """``points`` (name -> (..., 3) array) completed with stand-ins for the landmarks it lacks.

    T6 and T11 lie on the line from C7 to the middle of the PSIS; the hand points
    beyond the wrist, along the forearm; the face's between the ears. ``scale``
    stretches the offsets: a second rule, to check that the stand-ins change nothing.
    """
    points = dict(points)
    missing = lambda name: name not in points
    psis = (points["RPSI"] + points["LPSI"]) / 2
    for name, ratio in (("T6", 0.35), ("T11", 0.65)):
        if missing(name):
            points[name] = points["C7"] + ratio * scale * (psis - points["C7"])
    for side in "RL":
        wrist = (points[f"{side}WRI"] + points[f"{side}MWRI"]) / 2
        forearm = wrist - (points[f"{side}ELB"] + points[f"{side}MELB"]) / 2
        forearm = forearm / np.linalg.norm(forearm, axis=-1, keepdims=True)
        for name, base, length in ((f"{side}MID", wrist, 0.09), (f"{side}THU", points[f"{side}WRI"], 0.05),
                                   (f"{side}PIN", points[f"{side}MWRI"], 0.07)):
            if missing(name):
                points[name] = base + length * scale * forearm
    ears = (points["REar"] + points["LEar"]) / 2
    for name, toward in (("Nose", points["Head"]), ("REye", points["REar"]), ("LEye", points["LEar"])):
        if missing(name):
            points[name] = ears + 0.5 * scale * (toward - ears)
    return points


def write_trial_landmarks(views_path, out_dir, marker_names, stand_in_scale=1.0):
    """Write a trial's recorded NLF views as one precomputed landmark file per camera.

    ``views_path`` holds, per frame and camera, the 35 tracked landmarks in
    ``marker_names`` order without :data:`PARITY_DROPPED`: ``keypoints`` (pixels),
    ``poses3d`` (metres, camera frame), ``uncertainties``, and the ``landmark_map``
    the views were estimated with. A camera saw the person in a frame when all its
    recorded landmarks are finite. The files are what ``run_pipeline.py --landmarks``
    reads (``rtcosmik.front_end.precomputed``).

    Returns:
        (cameras, estimator): the camera ids written, and what estimated the landmarks.
    """
    from rtcosmik.front_end.precomputed import write_landmarks

    tracked = kept(marker_names, PARITY_DROPPED)
    slots = [marker_names.index(name) for name in tracked]
    with np.load(views_path) as views:
        cameras = [int(c) for c in views["cameras"]]
        pixels, poses, sigma = views["keypoints"], views["poses3d"], views["uncertainties"]
        landmark_map = json.loads(str(views["landmark_map"]))
    if poses.shape[2] != len(tracked):
        raise ValueError(f"{views_path} holds {poses.shape[2]} landmarks per view, expected {len(tracked)}")
    estimator = (f"NLF, recorded views, landmark map of fold {landmark_map['fold']} "
                 f"({landmark_map['front_end']})")
    frames, joints = len(poses), len(marker_names)
    for c, camera in enumerate(cameras):
        valid = np.isfinite(pixels[:, c]).all((1, 2)) & np.isfinite(poses[:, c]).all((1, 2))
        P = np.full((frames, joints, 3), np.nan)
        K = np.full((frames, joints, 2), np.nan)
        S = np.full((frames, joints), np.nan)
        P[:, slots], K[:, slots], S[:, slots] = poses[:, c], pixels[:, c], sigma[:, c]
        completed = with_stand_ins({name: P[:, slots[i]] for i, name in enumerate(tracked)},
                                   stand_in_scale)
        for j, name in enumerate(marker_names):
            P[:, j] = completed[name]
        write_landmarks(Path(out_dir), camera, P, valid, marker_names, estimator,
                        pixels=K, uncertainties=S)
    return cameras, estimator
