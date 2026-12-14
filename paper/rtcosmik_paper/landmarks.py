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
    beyond the wrist, along the forearm; the head and ears above C7 along the trunk,
    the medial knee and ankle inward of the lateral ones, the face's between the
    ears. ``scale`` stretches the offsets: a second rule, to check that the
    stand-ins change nothing.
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
    if missing("Head") or missing("REar") or missing("LEar"):        # motion capture without head markers
        pelvis = (points["RASI"] + points["LASI"] + points["RPSI"] + points["LPSI"]) / 4
        up = points["C7"] - pelvis
        up = up / np.linalg.norm(up, axis=-1, keepdims=True)
        across = points["RSHO"] - points["LSHO"]
        across = across / np.linalg.norm(across, axis=-1, keepdims=True)
        top = points["C7"] + 0.20 * scale * up
        for name, base in (("Head", top + 0.05 * scale * up), ("REar", top + 0.07 * scale * across),
                           ("LEar", top - 0.07 * scale * across)):
            if missing(name):
                points[name] = base
    for side, other in (("R", "L"), ("L", "R")):                   # and without medial leg markers
        for joint, medial in (("KNE", "MKNE"), ("ANK", "MANK")):
            if missing(f"{side}{medial}") and f"{side}{joint}" in points:
                inward = points[f"{other}{joint}"] - points[f"{side}{joint}"]
                inward = inward / np.linalg.norm(inward, axis=-1, keepdims=True)
                points[f"{side}{medial}"] = points[f"{side}{joint}"] + 0.10 * scale * inward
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



def triangulated_view(views_path, calibration, marker_names, stand_in_scale=1.0):
    """A trial's NLF 2D landmarks, triangulated into the world frame, as one view replayed from memory.

    The NLF-2D rows of Table I: in each frame, the pixels of the configuration's
    cameras (``calibration.cameras``) are triangulated by the toolbox's weighted
    DLT (``rtcosmik.fusion.triangulate_points``, each camera weighted by NLF's
    uncertainty). A frame is triangulated only when every camera of the
    configuration saw the person. The points go to the world frame as the
    published runs put them there (:func:`to_world`), and the toolbox's pipeline
    takes them as a view already in the world frame (:func:`in_world`): its
    fusion and world transform leave them as they are, then its filter and IK
    run. The last bit matters: with two cameras the triangulation is
    ill-conditioned on some trials, and the IK there amplifies any difference.

    Returns:
        ArrayFrontEnd: the view, in double precision.
    """
    from dataclasses import replace
    from rtcosmik.fusion import triangulate_points

    tracked = kept(marker_names, PARITY_DROPPED)
    cameras = [int(c) for c in calibration.cameras]
    with np.load(views_path) as views:
        recorded = [int(c) for c in views["cameras"]]
        rows = [recorded.index(c) for c in cameras]
        pixels, sigma = views["keypoints"][:, rows], views["uncertainties"][:, rows]
        landmark_map = json.loads(str(views["landmark_map"]))
    in_reference = replace(calibration, world_R=np.eye(3), world_T=np.zeros(3))
    frames = len(pixels)
    points = np.full((frames, len(tracked), 3), np.nan)
    valid = np.zeros(frames, bool)
    for f in range(frames):
        if not np.isfinite(pixels[f]).all():
            continue
        frame_sigma = sigma[f].astype(np.float64)
        fused = triangulate_points(list(pixels[f]), in_reference, calibration.distortions, len(tracked),
                                   uncertainties=None if np.isnan(frame_sigma).all() else frame_sigma)
        points[f], valid[f] = to_world(fused.points, calibration), not fused.missing.any()
    completed = with_stand_ins({name: points[:, i] for i, name in enumerate(tracked)}, stand_in_scale)
    estimator = (f"NLF 2D landmarks, recorded views, landmark map of fold {landmark_map['fold']}, "
                 f"triangulated from cameras {'-'.join(map(str, cameras))}")
    return ArrayFrontEnd(np.stack([completed[name] for name in marker_names], axis=1), valid, estimator,
                         in_world=True)


def to_world(points, calibration):
    """Reference-camera points ``(J, 3)`` in the world frame, with the published runs' arithmetic."""
    return points @ np.asarray(calibration.world_R).T + np.asarray(calibration.world_T)


def in_world(calibration):
    """The calibration of a single view whose points are already in the world frame.

    The view's camera is put at the world's origin, exactly, so that fusion and the
    world transform leave its points as they are.
    """
    from dataclasses import replace
    return replace(calibration, projections=np.hstack([np.eye(3), np.zeros((3, 1))])[None],
                   world_R=np.eye(3), world_T=np.zeros(3),
                   intrinsics=calibration.intrinsics[:1] if calibration.intrinsics else None,
                   distortions=calibration.distortions[:1] if calibration.distortions else None,
                   cameras=tuple(calibration.cameras[:1]) if calibration.cameras else None)


class ArrayFrontEnd:
    """A front end replaying one camera's landmarks from memory: ``(F, J, 3)`` points, ``(F,)`` valid.

    Like the toolbox's precomputed front end, for a single view held in memory, in
    double precision. With ``in_world``, the points are already in the world frame.
    """

    def __init__(self, points, valid, estimator, in_world=False):
        self.points, self.valid, self.estimator = points, valid, estimator
        self.in_world = in_world        # the points are in the world frame: see in_world()
        self.frames = len(points)
        self._frame = 0

    def __call__(self, frames):
        from rtcosmik.front_end import Views
        f, self._frame = self._frame, self._frame + 1
        if not self.valid[f]:
            return Views([None], [None], None, []), {}
        return Views([None], [self.points[f]], None, [0]), {}
