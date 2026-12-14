"""The baseline of Table I: RTMPose 2D keypoints, triangulated, then OpenCap's LSTM markers, then the toolbox's IK.

This is the architecture the paper compares against, run on the same 35 landmarks,
model and solver as the proposed pipeline, so that a difference in the result is a
difference in how the landmarks were estimated:

- COMFI's RTMPose keypoints (Halpe26), with their confidences, from each camera;
- in each frame, the toolbox's weighted DLT (``rtcosmik.fusion.triangulate_points``),
  each camera weighted by its confidence (``sigma = 1 / score``), put in the world
  frame as the published runs did (:func:`rtcosmik_paper.landmarks.to_world`);
- the toolbox's filter (the paper's One-Euro filter) on the 26 triangulated keypoints;
- OpenCap's LSTM augmenter on the last 30 frames (:mod:`rtcosmik_paper.augmenter`):
  29 of its markers are landmarks the toolbox tracks; the 14 others (thigh and
  shank clusters, hip joint centres) have none and are dropped; the face comes
  from the triangulated keypoints;
- the toolbox's IK on the markers, unfiltered (they were filtered before the LSTM).
"""
import logging
import time
from collections import OrderedDict, deque
from dataclasses import replace
from pathlib import Path

import numpy as np

from rtcosmik_paper import comfi
from rtcosmik_paper.augmenter import WINDOW
from rtcosmik_paper.landmarks import to_world, with_stand_ins
from rtcosmik_paper.runs import write_run_info

#: Halpe26, in the column order of COMFI's RTMPose export.
HALPE26 = [
    "Nose", "LEye", "REye", "LEar", "REar",
    "LShoulder", "RShoulder", "LElbow", "RElbow", "LWrist", "RWrist",
    "LHip", "RHip", "LKnee", "RKnee", "LAnkle", "RAnkle",
    "Head", "Neck", "midHip",
    "LBigToe", "RBigToe", "LSmallToe", "RSmallToe", "LHeel", "RHeel",
]
#: The augmenter's output: the lower-body model's 35 markers, then the arms' 8.
LSTM_OUTPUT_ORDER = [
    "r.ASIS_study", "L.ASIS_study", "r.PSIS_study", "L.PSIS_study",
    "r_knee_study", "r_mknee_study", "r_ankle_study", "r_mankle_study",
    "r_toe_study", "r_5meta_study", "r_calc_study",
    "L_knee_study", "L_mknee_study", "L_ankle_study", "L_mankle_study",
    "L_toe_study", "L_calc_study", "L_5meta_study",
    "r_shoulder_study", "L_shoulder_study", "C7_study",
    "r_thigh1_study", "r_thigh2_study", "r_thigh3_study",
    "L_thigh1_study", "L_thigh2_study", "L_thigh3_study",
    "r_sh1_study", "r_sh2_study", "r_sh3_study",
    "L_sh1_study", "L_sh2_study", "L_sh3_study",
    "RHJC_study", "LHJC_study",
    "r_lelbow_study", "r_melbow_study", "r_lwrist_study", "r_mwrist_study",
    "L_lelbow_study", "L_melbow_study", "L_lwrist_study", "L_mwrist_study",
]
#: The 29 augmenter markers that are landmarks of the toolbox.
LSTM_TO_LANDMARK = {
    "r.ASIS_study": "RASI", "L.ASIS_study": "LASI", "r.PSIS_study": "RPSI", "L.PSIS_study": "LPSI",
    "C7_study": "C7", "r_shoulder_study": "RSHO", "L_shoulder_study": "LSHO",
    "r_lelbow_study": "RELB", "r_melbow_study": "RMELB", "L_lelbow_study": "LELB", "L_melbow_study": "LMELB",
    "r_lwrist_study": "RWRI", "r_mwrist_study": "RMWRI", "L_lwrist_study": "LWRI", "L_mwrist_study": "LMWRI",
    "r_knee_study": "RKNE", "r_mknee_study": "RMKNE", "L_knee_study": "LKNE", "L_mknee_study": "LMKNE",
    "r_ankle_study": "RANK", "r_mankle_study": "RMANK", "L_ankle_study": "LANK", "L_mankle_study": "LMANK",
    "r_toe_study": "RTOE", "r_5meta_study": "R5MHD", "r_calc_study": "RHEE",
    "L_toe_study": "LTOE", "L_5meta_study": "L5MHD", "L_calc_study": "LHEE",
}
#: The face, from the triangulated keypoints of the same names.
FACE = ("Nose", "Head", "REar", "LEar", "REye", "LEye")
#: A keypoint's confidence is floored before it becomes a weight.
MIN_SCORE = 1e-3
#: COMFI's RTMPose export of participant 3361 labels its cameras as the other stereo
#: pair (keypoints in camera_0.csv were detected in the camera calibrated as camera 4,
#: and so on), found by reprojection error: 68 px as labelled, 7 px swapped. The
#: videos are labelled right, so only this baseline uses the correction.
CAMERA_ID_OVERRIDES = {"3361": {0: 4, 2: 6, 4: 0, 6: 2}}


def calibration_cameras(participant, cameras):
    """The calibration ids of the cameras whose RTMPose keypoints are ``cameras``."""
    mapping = CAMERA_ID_OVERRIDES.get(str(participant), {})
    return [mapping.get(c, c) for c in cameras]


def load_keypoints(folder, cameras):
    """One trial's RTMPose keypoints ``(F, C, 26, 2)`` and confidences ``(F, C, 26)``.

    The keypoint files have no header: the frame's mean score, then x, y per
    keypoint. The score files have one. Cut to the shortest camera.
    """
    folder = Path(folder)
    stems = {p.name.rsplit("_camera_", 1)[0] for p in folder.glob("*_camera_*.csv")}
    if len(stems) != 1:
        raise ValueError(f"{folder} should hold the files of one trial, holds {sorted(stems)}")
    stem = stems.pop()
    keypoints, scores = [], []
    for camera in cameras:
        raw = np.loadtxt(folder / f"{stem}_camera_{camera}.csv", delimiter=",", ndmin=2)
        keypoints.append(raw[:, 1:].reshape(-1, len(HALPE26), 2))
        table = np.genfromtxt(folder / f"{stem}_scores_{camera}.csv", delimiter=",", names=True)
        scores.append(np.stack([table[f"{name}_score"] for name in HALPE26], axis=1))
    frames = min(min(len(k) for k in keypoints), min(len(s) for s in scores))
    return (np.stack([k[:frames] for k in keypoints], axis=1),
            np.stack([s[:frames] for s in scores], axis=1))


def markers(keypoints, scores, calibration, settings, augmenter, height, mass):
    """Yield each frame's 35 tracked landmarks (name -> world position), as the baseline estimated them."""
    from rtcosmik.filtering.iir import MarkerFilter
    from rtcosmik.fusion import triangulate_points

    keypoint_filter = MarkerFilter(len(HALPE26), settings)
    in_reference = replace(calibration, world_R=np.eye(3), world_T=np.zeros(3))
    window = deque(maxlen=WINDOW)
    for frame in range(len(keypoints)):
        fused = triangulate_points(list(keypoints[frame]), in_reference, calibration.distortions,
                                   len(HALPE26), uncertainties=1.0 / np.clip(scores[frame], MIN_SCORE, None))
        if fused.missing.any():
            raise ValueError(f"frame {frame}: keypoints {np.nonzero(fused.missing)[0]} seen by fewer than two cameras")
        points = keypoint_filter(to_world(fused.points, calibration))
        if not window:
            window.extend([points] * WINDOW)
        else:
            window.append(points)
        estimate = augmenter(np.asarray(window), height, mass).reshape(len(LSTM_OUTPUT_ORDER), 3)
        landmarks = {LSTM_TO_LANDMARK[name]: estimate[i] for i, name in enumerate(LSTM_OUTPUT_ORDER)
                     if name in LSTM_TO_LANDMARK}
        landmarks.update({name: points[HALPE26.index(name)] for name in FACE})
        yield landmarks


def run_baseline(dataset, participant, task, cameras, out_dir, settings, augmenter, thorax="published"):
    """Write the baseline's run of a trial to ``out_dir``, in the toolbox's output format; returns the frames.

    ``settings``: the paper's (they give the filter and the IK); ``augmenter``: an
    :class:`rtcosmik_paper.augmenter.Augmenter`.
    """
    from rtcosmik.calibration import Calibration
    from rtcosmik.pipeline.solver import HumanSolver
    from rtcosmik.saver.csv_saver import CSVSaver

    out_dir = Path(out_dir)
    calibration = Calibration.load(Path(dataset) / "cam_params" / participant,
                                   calibration_cameras(participant, cameras))
    keypoints, scores = load_keypoints(Path(dataset) / "mmpose" / "output" / participant / task, cameras)
    height, mass, gender = comfi.subject(dataset, participant)
    solver = HumanSolver(settings, gender=gender, height=height, weight=mass,
                         logger=logging.getLogger("baseline"))
    names = list(settings.keys_to_track_list)
    saver = CSVSaver(str(out_dir), markers_header=["Frame"] + names,
                     joint_angles_header=list(settings.joint_angles_names))
    started = time.perf_counter()
    for frame, landmarks in enumerate(markers(keypoints, scores, calibration, settings, augmenter, height, mass)):
        q = solver.solve(with_stand_ins(landmarks))
        row = OrderedDict([("Frame", frame + 1)])
        for name in names:
            row.update({f"{name}_{a}": float(v) for a, v in zip("xyz", landmarks[name])})
        saver.save_markers(row)
        saver.save_joint_angles(OrderedDict(zip(settings.joint_angles_names, (float(v) for v in q))))
    saver.close()
    write_run_info(out_dir, settings, thorax,
                   {"participant": participant, "task": task, "cameras": list(cameras),
                    "landmarks": "RTMPose keypoints, triangulated, OpenCap LSTM augmenter v0.3"},
                   frames=len(keypoints), seconds=round(time.perf_counter() - started, 1))
    return len(keypoints)
