"""Calibration from a walking person on the second dataset, against its checkerboard calibration (Section S-III).

Each walking trial gets extrinsics from the subject's other walking trials (the
toolbox's ``rtcosmik.calibration.human``), is replayed under them, and is scored as
the checkerboard runs are (``rtcosmik_paper.opencap_report``). ``evaluation`` is the
folder of ``scripts/opencap.py`` (synchronised views, session calibrations, reference
runs, checkerboard runs and scores).
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from rtcosmik_paper import opencap as oc
from rtcosmik_paper.calibration_study import pose_errors

WALKING = "walking"


def _poses3d(evaluation, subject, trial):
    return np.load(Path(evaluation) / "synced" / subject / f"{trial}.npz")["poses3d"].astype(float)


def _world_poses(cam_dir):
    """Checkerboard world pose ``(R, T)`` of each camera, ``p_world = R @ p_camera + T``."""
    from rtcosmik.camera.cam_utils import cam_to_world_path, load_cam_to_world
    return {c: tuple(np.asarray(a, float).reshape(shape) for a, shape in
                     zip(load_cam_to_world(cam_to_world_path(cam_dir, c)), ((3, 3), (3,))))
            for c in oc.CAMERAS}


def _write(root, board_dir, reference, poses):
    """Calibration folder: the board's intrinsics, the board's world pose of ``reference``,
    and every other camera placed from it by ``poses`` (camera -> (R, T) relative to it)."""
    from rtcosmik.calibration.files import save_world_pose
    shutil.rmtree(root, ignore_errors=True)
    shutil.copytree(Path(board_dir) / "intrinsics", Path(root) / "intrinsics")
    world_R, world_T = _world_poses(board_dir)[reference]
    for camera, (R, T) in poses.items():
        save_world_pose(world_R @ R.T, world_T - world_R @ R.T @ T, camera, str(root))


def calibrate(dataset, evaluation, out, subjects=oc.SUBJECTS):
    """Extrinsics of every walking trial from the subject's other walks; errors against the board.

    Writes ``<out>/calibration/<subject>/<trial>/<arm>`` and returns the rows of
    ``geometry.csv`` and ``recordings.csv``.
    """
    from rtcosmik.calibration import human
    from rtcosmik_paper.opencap_runs import calibration_folder
    geometry, recordings = [], []
    for subject in subjects:
        trials = oc.trials(Path(dataset) / subject)
        for trial in trials:
            poses3d = _poses3d(evaluation, subject, trial.name)
            row = dict(subject=subject, trial=trial.name, activity=trial.activity,
                       frames=len(poses3d), travel_m=round(human.travel(poses3d[:, 0]), 3), refused="")
            recordings.append(row)
            try:
                human.calibrate(poses3d)
            except human.DegenerateRecording:
                row["refused"] = "yes"
        walks = [t for t in trials if t.activity == WALKING]
        for trial in walks:
            board_dir = calibration_folder(dataset, evaluation, subject, trial.session)
            board = _world_poses(board_dir)
            others = np.concatenate([_poses3d(evaluation, subject, t.name) for t in walks if t.name != trial.name])
            for tag, cameras in oc.ARMS.items():
                order = [cameras[0]] + [c for c in oc.CAMERAS if c != cameras[0]]
                # The released clips cover a short stretch of each walk: measured, not refused.
                result = human.calibrate(others[:, order], min_travel=0.0)
                _write(Path(out) / "calibration" / subject / trial.name / tag, board_dir, cameras[0],
                       dict(zip(order, result.poses)))
                if tag != "nlf_5cam":
                    continue
                R0, T0 = board[cameras[0]]
                for camera, pose, residual in zip(order[1:], result.poses[1:], result.residual_m[1:]):
                    R, T = board[camera]
                    errors = pose_errors(pose, (R.T @ R0, R.T @ (T0 - T)))
                    geometry.append(dict(subject=subject, trial=trial.name, camera=camera, frames=len(others),
                                         travel_m=round(result.travel_m, 3), residual_mm=round(1e3 * residual, 1),
                                         **{k: round(v, 3) for k, v in errors.items()}))
    return geometry, recordings


def score(dataset, evaluation, out, subjects=oc.SUBJECTS):
    """The walking trials under the walking calibration, scored as the checkerboard runs are.

    Markers are compared in the mocap frame through the session's rigid transform fitted
    on the checkerboard runs, and through one refitted on these runs
    (``refitted_marker_mm``).
    """
    from rtcosmik_paper import scoring
    from rtcosmik_paper.opencap_report import _complete, _settings, session_frames
    from rtcosmik_paper.opencap_runs import REFERENCE
    settings = _settings()
    max_lag = round(oc.OPENCAP["max_lag_s"] * settings.fs)
    dataset, evaluation, out = Path(dataset), Path(evaluation), Path(out)
    rows = []
    for subject in subjects:
        board = session_frames(dataset, evaluation, subject)
        own = session_frames(dataset, out, subject, references=evaluation)
        for trial in oc.trials(dataset / subject):
            reference = evaluation / "runs" / subject / trial.name / REFERENCE
            for tag in oc.ARMS:
                run = out / "runs" / subject / trial.name / tag
                if not _complete(run):
                    continue
                times = np.load(reference / "frame_times.npy")
                released = oc.read_mot(oc.released_ik(dataset / subject, trial.name))[0]
                window = oc.window_frames(times, (released[0], released[-1]))
                row, _ = scoring.score_trial(run, reference, oc.OPENCAP["clock_offset"], settings,
                                             unscored=oc.UNSCORED, max_lag=max_lag, frames=window,
                                             marker_frame=board[trial.session])
                refitted, _ = scoring.score_trial(run, reference, oc.OPENCAP["clock_offset"], settings,
                                                  unscored=oc.UNSCORED, max_lag=max_lag, frames=window,
                                                  marker_frame=own[trial.session])
                rows.append(dict(arm=tag, subject=subject, trial=trial.name, **row,
                                 refitted_marker_mm=refitted["causal_marker_mm"]))
    return pd.DataFrame(rows)


def report(geometry, recordings, human, board):
    """Markdown: extrinsic differences, refusals, and errors under both calibrations.

    ``human``: :func:`score`'s rows; ``board``: the checkerboard runs' per-trial scores
    (``results/trials.csv`` of ``scripts/opencap.py``).
    """
    board = board[board.scope == "window"]
    both = human.merge(board, on=["arm", "subject", "trial"], suffixes=("_human", "_board"))
    lines = ["# Human-pose calibration on OpenCap", "",
             "Extrinsics of each walking trial from the subject's other walking clips, against "
             "the dataset's checkerboard calibration; then the walking trials replayed under "
             "them. The travel rule is not applied to these calibrations (the clips are short); "
             "the refusal table shows what it would refuse, trial by trial. Produced by "
             "`paper/scripts/opencap_calibration.py`.", "",
             "## Extrinsics against the checkerboard (walking session, relative to Cam0)", "",
             "| Camera | Subjects | Rotation (deg) | Position (mm) | Baseline (m) | "
             "Length, absolute error (%) |",
             "|---|---|---|---|---|---|"]
    per_subject = geometry.groupby(["camera", "subject"]).mean(numeric_only=True).reset_index()
    for camera, g in per_subject.groupby("camera"):
        lines.append(f"| Cam{camera} | {len(g)} | {g.rotation_deg.median():.2f} "
                     f"({g.rotation_deg.min():.2f} to {g.rotation_deg.max():.2f}) | "
                     f"{g.position_mm.median():.0f} ({g.position_mm.min():.0f} to "
                     f"{g.position_mm.max():.0f}) | {g.baseline_m.median():.2f} | "
                     f"{g.length_pct.abs().median():.1f} |")
    lines += ["", "## Recordings refused", "",
              "| Activity | Trials | Refused | Travel (m) |", "|---|---|---|---|"]
    for activity, g in recordings.groupby("activity"):
        lines.append(f"| {activity} | {len(g)} | {(g.refused == 'yes').sum()} | "
                     f"{g.travel_m.min():.2f} to {g.travel_m.max():.2f} |")
    lines += ["", "## Walking trials under both calibrations (mean over subjects)", "",
              "| Arm | Subjects | Trials | Joint angles, board (deg) | human (deg) | "
              "Markers, board (mm) | human (mm) | human, frame refitted (mm) |",
              "|---|---|---|---|---|---|---|---|"]
    for arm, g in both.groupby("arm"):
        s = g.groupby("subject").mean(numeric_only=True)
        lines.append(f"| {arm} | {len(s)} | {len(g)} | {s.causal_rmse_mean_board.mean():.2f} | "
                     f"{s.causal_rmse_mean_human.mean():.2f} | "
                     f"{s.causal_marker_mm_board.mean():.1f} | "
                     f"{s.causal_marker_mm_human.mean():.1f} | {s.refitted_marker_mm.mean():.1f} |")
    lines += ["", "Markers are compared in the mocap frame through one rigid transform per session, "
              "fitted on the five-camera arm: under the checkerboard calibration, or refitted "
              "under the human-pose calibration (last column)."]
    return "\n".join(lines) + "\n"
