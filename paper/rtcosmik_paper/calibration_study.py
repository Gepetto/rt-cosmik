"""Calibration from a walking person, and the sensitivity to the extrinsics, on COMFI (Section S-III).

The extrinsics of cameras 2, 4 and 6 relative to camera 0 are estimated with the
toolbox's human-pose calibration (``rtcosmik.calibration.human``) from each
participant's walking recordings, and compared with the dataset calibration. The six
evaluation tasks are then replayed under that calibration, and under the dataset
calibration with cameras 2, 4 and 6 turned or moved at random (``PERTURBATIONS``),
camera 0 keeping its dataset world pose throughout.
"""
import shutil
import zlib
from pathlib import Path

import numpy as np

from rtcosmik_paper import comfi

CAMERAS = [0, 2, 4, 6]
#: The camera next to camera 0; the two others face them across the workspace.
ADJACENT = 2
#: The calibration recording, and a second walk to calibrate from.
WALKS = ("CircularWalking", "StraightWalking")
HUMAN = "calib_human"
#: Perturbations of the dataset extrinsics: tag -> (rotation in degrees, shift in metres).
PERTURBATIONS = {"rot_0.5": (0.5, 0.0), "rot_1": (1.0, 0.0), "rot_2": (2.0, 0.0),
                 "rot_5": (5.0, 0.0), "shift_10": (0.0, 0.010), "shift_20": (0.0, 0.020),
                 "shift_50": (0.0, 0.050), "shift_100": (0.0, 0.100)}
PARTICIPANTS = sorted(p for fold in comfi.FOLDS for p in fold)


def rotation_angle(R):
    """Angle of a rotation matrix, in degrees."""
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def pose_errors(estimated, reference):
    """Errors of one camera's pose relative to the reference camera.

    Both are ``(R, T)`` with ``p_camera = R @ p_reference + T``. Returns the
    rotation error (deg), the error on the camera's position (mm), the baseline
    (m), the error on its length (%) and on its direction (deg).
    """
    (R, T), (R_ref, T_ref) = estimated, reference
    T, T_ref = np.asarray(T, float).reshape(3), np.asarray(T_ref, float).reshape(3)
    centre, centre_ref = -R.T @ T, -R_ref.T @ T_ref
    baseline = float(np.linalg.norm(centre_ref))
    cosine = centre @ centre_ref / (np.linalg.norm(centre) * baseline)
    return {"rotation_deg": rotation_angle(R @ R_ref.T),
            "position_mm": 1e3 * float(np.linalg.norm(centre - centre_ref)),
            "baseline_m": baseline,
            "length_pct": 100 * (float(np.linalg.norm(centre)) / baseline - 1),
            "direction_deg": float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))}


def _unit(rng):
    vector = rng.normal(size=3)
    return vector / np.linalg.norm(vector)


def perturbed(R, T, angle_deg, shift_m, rng):
    """A camera's world pose turned by ``angle_deg`` and moved by ``shift_m``, in random directions."""
    import cv2 as cv
    turn = cv.Rodrigues(_unit(rng) * np.radians(angle_deg))[0]
    return turn @ np.asarray(R, float), np.asarray(T, float).reshape(3) + shift_m * _unit(rng)


def reference_poses(dataset, participant):
    """Each camera's pose relative to camera 0 in the dataset calibration."""
    from rtcosmik.camera.cam_utils import load_camera_parameters
    rotations, translations = load_camera_parameters(Path(dataset) / "cam_params" / participant, CAMERAS)[3:]
    return [(R, T.reshape(3)) for R, T in zip(rotations, translations)]


def _with_intrinsics(root, dataset, participant):
    """An empty calibration folder holding the dataset intrinsics; returns them as (K, D)."""
    from rtcosmik.camera.cam_utils import intrinsics_path, load_cam_params
    source = Path(dataset) / "cam_params" / participant
    shutil.rmtree(root, ignore_errors=True)
    for camera in CAMERAS:
        target = Path(intrinsics_path(root, camera))
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(intrinsics_path(source, camera), target)
    return [load_cam_params(intrinsics_path(source, c)) for c in CAMERAS]


def _dataset_world(dataset, participant, camera):
    from rtcosmik.camera.cam_utils import cam_to_world_path, load_cam_to_world
    R, T = load_cam_to_world(cam_to_world_path(Path(dataset) / "cam_params" / participant, camera))
    return np.asarray(R), np.asarray(T).reshape(3)


def write_human_calibration(root, dataset, participant, poses):
    """Dataset intrinsics and world pose of camera 0, the other cameras placed by ``poses``."""
    from rtcosmik.calibration.files import save_relative_poses, save_world_pose
    intrinsics = _with_intrinsics(root, dataset, participant)
    save_relative_poses(poses, intrinsics, CAMERAS, str(root))
    save_world_pose(*_dataset_world(dataset, participant, CAMERAS[0]), CAMERAS[0], str(root))


def calibrate(dataset, walks, views, out):
    """Extrinsics from each participant's walks and their errors; which recordings are refused.

    ``walks``: the recorded views of the walking recordings (``<participant>/<walk>.npz``);
    ``views``: those of the evaluation trials, which a calibration should refuse as too
    static. Writes ``<out>/cam_params/<participant>`` (from the circular walk) and
    returns the rows of ``geometry.csv`` and ``recordings.csv``.
    """
    from rtcosmik.calibration import human
    geometry, recordings = [], []
    for participant in PARTICIPANTS:
        reference = reference_poses(dataset, participant)
        paths = [Path(walks) / participant / f"{task}.npz" for task in WALKS]
        for path in paths + sorted((Path(views) / participant).glob("*.npz")):
            poses3d = np.load(path)["poses3d"]
            row = dict(participant=participant, task=path.stem, frames=len(poses3d),
                       travel_m=round(human.travel(poses3d[:, 0]), 3), refused="")
            recordings.append(row)
            try:
                result = human.calibrate(poses3d)
            except human.DegenerateRecording:
                row["refused"] = "yes"
                continue
            if path.stem == WALKS[0]:
                write_human_calibration(Path(out) / "cam_params" / participant, dataset, participant,
                                        result.poses)
            for index in range(1, len(CAMERAS)):
                errors = pose_errors(result.poses[index], reference[index])
                geometry.append(dict(participant=participant, task=path.stem, camera=CAMERAS[index],
                                     residual_mm=round(1e3 * result.residual_m[index], 1),
                                     **{k: round(v, 3) for k, v in errors.items()}))
    return geometry, recordings


def perturbed_calibration(out, dataset, participant, task, tag):
    """The dataset calibration with cameras 2, 4 and 6 perturbed; seeded per trial."""
    from rtcosmik.calibration.files import save_world_pose
    angle, shift = PERTURBATIONS[tag]
    rng = np.random.default_rng(zlib.crc32(f"{participant}/{task}/{tag}".encode()))
    root = Path(out) / "perturbed" / tag / participant / task
    _with_intrinsics(root, dataset, participant)
    for camera in CAMERAS:
        R, T = _dataset_world(dataset, participant, camera)
        if camera != CAMERAS[0]:
            R, T = perturbed(R, T, angle, shift, rng)
        save_world_pose(R, T, camera, str(root))
    return root


def replay_trial(job):
    """Pool worker: one evaluation trial under each of ``tags``; returns the scored rows.

    ``job``: ``(dataset, views_root, reference_root, out, participant, task, tags, published)``.
    The trial's NLF views are fused on cameras 0, 2, 4 and 6, as in NLF-3D, under the
    human calibration (``HUMAN``) or a perturbed dataset calibration.
    """
    dataset, views_root, reference_root, out, participant, task, tags, published = job
    from rtcosmik.config_loader import settings
    from rtcosmik_paper import thorax
    from rtcosmik_paper.arms import FIELDS
    from rtcosmik_paper.landmarks import MOCAP_DROPPED, kept, write_trial_landmarks
    from rtcosmik_paper.replay import replay
    from rtcosmik_paper.scoring import score_run
    formula = thorax.select(published)
    out = Path(out)
    landmark_dir = out / "landmarks" / participant / task
    rows = []
    try:
        write_trial_landmarks(Path(views_root) / participant / f"{task}.npz", landmark_dir,
                              list(settings.marker_names))
        for tag in tags:
            row = dict.fromkeys(FIELDS, "") | {"configuration": tag, "participant": participant, "task": task,
                                               "cameras": "-".join(map(str, CAMERAS))}
            try:
                cam_dir = (out / "cam_params" / participant if tag == HUMAN
                           else perturbed_calibration(out, dataset, participant, task, tag))
                run_dir = out / "runs" / participant / task / tag
                statuses = replay(landmark_dir, dataset, participant, task, CAMERAS, run_dir, settings,
                                  formula, cam_dir=cam_dir)
                row["frames"] = sum(n for status, n in statuses.items() if status != "LOST")
                row.update(score_run(run_dir, Path(reference_root) / participant / task,
                                     comfi.clock_offset(participant, task), settings,
                                     kept(settings.marker_names, MOCAP_DROPPED)))
                row["status"] = "ok"
            except Exception as exc:
                row["status"] = f"{type(exc).__name__}: {exc}"[:300]
            rows.append(row)
    finally:
        shutil.rmtree(landmark_dir, ignore_errors=True)
    return rows


def report(geometry, recordings, baseline, results, hand=None):
    """Markdown: geometry, refusals, and errors under each calibration.

    ``geometry``, ``recordings``: data frames of :func:`calibrate`'s rows. ``baseline``:
    the scores under the dataset calibration (NLF-3D, cameras 0, 2, 4 and 6);
    ``results``: ``{tag: scores}`` under each other calibration; ``hand``: the pooled
    hand-distance rows, ``arm`` ``"dataset"`` for the dataset calibration.
    """
    geometry = geometry.assign(pair=np.where(geometry.camera == ADJACENT, "adjacent", "opposite"))
    lines = ["# Human-pose calibration on COMFI", "",
             "Extrinsics from each participant's walking recording (NLF with the participant's "
             "out-of-fold map, camera 0 as reference), against the dataset calibration; then the "
             "six evaluation tasks replayed under them and under perturbed dataset extrinsics, "
             "camera 0 keeping its dataset world pose. Produced by `paper/scripts/calibration.py`.", "",
             "## Extrinsics against the dataset calibration (median, quartiles, maximum)", "",
             "| Recording | Pair | Cameras | Baseline (m) | Rotation (deg) | Position (mm) | "
             "Length, absolute error (%) |", "|---|---|---|---|---|---|---|"]

    def spread(values):
        q1, q2, q3 = np.percentile(values, [25, 50, 75])
        return f"{q2:.2f} ({q1:.2f}, {q3:.2f}; {np.max(values):.2f})"
    for (task, pair), g in geometry[geometry.task.isin(WALKS)].groupby(["task", "pair"]):
        lines.append(f"| {task} | {pair} | {len(g)} | {g.baseline_m.median():.2f} | "
                     f"{spread(g.rotation_deg)} | {spread(g.position_mm)} | {spread(g.length_pct.abs())} |")
    lines += ["", "## Recordings refused", "", "| Recording | Trials | Refused | Travel (m) |", "|---|---|---|---|"]
    for task, g in recordings.groupby("task"):
        lines.append(f"| {task} | {len(g)} | {(g.refused == 'yes').sum()} | "
                     f"{g.travel_m.min():.2f} to {g.travel_m.max():.2f} |")
    columns = ["causal_rmse_mean", "causal_marker_mm"]
    lines += ["", "## Evaluation tasks under each calibration (mean over participants)", "",
              "| Calibration | Trials | Joint angles (deg) | Difference (deg, mean; largest "
              "participant) | Markers (mm) | Worst participant (mm) |", "|---|---|---|---|---|---|"]
    for tag, frame in [("dataset", baseline)] + list(results.items()):
        both = frame[frame.status == "ok"].merge(baseline, on=["participant", "task"], suffixes=("", "_ref"))
        mean = both.groupby("participant")[columns + [c + "_ref" for c in columns]].mean()
        difference = mean.causal_rmse_mean - mean.causal_rmse_mean_ref
        lines.append(f"| {tag} | {len(both)} | {mean.causal_rmse_mean.mean():.2f} | "
                     f"{difference.mean():+.3f}; {difference.abs().max():.2f} | "
                     f"{mean.causal_marker_mm.mean():.1f} | {mean.causal_marker_mm.max():.0f} |")
    if hand is not None:
        hand = hand[hand.task == "all"]
        lines += ["", "## Hand-to-robot distance on the robot tasks", "",
                  "| Calibration | Hand | Trials | Bias (mm) | SD (mm) | 95th pct. of abs. error "
                  "(mm) | Missed at 300 mm (%) | False alarms at 300 mm (%) |",
                  "|---|---|---|---|---|---|---|---|"]
        for _, r in hand.iterrows():
            lines.append(f"| {r.arm} | {r.hand} | {r.trials} | {r.causal_bias_mm:+.1f} | "
                         f"{r.causal_sd_mm:.1f} | {r.causal_abs_p95_mm:.1f} | "
                         f"{r.causal_300mm_missed_pct:.2f} | {r.causal_300mm_false_alarm_pct:.2f} |")
    return "\n".join(lines) + "\n"
