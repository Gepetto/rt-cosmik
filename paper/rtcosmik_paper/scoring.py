"""Per-trial scores of a run against its reference: causal and aligned error side by side.

The causal error removes only the trial's clock offset (the dataset's timing), so
the pipeline's own lag counts as error; the aligned error removes the lag that
best lines up the knee flexion. Each shoulder is put in the angle branch nearest
the reference's (both branches are the same posture), angle differences are
wrapped, and the degrees of freedom the configuration locks are not scored.

The computations are those that scored the published runs, reading the toolbox's
output files (``Frame`` counting from 1, status columns after the joint angles).
"""
import csv
from pathlib import Path

import numpy as np

from rtcosmik.ik.shoulder_branch import other_branch, wrap

ROW_FIELDS = ["lag", "marker_lag", "sync_r", "causal_rmse_mean", "aligned_rmse_mean",
              "aligned_rmse_median", "causal_bias_abs_mean", "causal_sd_mean", "scored_dof",
              "causal_marker_mm", "aligned_marker_mm", "jitter_deg", "solver_failures",
              "dropped_frames", "violation_pct"]
DOF_FIELDS = ["dof", "causal_rmse_deg", "causal_bias_deg", "causal_sd_deg",
              "aligned_rmse_deg", "aligned_bias_deg", "aligned_sd_deg", "frames"]
#: Cross-correlated to time-align a run with its reference, searched this many frames either way (3 s).
SYNC_SIGNAL = "Knee_Flexion"
SYNC_MAX_LAG = 120
LIMIT_VIOLATION_RAD = 1e-3
SHOULDER_DOF = ("Flexion_Extension", "Abduction_Adduction", "Internal_External_Rotation")


def by_frame(run_dir, joint_names):
    """A run folder's joint angles ``(span, J)`` and markers (name -> ``(span, 3)``), by video frame.

    Row ``i`` is the video's frame ``i`` (counting from 0); NaN where the run has no value.
    """
    run_dir = Path(run_dir)
    with open(run_dir / "joint_angles.csv") as handle:
        header = next(csv.reader(handle))
    angles = np.genfromtxt(run_dir / "joint_angles.csv", delimiter=",", skip_header=1, ndmin=2,
                           usecols=[header.index(name) for name in joint_names])
    with open(run_dir / "markers.csv") as handle:
        header = next(csv.reader(handle))
    table = np.genfromtxt(run_dir / "markers.csv", delimiter=",", skip_header=1, ndmin=2)
    frames = table[:, header.index("Frame")].astype(int) - 1
    span = frames.max() + 1
    q = np.full((span, len(joint_names)), np.nan)
    q[frames] = angles[:len(frames)]
    markers = {}
    for column, name in enumerate(header):
        if name.endswith("_x"):
            markers[name[:-2]] = np.full((span, 3), np.nan)
            markers[name[:-2]][frames] = table[:, column:column + 3]
    return q, markers


def shift(run, reference, lag):
    """Pair run frame ``i + lag`` with reference frame ``i``."""
    if lag >= 0:
        run = run[lag:]
    else:
        reference = reference[-lag:]
    n = min(len(run), len(reference))
    return run[:n], reference[:n]


def joint_lag(names, q, q_ref, max_lag=SYNC_MAX_LAG):
    """Lag maximising the knee-flexion cross-correlation, and that correlation."""
    columns = [i for i, n in enumerate(names) if SYNC_SIGNAL in n]
    a, b = np.nanmean(q[:, columns], 1), np.nanmean(q_ref[:, columns], 1)
    best, score = 0, -np.inf
    for lag in range(-max_lag, max_lag + 1):
        x, y = shift(a, b, lag)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < len(a) // 2:
            continue
        x, y = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
        r = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) or np.inf))
        if r > score:
            best, score = lag, r
    return best, score


def marker_error(markers, ref_markers, lag):
    """Per-frame Euclidean marker errors (m), the markers both have, pooled."""
    errors = []
    for name in set(markers) & set(ref_markers):
        x, y = shift(markers[name], ref_markers[name], lag)
        e = np.linalg.norm(x - y, axis=1)
        errors.append(e[np.isfinite(e)])
    return np.concatenate(errors) if errors else np.array([])


def marker_lag(markers, ref_markers, max_lag=SYNC_MAX_LAG):
    """Lag minimising the mean marker error: before the IK, so the delay-free signal."""
    span = len(next(iter(markers.values())))
    lags = [lag for lag in range(-max_lag, max_lag + 1)
            if marker_error(markers, ref_markers, lag).size > span // 2]
    return min(lags, key=lambda lag: marker_error(markers, ref_markers, lag).mean())


def nearest_branch(triple, reference):
    """``triple`` (3, F) in whichever of its two branches is closer to ``reference``; NaN kept."""
    other = other_branch(triple)
    distance = lambda t: np.sum(wrap(t - reference) ** 2, axis=0)
    return np.where(distance(other) < distance(triple), other, triple)


def match_shoulder_branch(names, q, q_ref):
    """Frame-paired ``q`` with each shoulder in the angle branch nearest the reference's."""
    q = q.copy()
    for side in ("Left", "Right"):
        triple = [names.index(f"{side}_Shoulder_{dof}[rad]") for dof in SHOULDER_DOF
                  if f"{side}_Shoulder_{dof}[rad]" in names]
        if len(triple) == 3:
            q[:, triple] = nearest_branch(q[:, triple].T, q_ref[:, triple].T).T
    return q


def human_model():
    """The toolbox's human model, unscaled: its joints and their limits."""
    import example_robot_data as robex
    return robex.human.HumanLoader(height=1.7, weight=70.0, gender="m").robot.model


def locked_columns(names, locked_joints):
    """Joint-angle column names the configuration locks: held at zero, so not scored."""
    model, columns = human_model(), set()
    for joint in locked_joints:
        if model.existJointName(joint):
            joint = model.joints[model.getJointId(joint)]
            # joint_angles.csv is written in q order, so idx_q indexes its columns.
            columns.update(names[joint.idx_q:joint.idx_q + joint.nq])
    return columns


def errors(q, q_ref, column):
    d = (np.degrees(q[:, column] - q_ref[:, column]) + 180.0) % 360.0 - 180.0
    return d[np.isfinite(d)]


def dropped(q, q_ref):
    """Reference frames the run produced nothing for, up to the end of the reference."""
    have = np.zeros(len(q_ref), bool)
    produced = np.isfinite(q[:len(q_ref)]).any(1)
    have[:len(produced)] = produced
    return int((np.isfinite(q_ref).all(1) & ~have).sum())


def violation_pct(q, columns):
    x = q[:, columns][np.isfinite(q[:, columns]).all(1)]
    model = human_model()
    lo, hi = model.lowerPositionLimit[columns], model.upperPositionLimit[columns]
    beyond = (x < lo - LIMIT_VIOLATION_RAD) | (x > hi + LIMIT_VIOLATION_RAD)
    return float(100 * beyond.any(1).mean()) if len(x) else np.nan


def _window(q, markers, frames):
    """Frames ``first .. last`` (inclusive) of a run's angles and markers."""
    if frames is None:
        return q, markers
    rows = slice(frames[0], frames[1] + 1)
    return q[rows], {name: xyz[rows] for name, xyz in markers.items()}


def score_trial(run_dir, reference_dir, clock_offset, settings, landmarks=None, unscored=(),
                max_lag=SYNC_MAX_LAG, frames=None, marker_frame=None):
    """Score one run folder against its reference folder.

    Returns:
        (row, dofs): a :data:`ROW_FIELDS` dict, and one :data:`DOF_FIELDS` dict per scored DoF.

    ``landmarks``: the landmarks the marker errors compare (default: those both runs
    have). ``unscored`` names further joint columns left out, ``max_lag`` bounds the lag
    search (frames), ``frames`` restricts scoring to ``(first, last)``, and
    ``marker_frame`` is the ``(R, t)`` taking the run's markers into the reference's frame.
    """
    names = list(settings.joint_angles_names)
    q, markers = by_frame(run_dir, names)
    q_ref, ref_markers = by_frame(reference_dir, names)
    if landmarks is not None:
        markers = {name: xyz for name, xyz in markers.items() if name in landmarks}
        ref_markers = {name: xyz for name, xyz in ref_markers.items() if name in landmarks}
    if marker_frame is not None:
        R, t = (np.asarray(a, float) for a in marker_frame)
        markers = {name: xyz @ R.T + t for name, xyz in markers.items()}
    q, markers = _window(q, markers, frames)
    q_ref, ref_markers = _window(q_ref, ref_markers, frames)
    lag, sync_r = joint_lag(names, q, q_ref, max_lag)
    locked = locked_columns(names, settings.locked_joints) | set(unscored)
    scored = [i for i, n in enumerate(names) if n.endswith("[rad]") and n not in locked
              and "quaternion" not in n.lower()]

    paired = {}
    for kind, offset in (("causal", clock_offset), ("aligned", lag)):
        run, reference = shift(q, q_ref, offset)
        paired[kind] = match_shoulder_branch(names, run, reference), reference
    dofs = []
    for i in scored:
        row = {"dof": names[i].replace("[rad]", "")}
        for kind in ("causal", "aligned"):
            d = errors(*paired[kind], i)
            row.update({f"{kind}_rmse_deg": float(np.sqrt((d ** 2).mean())),
                        f"{kind}_bias_deg": float(d.mean()), f"{kind}_sd_deg": float(d.std())})
        row["frames"] = int(np.isfinite(q[:, i]).sum())
        dofs.append(row)

    written = np.isfinite(q).any(1)
    mean = lambda key: round(float(np.mean([d[key] for d in dofs])), 3)
    marker_mm = lambda offset: round(float(marker_error(markers, ref_markers, offset).mean()) * 1000, 2)
    return {
        "lag": lag - clock_offset,
        "marker_lag": marker_lag(markers, ref_markers, max_lag) - clock_offset,
        "sync_r": round(sync_r, 4),
        "causal_rmse_mean": mean("causal_rmse_deg"), "aligned_rmse_mean": mean("aligned_rmse_deg"),
        "aligned_rmse_median": round(float(np.median([d["aligned_rmse_deg"] for d in dofs])), 3),
        "causal_bias_abs_mean": round(float(np.mean([abs(d["causal_bias_deg"]) for d in dofs])), 3),
        "causal_sd_mean": mean("causal_sd_deg"), "scored_dof": len(dofs),
        "causal_marker_mm": marker_mm(clock_offset), "aligned_marker_mm": marker_mm(lag),
        "jitter_deg": round(float(np.nanmedian(np.degrees(np.abs(np.diff(q[:, scored], axis=0))))), 4),
        "solver_failures": recorded_failures(run_dir) + int((written & ~np.isfinite(q).all(1)).sum()),
        "dropped_frames": dropped(q, q_ref),
        "violation_pct": round(violation_pct(q, scored), 3),
    }, dofs


def recorded_failures(run_dir):
    """The solver failures a run recorded in its ``run_info.json`` (0 if none)."""
    import json
    path = Path(run_dir) / "run_info.json"
    return int(json.loads(path.read_text()).get("solver_failures", 0)) if path.exists() else 0


def score_run(run_dir, reference_dir, clock_offset, settings, landmarks=None):
    """:func:`score_trial`, also writing the per-DoF scores to ``run_dir/per_dof.csv``."""
    row, dofs = score_trial(run_dir, reference_dir, clock_offset, settings, landmarks)
    with open(Path(run_dir) / "per_dof.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DOF_FIELDS)
        writer.writeheader()
        writer.writerows(dofs)
    return row
