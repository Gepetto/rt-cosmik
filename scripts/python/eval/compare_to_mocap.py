#!/usr/bin/env python3
r"""Compare one or more pipeline runs against reference mocap.

Runs are given as LABEL=DIRECTORY; the reference is a mocap trial directory.
Everything is plain CSV in the reference's own column naming, so this works for
any dataset in that format.

    compare_to_mocap.py --reference COMFI/mocap/aligned/1012/Lifting \
        1cam=output/1012/Lifting/1cam_mhe_fatrop \
        2cam=output/1012/Lifting/2cam_mhe_fatrop \
        4cam=output/1012/Lifting/4cam_mhe_fatrop \
        --plots output/1012/eval_Lifting --viewer

The runs are time-aligned to the mocap first, then compared joint by joint and
marker by marker, and on their posture REBA (rtcosmik.ergonomics.reba), each
relative to its own neutral posture over its first 0.5 s. --plots writes the
figures and the error table, --viewer replays every modality as a posed human
model, with its REBA score, on a timeline. A modality keeps the same colour and
label in every output.
"""
import argparse
import csv
import json
import logging
import math
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[3] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np

from rtcosmik.ergonomics.reba import ANGLES as REBA_ANGLES, LANDMARKS as REBA_LANDMARKS
from rtcosmik.ergonomics.reba import RISK_NAMES, trial as reba_trial

LOGGER = logging.getLogger("compare_to_mocap")

LINEAR_SUFFIX = "[m]"
ANGULAR_SUFFIX = "[rad]"
FREEFLYER_PREFIX = "Freeflyer"
SYNC_MAX_LAG = 120                    # frames searched either way, 3 s at 40 Hz
FS = 40                               # Hz, for a run without run_info.json
MODEL_OPACITY = 0.55                  # so overlapping bodies stay readable

# One palette for every output: a modality keeps its colour in the tables, the
# figures and the 3D view. The reference is always the same neutral dark.
REFERENCE_COLOUR = (0.15, 0.15, 0.15)
MODALITY_PALETTE = [
    (0.13, 0.47, 0.85),   # blue
    (0.94, 0.52, 0.13),   # orange
    (0.22, 0.68, 0.34),   # green
    (0.78, 0.24, 0.68),   # magenta
    (0.85, 0.75, 0.15),   # gold
    (0.35, 0.75, 0.80),   # cyan
]


def modality_colour(index):
    return MODALITY_PALETTE[index % len(MODALITY_PALETTE)]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _resolve(path, *filenames):
    """Accept a trial directory or a CSV file; try each candidate filename."""
    path = Path(path)
    if path.is_file():
        return path
    if path.is_dir():
        for name in filenames:
            candidate = path / name
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"None of {list(filenames)} found in {path}")
    raise FileNotFoundError(f"No such file or directory: {path}")


def _number(cell):
    """A CSV cell as a float; a blank or a word (a frame's status) is NaN."""
    try:
        return float(cell)
    except ValueError:
        return math.nan


def _read_table(path):
    """Read a CSV into (header, array), blanks and words becoming NaN."""
    with open(path) as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = [[_number(v) for v in row] for row in reader]
    return header, np.array(rows, dtype=float).reshape(len(rows), len(header))


def load_run(path, joints=None):
    """Load one run or reference: joint angles, markers and any provenance;
    a run with hands, its fingers' angles too (``fingers``, (n, 40), NaN where
    the IK did not fit them; None without).

    Args:
        joints: the joint angle columns to keep, in this order, such as the
            reference's; None keeps every column. A run's files also hold frame
            counters, each frame's status and its timings (docs/outputs.md).

    Raises:
        ValueError: a column of ``joints`` is not in the run.
    """
    from rtcosmik.human_model.hand_chain import FINGER_ANGLES

    run = {"path": Path(path)}
    header, values = _read_table(_resolve(path, "joint_angles.csv"))
    run["fingers"] = (values[:, [header.index(name) for name in FINGER_ANGLES]]
                      if set(FINGER_ANGLES) <= set(header) else None)
    if joints is not None:
        absent = [name for name in joints if name not in header]
        if absent:
            raise ValueError(f"{path} has no joint angle columns {absent}")
        values = values[:, [header.index(name) for name in joints]]
        header = list(joints)
    run["joint_header"], run["joint_values"] = header, values

    try:
        marker_path = _resolve(path, "markers.csv", "markers_trajectories.csv")
        if marker_path.name == "markers_trajectories.csv":
            suffixes, scale = ("_X[mm]", "_Y[mm]", "_Z[mm]"), 0.001
        else:
            suffixes, scale = ("_x", "_y", "_z"), 1.0
        header, values = _read_table(marker_path)
        index = {name: i for i, name in enumerate(header)}
        names = sorted({n[: -len(suffixes[0])] for n in header
                        if n.endswith(suffixes[0])})
        run["markers"] = {n: values[:, [index[n + s] for s in suffixes]] * scale
                          for n in names}
    except FileNotFoundError:
        run["markers"] = {}

    info_path = Path(path) / "run_info.json" if Path(path).is_dir() else None
    run["info"] = json.load(open(info_path)) if info_path and info_path.is_file() else {}
    return run


# ---------------------------------------------------------------------------
# Time synchronisation
# ---------------------------------------------------------------------------

def estimate_lag(run, reference, max_lag=SYNC_MAX_LAG):
    """Frames the run trails the reference by, from the correlation of all their
    joint angles, each about its mean: whatever moves tells it, the legs of a
    walk or the arms of a person who stands.

    Returns (lag, correlation). A positive lag means run frame ``i + lag``
    lines up with reference frame ``i``.
    """
    shared = [name for name in run["joint_header"]
              if name.endswith(ANGULAR_SUFFIX) and name in reference["joint_header"]]
    if not shared:
        return 0, float("nan")
    n = min(len(run["joint_values"]), len(reference["joint_values"]))
    a, b = (entry["joint_values"][:n, [entry["joint_header"].index(name) for name in shared]]
            for entry in (run, reference))

    best_lag, best_score = 0, -np.inf
    max_lag = min(max_lag, n - n // 2)      # half of the frames at least
    for lag in range(-max_lag, max_lag + 1):
        x, y = (a[lag:], b[:n - lag]) if lag >= 0 else (a[:n + lag], b[-lag:])
        # The frames both have: a LOST one has no angles.
        both = np.isfinite(x).all(axis=1) & np.isfinite(y).all(axis=1)
        if not both.any():
            continue
        x, y = x[both] - x[both].mean(axis=0), y[both] - y[both].mean(axis=0)
        denominator = np.linalg.norm(x) * np.linalg.norm(y)
        if denominator <= 0:
            continue
        score = float(np.sum(x * y) / denominator)
        if score > best_score:
            best_lag, best_score = lag, score
    return best_lag, best_score


def apply_lag(run, reference, lag):
    """Trim a run and the reference so index 0 refers to the same instant."""
    run_start = max(0, lag)
    ref_start = max(0, -lag)
    length = min(len(run["joint_values"]) - run_start,
                 len(reference["joint_values"]) - ref_start)
    if length <= 0:
        return run, reference

    def cut(entry, start):
        out = dict(entry)
        out["joint_values"] = entry["joint_values"][start:start + length]
        out["markers"] = {n: v[start:start + length] for n, v in entry["markers"].items()}
        for name in ("reba", "fingers"):
            if entry.get(name) is not None:
                out[name] = entry[name][start:start + length]
        return out

    return cut(run, run_start), cut(reference, ref_start)


# ---------------------------------------------------------------------------
# Human model
# ---------------------------------------------------------------------------

def build_human_model(info, hands=False):
    """Rebuild the model a run solved on: RT-COSMIK's human, as calibrated.

    The subject comes from the run, and the calibrated joint placements it
    recorded are applied on top, so the body shown is the one the IK used rather
    than a nominal one built from height and weight alone. With ``hands``, the
    body with its hands' chains, sized as the IK sizes them, and drawn with
    them (:func:`~rtcosmik.human_model.hand_chain.with_hands`).
    """
    import example_robot_data as robex

    subject = info.get("subject") or {}
    robot = robex.human.HumanLoader(
        height=subject.get("height", 1.80),
        weight=subject.get("weight", 75.0),
        gender=subject.get("gender", "m"),
    ).robot
    model = robot.model

    placements = info.get("joint_placements")
    names = info.get("joint_names")
    if placements and names and len(names) == model.njoints:
        for index, (name, translation) in enumerate(zip(names, placements)):
            if name == model.names[index]:
                model.jointPlacements[index].translation = np.asarray(
                    translation, dtype=float)

    if hands:
        from rtcosmik.human_model.hand_chain import with_hands
        model, visual_model = with_hands(model, subject.get("height", 1.80), subject.get("weight", 75.0),
                                         subject.get("gender", "m"))
        return model, robot.collision_model, visual_model
    return model, robot.collision_model, robot.visual_model


def quaternion_matrix(x, y, z, w):
    """Rotation matrix from a quaternion given in (x, y, z, w) order."""
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not norm:
        return np.eye(3)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def freeflyer_to_model_frame(q, root_rotation):
    """Express a free-flyer given in world axes in a model's rotated root frame.

    The reference reports its pelvis pose in world axes, while RT-COSMIK's human
    model places its root joint with a fixed rotation. Rotating the free-flyer
    into that frame lets the same body be posed from either source, so what is
    left on screen is the difference in the joint angles.
    """
    import pinocchio as pin

    rotation = np.asarray(root_rotation, dtype=float)
    out = np.array(q, dtype=float)
    out[0:3] = rotation.T @ np.asarray(q[0:3], dtype=float)
    quaternion = pin.Quaternion(rotation.T @ quaternion_matrix(*q[3:7]))
    out[3:7] = [quaternion.x, quaternion.y, quaternion.z, quaternion.w]
    return out


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def _trim(a, b):
    n = min(len(a), len(b))
    return a[:n], b[:n]


def _best_fit_rotation(P, Q):
    """Rotation minimising |R @ P - Q| over corresponding rows (Kabsch)."""
    U, _, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def compare_joint_angles(run, reference):
    """Per-DoF error. Returns (rows, freeflyer_info)."""
    header, est = run["joint_header"], run["joint_values"]
    ref_header, ref = reference["joint_header"], reference["joint_values"]
    if header != ref_header:
        raise ValueError(
            "Joint angle columns differ.\n"
            f"  only in run      : {[c for c in header if c not in ref_header]}\n"
            f"  only in reference: {[c for c in ref_header if c not in header]}")
    est, ref = _trim(est, ref)

    translation_cols = [i for i, n in enumerate(header)
                        if n.startswith(FREEFLYER_PREFIX) and n.endswith(LINEAR_SUFFIX)]
    quaternion_cols = [i for i, n in enumerate(header) if "quaternion" in n.lower()]

    freeflyer = {}
    est = est.copy()
    if len(translation_cols) == 3:
        # The two models may place their root joint differently (RT-COSMIK's
        # human model carries a fixed base rotation, the reference does not), so
        # the free-flyer is only comparable once expressed in a common frame.
        recorded = run.get("info", {}).get("root_placement_rotation")
        P, Q = est[:, translation_cols], ref[:, translation_cols]
        valid = np.isfinite(P).all(1) & np.isfinite(Q).all(1)
        if recorded is not None:
            R, source = np.asarray(recorded, dtype=float), "model root placement"
        elif valid.sum() >= 3:
            R = _best_fit_rotation(P[valid] - P[valid].mean(0), Q[valid] - Q[valid].mean(0))
            source = "fitted to the data"
        else:
            R, source = np.eye(3), "none"
        est[:, translation_cols] = (R @ P.T).T
        freeflyer = {
            "rotation_deg": math.degrees(math.acos(
                max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))),
            "source": source,
        }
        if len(quaternion_cols) == 4:
            angles = []
            for qe, qr in zip(est[:, quaternion_cols], ref[:, quaternion_cols]):
                if np.isfinite(qe).all() and np.isfinite(qr).all():
                    relative = (R @ quaternion_matrix(*qe)).T @ quaternion_matrix(*qr)
                    angles.append(math.degrees(math.acos(
                        max(-1.0, min(1.0, (np.trace(relative) - 1) / 2)))))
            freeflyer["orientation_deg"] = float(np.mean(angles)) if angles else math.nan

    rows = []
    for index, name in enumerate(header):
        if index in quaternion_cols:
            continue
        difference = est[:, index] - ref[:, index]
        if name.endswith(ANGULAR_SUFFIX):
            # Wrap to (-180, 180] so a rollover is not counted as a huge error.
            difference = (np.degrees(difference) + 180.0) % 360.0 - 180.0
            unit = "deg"
        elif name.endswith(LINEAR_SUFFIX):
            unit = "m"
        else:
            unit = ""
        difference = difference[np.isfinite(difference)]
        if difference.size:
            rows.append({"name": name, "unit": unit,
                         "rmse": float(np.sqrt((difference ** 2).mean())),
                         "mae": float(np.abs(difference).mean())})
    return rows, freeflyer


def compare_markers(run, reference):
    """Per-marker Euclidean error in metres."""
    rows = []
    for name in sorted(set(run["markers"]) & set(reference["markers"])):
        est, ref = _trim(run["markers"][name], reference["markers"][name])
        valid = np.isfinite(est).all(1) & np.isfinite(ref).all(1)
        if not valid.any():
            continue
        error = np.linalg.norm(est[valid] - ref[valid], axis=1)
        rows.append({"name": name, "mean": float(error.mean()),
                     "median": float(np.median(error)),
                     "p95": float(np.percentile(error, 95))})
    return rows


# ---------------------------------------------------------------------------
# Posture REBA
# ---------------------------------------------------------------------------

def posture_reba(run, fs):
    """A run's or reference's posture REBA score and risk level per frame, (N, 2),
    relative to its own neutral posture over its whole trial; None without the
    joint angles or landmarks REBA reads. Computed before the time alignment,
    so that the neutral posture is each one's own first frames."""
    header = run["joint_header"]
    if not (set(REBA_ANGLES.values()) <= set(header) and set(REBA_LANDMARKS) <= set(run["markers"])):
        return None
    joints = {name: run["joint_values"][:, header.index(name)] for name in REBA_ANGLES.values()}
    scores = reba_trial(joints, run["markers"], fs)
    return np.column_stack([scores["reba"], scores["risk"]])


def weighted_kappa(confusion):
    """Linear-weighted Cohen's kappa of a confusion matrix of counts."""
    total = confusion.sum()
    if total == 0:
        return float("nan")
    observed = confusion / total
    expected = np.outer(observed.sum(1), observed.sum(0))
    i, j = np.indices(confusion.shape)
    weights = np.abs(i - j) / (len(confusion) - 1)
    chance = (weights * expected).sum()
    return float(1 - (weights * observed).sum() / chance) if chance > 0 else float("nan")


def compare_reba(run, reference):
    """Agreement of a run's posture REBA with the reference's, over the frames
    both score: score error, share of frames at the same risk level, and the
    linear-weighted kappa of the risk levels; None if no frame is shared."""
    if run.get("reba") is None or reference.get("reba") is None:
        return None
    est, ref = _trim(run["reba"], reference["reba"])
    both = np.isfinite(est).all(1) & np.isfinite(ref).all(1)
    if not both.any():
        return None
    est, ref = est[both], ref[both]
    confusion = np.zeros((len(RISK_NAMES),) * 2, int)
    np.add.at(confusion, (ref[:, 1].astype(int), est[:, 1].astype(int)), 1)
    error = est[:, 0] - ref[:, 0]
    return {"frames": int(both.sum()), "mae": float(np.abs(error).mean()),
            "rmse": float(np.sqrt((error ** 2).mean())),
            "same_risk_pct": float(100 * (est[:, 1] == ref[:, 1]).mean()),
            "kappa": weighted_kappa(confusion), "run_mean": float(est[:, 0].mean()),
            "reference_mean": float(ref[:, 0].mean())}


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _print_table(title, row_names, columns, values, unit, width=34):
    print(f"\n{title}")
    header = f"{'':{width}}" + "".join(f"{label:>12}" for label in columns)
    print(header)
    print("-" * len(header))
    for name in row_names:
        line = f"{name:{width}.{width}}"
        for label in columns:
            value = values.get((label, name))
            line += (f"{value:>12.2f}" if value is not None and np.isfinite(value)
                     else f"{'-':>12}")
        print(line)
    print("-" * len(header))
    for stat, function in (("mean", np.mean), ("median", np.median)):
        line = f"{stat:{width}}"
        for label in columns:
            column = [values[(label, n)] for n in row_names
                      if values.get((label, n)) is not None
                      and np.isfinite(values[(label, n)])]
            line += f"{function(column):>12.2f}" if column else f"{'-':>12}"
        print(line + (f"   {unit}" if stat == "median" else ""))


def report(results, reference_label):
    labels = [label for label, _ in results]

    joint_names = [r["name"] for r in results[0][1]["joints"] if r["unit"] == "deg"]
    joint_values = {(label, r["name"]): r["rmse"]
                    for label, data in results for r in data["joints"]}
    _print_table(f"Joint angle RMSE vs {reference_label}", joint_names,
                 labels, joint_values, "deg")

    linear_names = [r["name"] for r in results[0][1]["joints"] if r["unit"] == "m"]
    if linear_names:
        linear_values = {(label, r["name"]): r["rmse"] * 1000.0
                         for label, data in results for r in data["joints"]}
        _print_table("Free-flyer translation RMSE (aligned to the reference frame)",
                     linear_names, labels, linear_values, "mm")
        print()
        for label, data in results:
            ff = data.get("freeflyer") or {}
            if ff:
                print(f"  {label:8} root frame rotation removed: "
                      f"{ff['rotation_deg']:6.2f} deg ({ff['source']});  "
                      f"root orientation error: "
                      f"{ff.get('orientation_deg', float('nan')):.2f} deg")

    if any(data["markers"] for _, data in results):
        marker_names = [r["name"] for r in results[0][1]["markers"]]
        marker_values = {(label, r["name"]): r["mean"] * 1000.0
                         for label, data in results for r in data["markers"]}
        _print_table("Marker position error, mean per marker", marker_names,
                     labels, marker_values, "mm")

    print("\nSummary")
    print(f"  {'run':10}{'joints mean':>13}{'markers mean':>15}"
          f"{'lag':>8}{'cameras':>9}")
    for label, data in results:
        angular = [r["rmse"] for r in data["joints"] if r["unit"] == "deg"]
        markers = [r["mean"] * 1000.0 for r in data["markers"]]
        cameras = data.get("info", {}).get("num_cameras", "-")
        marker_text = f"{np.mean(markers):.1f} mm" if markers else "-"
        lag = data.get("lag")
        lag_text = f"{lag:+d}" if lag is not None else "-"
        print(f"  {label:10}{np.mean(angular):>9.2f} deg{marker_text:>15}"
              f"{lag_text:>8}{str(cameras):>9}")

    if any(data.get("reba") for _, data in results):
        print("\nPosture REBA, each relative to its own neutral posture (its first 0.5 s)")
        print(f"  {'run':10}{'frames':>8}{'mean abs. error':>17}{'same risk level':>17}"
              f"{'weighted kappa':>16}{'mean, run / reference':>24}")
        for label, data in results:
            r = data.get("reba")
            if r:
                print(f"  {label:10}{r['frames']:>8}{r['mae']:>17.2f}{r['same_risk_pct']:>16.1f}%"
                      f"{r['kappa']:>16.2f}{r['run_mean']:>14.2f} / {r['reference_mean']:.2f}")
            else:
                print(f"  {label:10}   no frame scored by both")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _bar_chart(axes, names, results, lookup, colours, xlabel, title,
               mean_names=None):
    """Grouped horizontal bars, with an overall mean at the top.

    `mean_names` restricts what the mean averages, so a summary row such as the
    free-flyer can be charted without being folded into it.
    """
    mean_names = list(names if mean_names is None else mean_names)
    rows = ["MEAN (all)"] + list(names)
    y = np.arange(len(rows))
    height = 0.8 / len(results)
    for i, (label, data) in enumerate(results):
        table = lookup(data)
        values = [table.get(n, np.nan) for n in names]
        finite = [table.get(n, np.nan) for n in mean_names]
        finite = [v for v in finite if np.isfinite(v)]
        axes.barh(y + i * height, [np.mean(finite) if finite else np.nan] + values,
                  height=height, label=label, color=colours[i])
    axes.set_yticks(y + 0.4 - height / 2)
    axes.set_yticklabels(rows, fontsize=8)
    # Set the aggregate apart from the per-item rows it summarises.
    axes.get_yticklabels()[0].set_fontweight("bold")
    axes.axhline(0.8, color="0.4", lw=1.0, ls="--")
    axes.invert_yaxis()
    axes.set_xlabel(xlabel)
    axes.set_title(title)
    axes.legend(title="modality")
    axes.grid(axis="x", alpha=0.3)


def write_plots(results, reference, out_dir, reference_label, colours):
    """Write PNG figures summarising the comparison."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    joint_names = [r["name"] for r in results[0][1]["joints"] if r["unit"] == "deg"]
    short = [n.replace("[rad]", "").replace("_", " ") for n in joint_names]
    ORIENTATION = "Freeflyer orientation"

    def joint_lookup(data):
        table = {r["name"]: r["rmse"] for r in data["joints"]}
        table[ORIENTATION] = (data.get("freeflyer") or {}).get(
            "orientation_deg", np.nan)
        return table

    rows = joint_names + [ORIENTATION]
    figure, axes = plt.subplots(figsize=(13, max(6, 0.26 * (len(rows) + 2))))
    _bar_chart(axes, rows, results, joint_lookup, colours,
               "RMSE vs reference mocap (deg)",
               f"Joint angle error per degree of freedom  ({reference_label})",
               mean_names=joint_names)
    axes.set_yticklabels(["MEAN (all joints)"] + short + [ORIENTATION], fontsize=8)
    axes.get_yticklabels()[0].set_fontweight("bold")
    figure.tight_layout()
    path = out_dir / "joint_angle_rmse.png"
    figure.savefig(path, dpi=130); plt.close(figure); written.append(path)

    if any(data["markers"] for _, data in results):
        marker_names = [r["name"] for r in results[0][1]["markers"]]
        TRANSLATION = "Freeflyer translation"

        def marker_lookup(data):
            table = {r["name"]: r["mean"] * 1000.0 for r in data["markers"]}
            linear = [r["rmse"] * 1000.0 for r in data["joints"] if r["unit"] == "m"]
            table[TRANSLATION] = float(np.mean(linear)) if linear else np.nan
            return table

        rows = marker_names + [TRANSLATION]
        figure, axes = plt.subplots(figsize=(13, max(6, 0.26 * (len(rows) + 2))))
        _bar_chart(axes, rows, results, marker_lookup, colours,
                   "error vs mocap (mm)",
                   f"Marker position error  ({reference_label})",
                   mean_names=marker_names)
        axes.set_yticklabels(["MEAN (all markers)"] + marker_names + [TRANSLATION],
                             fontsize=8)
        axes.get_yticklabels()[0].set_fontweight("bold")
        figure.tight_layout()
        path = out_dir / "marker_error.png"
        figure.savefig(path, dpi=130); plt.close(figure); written.append(path)

        figure, axes = plt.subplots(figsize=(9, 5))
        series = []
        for label, data in results:
            errors = []
            for name in [r["name"] for r in data["markers"]]:
                est, ref = _trim(data["markers_raw"][name], reference["markers"][name])
                valid = np.isfinite(est).all(1) & np.isfinite(ref).all(1)
                errors.append(np.linalg.norm(est[valid] - ref[valid], axis=1) * 1000.0)
            series.append(np.concatenate(errors) if errors else np.array([]))
        boxes = axes.boxplot(series, tick_labels=[l for l, _ in results],
                             showfliers=False, patch_artist=True)
        for patch, colour in zip(boxes["boxes"], colours):
            patch.set_facecolor(colour); patch.set_alpha(0.65)
        axes.set_ylabel("3D marker error (mm)")
        axes.set_title(f"Distribution of marker error  ({reference_label})")
        axes.grid(axis="y", alpha=0.3)
        figure.tight_layout()
        path = out_dir / "marker_error_distribution.png"
        figure.savefig(path, dpi=130); plt.close(figure); written.append(path)

    # The free-flyer on its own, since its translation and its orientation
    # cannot share an axis with each other or with the joint angles.
    linear_names = [r["name"] for r in results[0][1]["joints"] if r["unit"] == "m"]
    if linear_names:
        figure, (left, right) = plt.subplots(
            1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})

        short_linear = [n.replace("Freeflyer_", "").replace("[m]", "")
                        for n in linear_names]
        y = np.arange(len(linear_names) + 1)
        height = 0.8 / len(results)
        for i, (label, data) in enumerate(results):
            table = {r["name"]: r["rmse"] * 1000.0 for r in data["joints"]}
            values = [table.get(n, np.nan) for n in linear_names]
            finite = [v for v in values if np.isfinite(v)]
            left.barh(y + i * height, [np.mean(finite) if finite else np.nan] + values,
                      height=height, label=label, color=colours[i])
        left.set_yticks(y + 0.4 - height / 2)
        left.set_yticklabels(["MEAN"] + short_linear, fontsize=9)
        left.get_yticklabels()[0].set_fontweight("bold")
        left.axhline(0.8, color="0.4", lw=1.0, ls="--")
        left.invert_yaxis()
        left.set_xlabel("translation RMSE vs mocap (mm)")
        left.set_title("Free-flyer translation")
        left.legend(title="modality", fontsize=8)
        left.grid(axis="x", alpha=0.3)

        for i, (label, data) in enumerate(results):
            angle = (data.get("freeflyer") or {}).get("orientation_deg", np.nan)
            right.barh([i * height], [angle], height=height,
                       label=label, color=colours[i])
        right.set_yticks([0.4 - height / 2])
        right.set_yticklabels(["orientation"], fontsize=9)
        right.invert_yaxis()
        right.set_xlabel("orientation error vs mocap (deg)")
        right.set_title("Free-flyer orientation")
        right.grid(axis="x", alpha=0.3)

        figure.suptitle(f"Free-flyer error  ({reference_label})")
        figure.tight_layout()
        path = out_dir / "freeflyer_error.png"
        figure.savefig(path, dpi=130); plt.close(figure); written.append(path)

    # Every joint angle over time, each panel captioned with its own error.
    columns = 3
    rows = int(math.ceil(len(joint_names) / columns))
    figure, grid = plt.subplots(rows, columns, figsize=(6.2 * columns, 2.3 * rows),
                                squeeze=False)
    ref_index = {n: i for i, n in enumerate(reference["joint_header"])}
    for position, name in enumerate(joint_names):
        axes = grid[position // columns][position % columns]
        axes.plot(np.degrees(reference["joint_values"][:, ref_index[name]]),
                  color=REFERENCE_COLOUR, lw=1.5, label="mocap", zorder=5)
        captions = []
        for i, (label, data) in enumerate(results):
            index = {n: j for j, n in enumerate(data["joint_header"])}[name]
            axes.plot(np.degrees(data["joint_values"][:, index]),
                      lw=1.0, alpha=0.85, color=colours[i], label=label)
            rmse = {r["name"]: r["rmse"] for r in data["joints"]}.get(name, float("nan"))
            captions.append(f"{label} {rmse:.1f}")
        axes.set_title(f"{name.replace('[rad]', '').replace('_', ' ')}\n"
                       f"RMSE  " + "   ".join(captions) + "  deg", fontsize=8)
        axes.tick_params(labelsize=7)
        axes.grid(alpha=0.3)
    for empty in range(len(joint_names), rows * columns):
        grid[empty // columns][empty % columns].axis("off")
    grid[0][0].legend(fontsize=7, ncol=len(results) + 1)
    figure.suptitle(f"Joint angle trajectories vs mocap  ({reference_label})",
                    fontsize=13)
    figure.tight_layout(rect=(0, 0, 1, 0.99))
    path = out_dir / "joint_angle_trajectories.png"
    figure.savefig(path, dpi=110); plt.close(figure); written.append(path)

    return written


# ---------------------------------------------------------------------------
# Replay in the viewer
# ---------------------------------------------------------------------------

def replay(page, results, reference, colours):
    """Put every modality on a page, on a timeline to play and look back through.

    Every source is drawn as a posed human model, tinted with the colour it has
    everywhere else, the reference in near-black; its markers in the same
    colour; and its posture REBA score plotted. Each run is drawn on the body
    it solved on (``run_info.json``); the reference on the first run's, since
    its joint angles are the same degrees of freedom in the same order. A run
    with hands is drawn with its fingers, a hand not seen keeping its last,
    and FAH's joints smaller than the landmarks, as the run's viewer draws
    them. Returns the timeline, or None when there is nothing to show.
    """
    from rtcosmik.hands.stream import HAND_MARKERS
    from rtcosmik.viewer.live_view import HANDS_SIZE
    from rtcosmik.viewer.page import Body, held_fingers
    from rtcosmik.viewer.run_view import add_plot, plot
    from rtcosmik.viewer.timeline import Timeline

    sources = [("mocap", reference, REFERENCE_COLOUR)]
    for (label, data), colour in zip(results, colours):
        sources.append((label, data, colour))
    lengths = [len(d["markers"][next(iter(d["markers"]))])
               for _, d, _ in sources if d.get("markers")]
    if not lengths:
        print("  Nothing to display: no markers found.")
        return None
    end = min(lengths)
    fps = float(results[0][1].get("info", {}).get("fps") or FS)

    reference_info = results[0][1].get("info") or {}
    bodies = {}
    for label, data, colour in sources:
        info = reference_info if label == "mocap" else (data.get("info") or {})
        fingers = None if label == "mocap" else data.get("fingers")
        try:
            model, _, visual_model = build_human_model(info, hands=fingers is not None)
            body = Body(page.server.scene, f"/bodies/{label}", model, visual_model,
                        rgba=(*colour, MODEL_OPACITY))
            # Only the reference's free flyer needs rotating into the model's root frame.
            root = (np.asarray(model.jointPlacements[1].rotation, dtype=float)
                    if label == "mocap" else None)
            # Each frame's fingers, held in frame order: a jump shows what playing does.
            held = None
            if fingers is not None:
                held = []
                for row in fingers:
                    held.append(held_fingers(row, held[-1] if held else None))
            bodies[label] = (body, root, held)
        except Exception as exc:
            print(f"  Could not build the model for {label}: {exc}")

    print(f"  {'modality':10}{'colour (RGB)':24}{'markers':>9}{'model':>8}{'lag':>7}")
    for label, data, colour in sources:
        lag = data.get("lag")
        print(f"  {label:10}{str(tuple(round(c, 2) for c in colour)):24}"
              f"{len(data.get('markers') or {}):>9}"
              f"{('yes' if label in bodies else 'no'):>8}"
              f"{(f'{lag:+d}' if lag is not None else '-'):>7}")

    def draw(frame, _):
        with page.server.atomic():
            for label, data, colour in sources:
                markers = data.get("markers") or {}
                if markers:
                    rgb = [round(255 * c) for c in colour]
                    names = sorted(name for name in markers if name not in HAND_MARKERS)
                    page.set_points(label, [markers[name][frame] for name in names], rgb, size=0.022)
                    if HAND_MARKERS[0] in markers:
                        page.set_points(f"{label}_hands", [markers[name][frame] for name in HAND_MARKERS],
                                        rgb, size=HANDS_SIZE)
                values = data.get("joint_values")
                if label not in bodies or values is None or frame >= len(values):
                    continue
                body, to_root_frame, held = bodies[label]
                q = np.asarray(values[frame], dtype=float)
                if to_root_frame is not None:
                    q = freeflyer_to_model_frame(q, to_root_frame)
                fingers = None if held is None else held[frame]
                if len(q) + (0 if fingers is None else len(fingers)) == body.model.nq \
                        and np.isfinite(q).all():
                    body.pose(q, fingers)

    # The page opens 3 m from the person.
    markers = next(data["markers"] for _, data, _ in sources if data.get("markers"))
    person = np.nanmean([values[0] for values in markers.values()], axis=0)
    if np.isfinite(person).all():
        page.server.initial_camera.position = tuple(person + [2.0, 2.0, 0.8])
        page.server.initial_camera.look_at = tuple(person)

    timeline = Timeline(page, fps, draw, follow=False)
    for frame in range(end):
        timeline.add(frame, None)
    scored = [(label, data["reba"], colour) for label, data, colour in sources
              if data.get("reba") is not None]
    if scored:
        scores = np.full((end, len(scored)), np.nan)
        for column, (_, values, _) in enumerate(scored):
            count = min(end, len(values))
            scores[:count, column] = np.asarray(values)[:count, 0]
        plot(add_plot(page.server.gui, "posture REBA score", [label for label, _, _ in scored],
                      ["#%02x%02x%02x" % tuple(round(255 * c) for c in colour)
                       for _, _, colour in scored], height=220),
             np.arange(end) / fps, scores)
    timeline.go(0)
    return timeline


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", metavar="LABEL=DIR",
                        help="Runs to compare; a bare path is labelled by its directory name")
    parser.add_argument("--reference", required=True,
                        help="Reference mocap trial directory")
    parser.add_argument("--plots", default=None, metavar="DIR",
                        help="Write the figures and the error table to this directory")
    parser.add_argument("--viewer", action="store_true",
                        help="Replay every modality as a posed human model in the viewer, "
                             "on a timeline")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    reference = load_run(args.reference)
    reference_label = Path(args.reference).name

    loaded = []
    for spec in args.runs:
        label, _, path = spec.partition("=")
        if not path:
            path, label = label, Path(label).name
        loaded.append((label, load_run(path, joints=reference["joint_header"])))

    # Each relative to its own neutral posture, so before the time alignment.
    fs = next((run["info"]["fps"] for _, run in loaded if run["info"].get("fps")), FS)
    reference["reba"] = posture_reba(reference, fs)
    for _, run in loaded:
        run["reba"] = posture_reba(run, fs)

    # The cameras are synchronised with each other but not with the mocap, so
    # one common offset covers them all. Estimate it per run from the joint angles
    # and use the median, which is robust to a run whose correlation is poor.
    print("Time alignment (joint angles correlation)")
    estimates = []
    for label, run in loaded:
        run_lag, score = estimate_lag(run, reference)
        estimates.append(run_lag)
        print(f"  {label:10}{run_lag:+5d} frames   correlation {score:.3f}")
    lag = int(np.median(estimates)) if estimates else 0
    print(f"  applying a common lag of {lag:+d} frames to every modality")

    results = []
    for label, run in loaded:
        aligned_run, aligned_reference = apply_lag(run, reference, lag)
        joints, freeflyer = compare_joint_angles(aligned_run, aligned_reference)
        results.append((label, {
            "joints": joints, "freeflyer": freeflyer,
            "markers": compare_markers(aligned_run, aligned_reference),
            "reba": compare_reba(aligned_run, aligned_reference),
            "info": run["info"], "joint_header": aligned_run["joint_header"],
            "joint_values": aligned_run["joint_values"],
            "markers_raw": aligned_run["markers"], "reba_frames": aligned_run.get("reba"),
            "fingers": aligned_run["fingers"], "lag": lag}))
    _, reference = apply_lag(loaded[0][1], reference, lag)

    colours = [modality_colour(i) for i in range(len(results))]
    report(results, reference_label)

    if args.plots:
        print("\nWritten:")
        for path in write_plots(results, reference, args.plots, reference_label, colours):
            print(f"  {path}")
        table = Path(args.plots) / "errors.csv"
        with open(table, "w", newline="") as handle:
            writer = csv.writer(handle)
            # Joints and REBA are scored by RMSE and MAE, markers by their
            # mean and median distance: each number in its own column.
            writer.writerow(["run", "name", "unit", "rmse", "mae", "mean", "median"])
            for label, data in results:
                for row in data["joints"]:
                    writer.writerow([label, row["name"], row["unit"], row["rmse"], row["mae"],
                                     "", ""])
                for row in data["markers"]:
                    writer.writerow([label, row["name"], "m", "", "", row["mean"], row["median"]])
                if data["reba"]:
                    writer.writerow([label, "Posture_REBA", "score", data["reba"]["rmse"],
                                     data["reba"]["mae"], "", ""])
        print(f"  {table}")

    if args.viewer:
        from rtcosmik.viewer.page import Page, keep_open, start_page
        page = start_page(Page, LOGGER)
        if page is None:
            return 1
        display = [(label, {**data, "markers": data["markers_raw"],
                            "reba": data["reba_frames"]})
                   for label, data in results]
        print("\nViewer")
        try:
            if replay(page, display, reference, colours) is not None:
                keep_open(page)
        finally:
            page.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
