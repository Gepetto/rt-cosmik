"""The reference: COMFI's motion-capture markers through the toolbox's own model and inverse kinematics.

COMFI publishes joint angles from its own model. Scoring against them would mix
two things: how well the landmarks were estimated, and how two biomechanical models
read the same markers. Every estimate is therefore scored against the same markers
put through *this* model and solver, which leaves only what the estimate did.

COMFI names its markers as the toolbox does, except the face: motion capture has a
head band instead. Its right and left markers stand for the ears; ``Head`` is the
band's centroid raised to the top of the head, by a height fitted on each fold's
other participants. The three face landmarks with no counterpart are not tracked.
Nothing is filtered: the markers are what the estimate's noise is measured against.

The computations are those that made the published reference.
"""
import csv
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

from rtcosmik_paper import comfi
from rtcosmik_paper.landmarks import with_stand_ins

#: The four markers of the head band.
HEAD_BAND = ("FHD", "BHD", "LHD", "RHD")
#: Band markers that stand for a face landmark directly, at about ear height.
HEAD_DIRECT = {"REar": "RHD", "LEar": "LHD"}
#: Height of Head above the band's centroid, per fold (fitted on the fold's other participants).
HEAD_RAISE_M = (0.0793, 0.0773, 0.0834, 0.0793, 0.0806, 0.0791)
MM_TO_M = 1e-3


def head_raise(participant):
    """Height of Head above the band's centroid for a participant, from their fold."""
    return HEAD_RAISE_M[comfi.fold_of(participant)]


def band_up(band):
    """Unit normal of the head band, towards the top of the head."""
    up = np.cross(np.subtract(band["FHD"], band["BHD"]), np.subtract(band["LHD"], band["RHD"]))
    return up / np.linalg.norm(up, axis=-1, keepdims=True)


def load_mocap_markers(mocap_dir, marker_names, raise_m):
    """One trial's markers, in metres, for the names of ``marker_names`` the trial has.

    Returns:
        (names, array): the names found, and an ``(F, M, 3)`` array, NaN where a marker dropped out.
    """
    with open(Path(mocap_dir) / "markers_trajectories.csv") as handle:
        rows = list(csv.reader(handle))
    header, body = rows[0], rows[1:]
    index = {name: i for i, name in enumerate(header)}

    def columns_for(source):
        axes = [index.get(f"{source}_{a}[mm]") for a in "XYZ"]
        return None if any(a is None for a in axes) else axes

    band = {name: columns_for(name) for name in HEAD_BAND}
    have_band = all(v is not None for v in band.values())
    names, columns = [], []
    for name in marker_names:
        if name == "Head":
            if have_band:
                names.append(name)
                columns.append(None)
            continue
        axes = columns_for(HEAD_DIRECT.get(name, name))
        if axes is not None:
            names.append(name)
            columns.append(axes)

    def value(row, column):
        raw = row[column]
        return float(raw) * MM_TO_M if raw not in ("", "nan") else np.nan

    data = np.empty((len(body), len(names), 3))
    for f, row in enumerate(body):
        for m, axes in enumerate(columns):
            if axes is None:
                xyz = {n: [value(row, c) for c in band[n]] for n in HEAD_BAND}
                data[f, m] = np.mean(list(xyz.values()), axis=0) + raise_m * band_up(xyz)
            else:
                data[f, m] = [value(row, c) for c in axes]
    return names, data


def build_reference(dataset, participant, task, out_dir, settings, thorax="published"):
    """Write the trial's reference run to ``out_dir``, in the toolbox's output format.

    ``settings`` track the reference's 32 landmarks (``paper/settings/comfi_mocap.py``).
    A frame where a tracked marker dropped out is skipped, as the reference always
    did: nothing is interpolated. ``markers.csv`` holds the markers solved for, with
    ``Frame`` counting the video's frames from 1, as the toolbox's offline runs do.

    Returns:
        int: the frames solved.
    """
    import logging
    from rtcosmik.pipeline.solver import HumanSolver
    from rtcosmik.saver.csv_saver import CSVSaver

    out_dir = Path(out_dir)
    raise_m = head_raise(participant)
    names, data = load_mocap_markers(Path(dataset) / "mocap" / "aligned" / participant / task,
                                     settings.keys_to_track_list, raise_m)
    missing = [n for n in settings.keys_to_track_list if n not in names]
    if missing:
        raise ValueError(f"{participant}/{task}: the motion capture lacks {', '.join(missing)}")
    height, weight, gender = comfi.subject(dataset, participant)
    solver = HumanSolver(settings, gender=gender, height=height, weight=weight,
                         logger=logging.getLogger("reference"))
    saver = CSVSaver(str(out_dir), markers_header=["Frame"] + names,
                     joint_angles_header=list(settings.joint_angles_names))
    solved, started = 0, time.perf_counter()
    for frame in range(len(data)):
        row = data[frame]
        if not np.isfinite(row).all():
            continue
        q = solver.solve(with_stand_ins(dict(zip(names, row))))
        markers = OrderedDict([("Frame", frame + 1)])
        for name, xyz in zip(names, row):
            markers.update({f"{name}_{a}": float(v) for a, v in zip("xyz", xyz)})
        saver.save_markers(markers)
        saver.save_joint_angles(OrderedDict(zip(settings.joint_angles_names, (float(v) for v in q))))
        solved += 1
    saver.close()
    from rtcosmik_paper.runs import write_run_info
    write_run_info(out_dir, settings, thorax, {"participant": participant, "task": task,
                                               "source": "motion capture", "head_raise_m": raise_m},
                   frames=solved, seconds=time.perf_counter() - started)
    return solved


def run_job(job):
    """Pool worker: ``(dataset, participant, task, out_root, published)`` -> a summary row."""
    dataset, participant, task, out_root, published = job
    from rtcosmik.config_loader import settings
    from rtcosmik_paper import thorax
    row = {"participant": participant, "task": task}
    try:
        formula = thorax.select(published)
        row["frames"] = build_reference(dataset, participant, task, Path(out_root) / participant / task,
                                        settings, formula)
        row["status"] = "ok"
    except Exception as exc:
        row["status"] = f"{type(exc).__name__}: {exc}"[:300]
    return row
