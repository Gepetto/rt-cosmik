"""The second dataset's runs: the cameras synchronised, the reference, and NLF-3D with 5, 3 and 2 cameras.

Every subject is calibrated on the static trial, then every dynamic trial starts
from that calibration (``HumanSolver.start_trial``): the toolbox's fusion, filter and
inverse kinematics, as in the toolbox's pipeline, with the paper's settings at 60 Hz.
Run folders are written in the toolbox's output format, ``Frame`` counting the
synchronised rows from 1.
"""
import json
import logging
import warnings
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import numpy as np

from rtcosmik_paper import opencap as oc
from rtcosmik_paper.landmarks import PARITY_DROPPED, kept, to_world, with_stand_ins

REFERENCE = "mocap_reference"
LOGGER = logging.getLogger("opencap")


def calibration_folder(dataset, out, subject, session):
    """A session's cameras in COMFI's calibration layout, written once."""
    folder = Path(out) / "calibration" / subject / f"Session{session}"
    if not (folder / "intrinsics").is_dir():
        oc.write_calibration(Path(dataset) / subject, session, folder)
    return folder


def anthropometry(subject_dir):
    """``(height m, weight kg, gender "m" or "f")`` from a subject's metadata."""
    import yaml
    meta = yaml.safe_load((Path(subject_dir) / "sessionMetadata.yaml").read_text())
    return float(meta["height_m"]), float(meta["mass_kg"]), str(meta["sex"])[0]


def done(run_dir):
    path = Path(run_dir) / "run_info.json"
    return path.exists() and "frames" in json.loads(path.read_text())


def views_path(views_root, out, subject, trial):
    """A trial's views: synchronised ones for a dynamic trial, the recorded clip's for the static."""
    if trial == oc.STATIC:
        return Path(views_root) / subject / f"{trial}.npz"
    return Path(out) / "synced" / subject / f"{trial}.npz"


def world_landmarks(poses, calibration):
    """Per-camera landmarks (F, C, M, 3) taken from each camera's frame to the world."""
    world = []
    for camera, projection in enumerate(np.asarray(calibration.projections)):
        in_reference = (poses[:, camera] - projection[:, 3]) @ projection[:, :3]
        world.append(in_reference @ np.asarray(calibration.world_R).T + np.asarray(calibration.world_T))
    return np.stack(world, 1)


def far_view_mask(views_file, cam_dir, cameras):
    """``(F, C)`` the views of ``cameras`` that hold someone else, decided on all five recorded cameras."""
    from rtcosmik.calibration import Calibration
    with np.load(views_file) as data:
        recorded = [int(c) for c in data["cameras"]]
        poses = data["poses3d"].astype(float)
    world = world_landmarks(poses, Calibration.load(cam_dir, recorded))
    far = oc.far_views(world, oc.OPENCAP["far_view_m"])
    return far[:, [recorded.index(c) for c in cameras]]


def fused_markers(views_file, cam_dir, cameras, settings, far):
    """``[(row, (M, 3) world landmarks)]`` of the rows some view saw, ``far`` views left out.

    The toolbox's fusion, in the reference camera's frame, then the world transform
    with the published runs' arithmetic (rtcosmik_paper.landmarks.to_world).
    """
    from rtcosmik.calibration import Calibration
    from rtcosmik.front_end import Views
    from rtcosmik.fusion import Fusion
    with np.load(views_file) as data:
        recorded = [int(c) for c in data["cameras"]]
        rows = [recorded.index(c) for c in cameras]
        K, P, S = data["keypoints"][:, rows].copy(), data["poses3d"][:, rows].copy(), data["uncertainties"][:, rows].copy()
    K[far], P[far], S[far] = np.nan, np.nan, np.nan
    calibration = Calibration.load(cam_dir, list(cameras))
    fusion = Fusion(replace(calibration, world_R=np.eye(3), world_T=np.zeros(3)), P.shape[2], settings.fusion)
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


def solve_trial(solver, frames, run_dir, names, settings, extra=None):
    """Start the calibrated solver on a trial's first frame, solve the rest, write the run folder.

    ``frames``: ``[(row, {landmark: (3,) position})]``; ``names``: the landmarks written.
    """
    from rtcosmik.saver.csv_saver import CSVSaver
    from rtcosmik_paper.runs import write_run_info
    run_dir = Path(run_dir)
    saver = CSVSaver(str(run_dir), markers_header=["Frame"] + list(names),
                     joint_angles_header=list(settings.joint_angles_names))
    start_residual = None
    for index, (frame, mks) in enumerate(frames):
        full = with_stand_ins(mks)
        if index == 0:
            q = solver.start_trial(full)
            start_residual = solver.fit_residual(q, full) * 1000
        else:
            q = solver.solve(full)
        row = OrderedDict([("Frame", frame + 1)])
        for name in names:
            row.update({f"{name}_{a}": float(v) for a, v in zip("xyz", mks[name])})
        saver.save_markers(row)
        saver.save_joint_angles(OrderedDict(zip(settings.joint_angles_names, (float(v) for v in q))))
    saver.close()
    write_run_info(run_dir, settings, extra.pop("thorax", None) if extra else None,
                   extra or {}, frames=len(frames), start_residual_mm=start_residual)


def sync_subject(job):
    """Synchronise the cameras of each dynamic trial and set its clock on the mocap's.

    Writes ``<out>/synced/<subject>/<trial>.npz``: the recording with one instant per
    row, cut to the mocap trial, with the mocap time of each row.
    """
    from rtcosmik.calibration import Calibration
    from rtcosmik.config_loader import settings
    dataset, views_root, out, subject = job
    settings = oc.dataset_settings(settings)
    choice = oc.OPENCAP
    names = kept(settings.marker_names, PARITY_DROPPED)
    common = [n for n in names if n in oc.MARKERS and n not in oc.STATIC_ONLY]
    subject_dir = Path(dataset) / subject
    count = 0
    for trial in oc.trials(subject_dir):
        raw = Path(views_root) / subject / f"{trial.name}.npz"
        synced = views_path(views_root, out, subject, trial.name)
        if synced.exists():
            continue
        data = dict(np.load(raw))
        clip = json.loads(raw.with_suffix(".json").read_text())
        margin = clip["margin_frames"][0]
        cameras = [int(c) for c in data["cameras"]]
        world = world_landmarks(data["poses3d"].astype(float),
                                Calibration.load(calibration_folder(dataset, out, subject, trial.session), cameras))
        # Offsets from the clip itself, without the views that hold a bystander, centred on
        # the body, so that a view's depth error along a walk is not read as a lag; the
        # median keeps a bystander out of the clock too.
        on_subject = np.where(oc.far_views(world, choice["far_view_m"])[:, :, None, None], np.nan, world)
        on_subject = on_subject - on_subject.mean(axis=2, keepdims=True)
        offsets = oc.camera_offsets(on_subject[margin:margin + clip["clip_frames"]],
                                    choice["max_camera_lag_frames"])
        world, first = oc.align_cameras(world, offsets)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # rows no camera saw
            fused = np.nanmedian(world, axis=1)[:, [names.index(n) for n in common]]
        mocap_times = oc.read_trc(oc.trc_path(subject_dir, trial.name))[0]
        mocap = oc.reference_markers(oc.trc_path(subject_dir, trial.name))
        mocap = np.stack([mocap[n] for n in common], 1)
        nominal = (first - margin) / settings.fs
        offset, residual = oc.clock_offset(
            fused, settings.fs, mocap_times, mocap,
            search=(nominal + choice["clock_search_s"][0], nominal + choice["clock_search_s"][1]))
        times = np.arange(len(fused)) / settings.fs + offset
        keep = (times >= mocap_times[0]) & (times <= mocap_times[-1])
        for key in ("keypoints", "poses3d", "uncertainties"):
            data[key] = oc.align_cameras(data[key], offsets)[0][keep]
        synced.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(synced, times=times[keep], **data)
        synced.with_suffix(".json").write_text(json.dumps(
            {"camera_offsets_frames": offsets.tolist(), "clock_offset_s": offset,
             "clock_offset_from_nominal_s": offset - nominal, "residual_mm": residual * 1000,
             "far_views_share": oc.far_views(world[keep], choice["far_view_m"]).mean(0).tolist(),
             "frames": int(keep.sum()), "mocap_s": float(mocap_times[-1] - mocap_times[0])}))
        count += 1
    return subject, count


def reference_subject(job):
    """The reference runs of one subject: calibrated on the static mocap, one run per dynamic trial."""
    from rtcosmik.config_loader import settings
    from rtcosmik.pipeline.solver import HumanSolver
    from rtcosmik_paper import thorax
    dataset, out, subject, published = job
    formula = thorax.select(published)
    settings = oc.dataset_settings(settings, reference=True)
    subject_dir = Path(dataset) / subject
    todo = [t for t in oc.trials(subject_dir) if not done(Path(out) / "runs" / subject / t.name / REFERENCE)]
    if not todo:
        return subject, 0
    height, weight, gender = anthropometry(subject_dir)
    solver = HumanSolver(settings, gender=gender, height=height, weight=weight, logger=logging.getLogger("solve"))
    static = oc.reference_markers(oc.trc_path(subject_dir, oc.STATIC))
    q = solver.calibrate(with_stand_ins({name: np.nanmedian(xyz, axis=0) for name, xyz in static.items()}))
    oc.require_standing(settings.joint_angles_names, q)
    tracked = list(settings.keys_to_track_list)
    for trial in todo:
        run_dir = Path(out) / "runs" / subject / trial.name / REFERENCE
        times = np.load(views_path(None, out, subject, trial.name))["times"]
        markers = oc.reference_markers(oc.trc_path(subject_dir, trial.name), at=times)
        frames = [(f, {n: markers[n][f] for n in tracked}) for f in range(len(times))]
        frames = [(f, m) for f, m in frames if all(np.isfinite(v).all() for v in m.values())]
        solve_trial(solver, frames, run_dir, tracked, settings,
                    {"thorax": formula, "subject": subject, "trial": trial.name, "source": "motion capture",
                     "calibration": oc.STATIC})
        np.save(run_dir / "frame_times.npy", times)
    return subject, len(todo)


def replay_arm(job):
    """One camera configuration on one subject: calibrated on its own static landmarks, one run per dynamic trial."""
    from rtcosmik.config_loader import settings
    from rtcosmik.filtering.iir import MarkerFilter
    from rtcosmik.pipeline.solver import HumanSolver
    from rtcosmik_paper import thorax
    dataset, views_root, out, subject, tag, published = job
    formula = thorax.select(published)
    settings = oc.dataset_settings(settings)
    names = kept(settings.marker_names, PARITY_DROPPED)
    cameras = list(oc.ARMS[tag])
    subject_dir = Path(dataset) / subject
    todo = [t for t in oc.trials(subject_dir) if not done(Path(out) / "runs" / subject / t.name / tag)]
    if not todo:
        return subject, tag, 0
    static_views = views_path(views_root, out, subject, oc.STATIC)
    static_dir = calibration_folder(dataset, out, subject, oc.session_of(subject_dir, oc.STATIC))
    static = fused_markers(static_views, static_dir, cameras, settings,
                           far_view_mask(static_views, static_dir, cameras))
    posture = np.median([points for _, points in static], axis=0)
    height, weight, gender = anthropometry(subject_dir)
    solver = HumanSolver(settings, gender=gender, height=height, weight=weight, logger=logging.getLogger("solve"))
    q = solver.calibrate(with_stand_ins(dict(zip(names, posture))))
    oc.require_standing(settings.joint_angles_names, q)
    for trial in todo:
        run_dir = Path(out) / "runs" / subject / trial.name / tag
        views = views_path(views_root, out, subject, trial.name)
        cam_dir = calibration_folder(dataset, out, subject, trial.session)
        far = far_view_mask(views, cam_dir, cameras)
        marker_filter = MarkerFilter(len(names), settings)
        frames = [(frame, dict(zip(names, marker_filter(points))))
                  for frame, points in fused_markers(views, cam_dir, cameras, settings, far)]
        solve_trial(solver, frames, run_dir, names, settings,
                    {"thorax": formula, "subject": subject, "trial": trial.name, "cameras": cameras,
                     "calibration": oc.STATIC, "far_views_share": far.mean(0).tolist()})
    return subject, tag, len(todo)
