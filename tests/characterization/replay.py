"""Replay a recorded front-end fixture through the current per-frame chain.

The chain below is the offline loop of ``scripts/python/core/run_pipeline.py``
written out with the same public functions, in the same order and with the same
arguments, minus display, saving and timing:

    fusion (rtcosmik.fusion, its points left in the reference camera's frame)
    -> reference-camera-to-world transform -> MarkerFilter
    -> HumanSolver.calibrate on the first fused frame, HumanSolver.step after

A frame no view saw fuses to nothing and is skipped, as there. The fixture is
written by ``scripts/python/eval/record_frontend_fixture.py``.
"""
import logging
import os
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from rtcosmik.config_loader import settings  # noqa: E402
from rtcosmik.front_end import Views  # noqa: E402
from rtcosmik.fusion import Fusion  # noqa: E402
from rtcosmik.filtering.iir import MarkerFilter  # noqa: E402
from rtcosmik.calibration import Calibration  # noqa: E402
from rtcosmik.pipeline.solver import HumanSolver  # noqa: E402

LOGGER = logging.getLogger(__name__)

DEFAULT_FIXTURE_DIR = REPO_ROOT / "data" / "fixtures" / "sample_2112_RobotWelding"


def fixture_dir():
    """Where the fixture is read from; ``RTCOSMIK_FIXTURE_DIR`` overrides."""
    return Path(os.environ.get("RTCOSMIK_FIXTURE_DIR", DEFAULT_FIXTURE_DIR))


def write_recorded_landmarks(out):
    """The fixture's recorded NLF output as landmark files, one per camera, for
    ``run_pipeline.py --landmarks``; returns the cameras' ids."""
    import json
    from rtcosmik.front_end.precomputed import write_landmarks

    directory = fixture_dir()
    cameras = json.loads((directory / "meta.json").read_text())["trial"]["cameras"]
    with np.load(directory / "frontend.npz") as data:
        frontend = {key: data[key] for key in data.files}
    for c, camera in enumerate(cameras):
        write_landmarks(out, camera, frontend["poses3d"][:, c], frontend["poses3d_present"][:, c],
                        settings.marker_names, "NLF, recorded (sample fixture)",
                        pixels=frontend["keypoints"][:, c],
                        uncertainties=frontend["uncertainties"][:, c])
    return cameras


def load_views(frontend):
    """Rebuild, for every frame, the exact ``Views`` ``extract_views`` returned."""
    frames, cameras = frontend["valid"].shape
    for f in range(frames):
        keypoints = [frontend["keypoints"][f, c] if frontend["keypoints_present"][f, c] else None
                     for c in range(cameras)]
        poses3d = [frontend["poses3d"][f, c] if frontend["poses3d_present"][f, c] else None
                   for c in range(cameras)]
        uncertainties = (frontend["uncertainties"][f]
                         if frontend["uncertainties_present"][f] else None)
        valid_cam_ids = [int(c) for c in np.flatnonzero(frontend["valid"][f])]
        # Fixtures from format 2 on hold the held views; earlier ones, none.
        held = (tuple(int(c) for c in np.flatnonzero(frontend["held"][f]))
                if "held" in frontend else ())
        yield Views(keypoints, poses3d, uncertainties, valid_cam_ids, held)


def in_reference_frame(frontend):
    """Fusion of the recorded rig, its points left in the reference camera's
    frame (an identity world pose), as the recorded ``fused`` is."""
    return Fusion(Calibration(intrinsics=None, projections=frontend["projections"],
                              world_R=np.eye(3), world_T=np.zeros(3)),
                  len(settings.marker_names))


def fused_in_world(fused, frontend):
    """The recorded ``fused`` frames in the world frame, as the pipeline gives
    them now: ``world_R @ point + world_T``, point by point."""
    world_R, world_T = frontend["world_R1_cam"], frontend["world_T1_cam"]
    return np.asarray([[np.dot(world_R, point) + world_T for point in frame] for frame in fused])


def replay(frontend, subject):
    """Run the chain over every recorded frame.

    Args:
        frontend: the arrays of ``frontend.npz``.
        subject: ``{"height", "weight", "gender"}`` from ``meta.json``.

    Returns:
        dict of arrays over the frames that reached the IK: ``frame`` (0-based
        index into the recording), ``fused`` (reference-camera frame),
        ``markers`` (world frame, filtered, as passed to the IK) and ``q``.
    """
    world_R1_cam = frontend["world_R1_cam"]
    world_T1_cam = frontend["world_T1_cam"]

    marker_filter = MarkerFilter(len(settings.marker_names), settings)
    solver = HumanSolver(settings, gender=subject["gender"], height=subject["height"],
                         weight=subject["weight"], logger=LOGGER)
    first_sample = True

    fusion = in_reference_frame(frontend)
    out = {"frame": [], "fused": [], "markers": [], "q": []}
    for frame, views in enumerate(load_views(frontend)):
        fused = fusion(views)
        if not fused.views:
            continue
        p3d = fused.points

        p3d_in_world = np.array([np.dot(world_R1_cam, point) + world_T1_cam for point in p3d])
        augmented_markers = marker_filter(p3d_in_world)
        mks_dict = dict(zip(settings.marker_names, augmented_markers))

        if first_sample:
            q = solver.calibrate(mks_dict)
            first_sample = False
        else:
            q = solver.step(mks_dict)

        out["frame"].append(frame)
        out["fused"].append(p3d)
        out["markers"].append(augmented_markers)
        out["q"].append(np.array(q, copy=True))
    return {key: np.asarray(value) for key, value in out.items()}
