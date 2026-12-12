"""Replay a recorded front-end fixture through the current per-frame chain.

The chain below is the offline loop of ``scripts/python/core/run_pipeline.py``
written out with the same public functions, in the same order and with the same
arguments, minus display, saving and timing:

    reconstruct_3d -> reference-camera-to-world transform -> MarkerFilter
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
from rtcosmik.front_end.nlf.estimator import Views  # noqa: E402
from rtcosmik.triangulation.triangulation import reconstruct_3d  # noqa: E402
from rtcosmik.filtering.iir import MarkerFilter  # noqa: E402
from rtcosmik.pipeline.solver import HumanSolver  # noqa: E402

LOGGER = logging.getLogger(__name__)

DEFAULT_FIXTURE_DIR = REPO_ROOT / "data" / "fixtures" / "sample_2112_RobotWelding"


def fixture_dir():
    """Where the fixture is read from; ``RTCOSMIK_FIXTURE_DIR`` overrides."""
    return Path(os.environ.get("RTCOSMIK_FIXTURE_DIR", DEFAULT_FIXTURE_DIR))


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
        yield Views(keypoints, poses3d, uncertainties, valid_cam_ids)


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
    projections = frontend["projections"]
    world_R1_cam = frontend["world_R1_cam"]
    world_T1_cam = frontend["world_T1_cam"]

    marker_filter = MarkerFilter(len(settings.marker_names), settings)
    solver = HumanSolver(settings, gender=subject["gender"], height=subject["height"],
                         weight=subject["weight"], logger=LOGGER)
    first_sample = True

    out = {"frame": [], "fused": [], "markers": [], "q": []}
    for frame, views in enumerate(load_views(frontend)):
        p3d = reconstruct_3d(views, projections)
        if len(p3d) == 0:
            continue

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
