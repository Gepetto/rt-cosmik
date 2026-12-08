"""The live path's precision change when it moved onto FramePipeline (ticket 04).

Until then the live loop cast the fused landmarks to float32 before the world
transform (``p3d_np = torch.from_numpy(p3d).to(dtype=torch.float32)``); the
offline loop, and FramePipeline, stay in float64. This replays the recorded
sample through that former live expression and bounds how far its markers and
joint angles were from the float64 reference, so the change is measured, not
assumed. The float64 transform was also the faster one: 37 us against 184 us
per frame for 43 landmarks (CPU benchmark, 2026-12-08).
"""
import json

import numpy as np
import pytest
import torch

from replay import fixture_dir, load_views

from rtcosmik.config_loader import settings
from rtcosmik.filtering.iir import MarkerFilter
from rtcosmik.pipeline.solver import HumanSolver
from rtcosmik.triangulation.triangulation import reconstruct_3d

MARKERS_ATOL = 1e-6  # m
Q_ATOL = 1e-5        # rad for joint angles, m for the free-flyer translation


def _former_live_chain(frontend, subject):
    """The live loop's chain before ticket 04, float32 cast included."""
    projections = frontend["projections"]
    world_R1_cam, world_T1_cam = frontend["world_R1_cam"], frontend["world_T1_cam"]
    marker_filter = MarkerFilter(len(settings.marker_names), settings)
    solver = HumanSolver(settings, gender=subject["gender"], height=subject["height"],
                         weight=subject["weight"])
    markers, qs, first = [], [], True
    for views in load_views(frontend):
        p3d = reconstruct_3d(views, projections)
        if len(p3d) == 0:
            continue
        p3d_np = torch.from_numpy(p3d).to(dtype=torch.float32)
        p3d_in_world = np.array([np.dot(world_R1_cam, point) + world_T1_cam for point in p3d_np])
        augmented = marker_filter(p3d_in_world)
        mks_dict = dict(zip(settings.marker_names, augmented))
        q = solver.calibrate(mks_dict) if first else solver.step(mks_dict)
        first = False
        markers.append(augmented)
        qs.append(np.array(q, copy=True))
    return np.asarray(markers), np.asarray(qs)


def test_float64_live_path_stays_within_bounds_of_the_former_float32_one():
    directory = fixture_dir()
    if not (directory / "reference.npz").is_file():
        pytest.skip(f"no fixture and reference in {directory}; see test_pipeline_characterization.py")
    meta = json.loads((directory / "meta.json").read_text())
    with np.load(directory / "frontend.npz") as data:
        frontend = {key: data[key] for key in data.files}
    with np.load(directory / "reference.npz") as data:
        reference = {key: data[key] for key in data.files}

    markers, q = _former_live_chain(frontend, meta["subject"])

    marker_diff = np.abs(markers - reference["markers"]).max()
    q_diff = np.abs(q - reference["q"]).max()
    print(f"former float32 live vs float64: markers {marker_diff:.3e} m, q {q_diff:.3e}")
    assert marker_diff <= MARKERS_ATOL
    assert q_diff <= Q_ATOL
