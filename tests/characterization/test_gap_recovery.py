"""Recovery after a gap, on the sample through the real chain (ADR-0007).

A gap is a run of frames whose views are emptied, as when no camera sees the
subject. After it, FramePipeline re-seeds the filter, steps the IK, and restarts
the IK (HumanSolver.start_trial) only when the stepped pose misses the frame's
tracked markers by more than settings.restart_residual. The two gaps below come
from the 9d measurements: in the first the subject moves a lot, in the second it
stays in place. The bounds keep a margin over what was measured.
"""
import copy
import json

import numpy as np
import pytest

from replay import fixture_dir, load_views
from test_frame_pipeline import RecordedFrontEnd

from rtcosmik.front_end import Views
from rtcosmik.calibration import Calibration
from rtcosmik.pipeline.frame_pipeline import FramePipeline
from rtcosmik.pipeline.solver import HumanSolver


@pytest.fixture(scope="module")
def sample():
    directory = fixture_dir()
    if not (directory / "reference.npz").is_file():
        pytest.skip(f"no fixture and reference in {directory}; see test_pipeline_characterization.py")
    meta = json.loads((directory / "meta.json").read_text())
    with np.load(directory / "frontend.npz") as data:
        frontend = {key: data[key] for key in data.files}
    with np.load(directory / "reference.npz") as data:
        reference = {key: data[key] for key in data.files}
    return meta["subject"], frontend, reference


def _joint_error_deg(q, reference):
    return np.degrees(np.abs(np.asarray(q)[7:] - reference[7:])).max()


def _run_with_gap(sample, start, stop, after, **values):
    """Process frames 0 .. stop + after with no view in [start, stop); the results by frame."""
    subject, frontend, _ = sample
    from rtcosmik.config_loader import settings
    configured = copy.copy(settings)
    for name, value in values.items():
        setattr(configured, name, value)
    cameras = frontend["valid"].shape[1]
    views = [view if not start <= frame < stop else
             Views([None] * cameras, [None] * cameras, None, [])
             for frame, view in zip(range(stop + after), load_views(frontend))]
    calibration = Calibration(intrinsics=None, projections=frontend["projections"],
                              world_R=frontend["world_R1_cam"], world_T=frontend["world_T1_cam"])
    pipeline = FramePipeline(configured, calibration,
                             subject=(subject["height"], subject["weight"], subject["gender"]),
                             front_end=RecordedFrontEnd(views))
    return [pipeline.process(None) for _ in views]


def test_a_gap_the_subject_moved_through_restarts_the_ik(sample):
    _, _, reference = sample
    start, stop, after = 378, 458, 10
    results = _run_with_gap(sample, start, stop, after)
    back = results[stop]

    assert back.restarted
    assert not any(r.restarted for r in results[:stop] + results[stop + 1:])
    # Measured: 5.8 degrees; 97 today, 110 with the filter re-seeded alone.
    assert _joint_error_deg(back.q, reference["q"][stop]) < 10
    for frame in range(stop + 1, stop + after):
        assert _joint_error_deg(results[frame].q, reference["q"][frame]) < 10

    without = _run_with_gap(sample, start, stop, 1, restart_residual=None)[stop]
    assert not without.restarted
    assert _joint_error_deg(without.q, reference["q"][stop]) > 30


def test_a_gap_the_subject_stayed_through_does_not_restart(sample):
    _, _, reference = sample
    start, stop = 117, 237
    results = _run_with_gap(sample, start, stop, 1)

    assert not any(r.restarted for r in results)
    # Measured: 1.5 degrees with the filter re-seeded, 2.1 today.
    assert _joint_error_deg(results[stop].q, reference["q"][stop]) < 5


def test_the_fit_residual_separates_tracking_from_a_missed_step(sample):
    subject, _, reference = sample
    from rtcosmik.config_loader import settings
    frames = [dict(zip(settings.marker_names, markers)) for markers in reference["markers"]]
    solver = HumanSolver(settings, gender=subject["gender"], height=subject["height"],
                         weight=subject["weight"])
    solver.calibrate(frames[0])

    # Measured: at most 1.5 mm here, 15.5 mm over the whole sample.
    for frame in frames[1:20]:
        q = solver.step(frame)
        assert solver.fit_residual(q, frame) < 0.020

    # Stepping straight to a far posture misses it (measured 228 mm; 10 mm restarted).
    far = frames[421]
    assert solver.fit_residual(solver.step(far), far) > 0.040
    assert solver.fit_residual(solver.start_trial(far), far) < 0.020
