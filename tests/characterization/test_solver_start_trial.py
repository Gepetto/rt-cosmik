"""HumanSolver.start_trial restarts the tracking on a new trial's first frame, keeping the calibration.

Calibrated on the fixture's frame 0, the solver jumps straight to frame FAR, as
after a gap of 420 frames. FAR is the first frame where some joint is more than
60 degrees away from frame 0. Stepping on from the old horizon lands far from
the reference there; start_trial lands within a few degrees of it, and the
tracking goes on from it.
"""
import copy
import json
import os

import numpy as np
import pytest

from replay import fixture_dir

from rtcosmik.ik import ocp_model
from rtcosmik.pipeline import solver as solver_module
from rtcosmik.pipeline.solver import HumanSolver

FAR = 421
AFTER = 5          # frames tracked after the trial start


@pytest.fixture
def sample():
    directory = fixture_dir()
    if not (directory / "reference.npz").is_file():
        pytest.skip(f"no fixture and reference in {directory}; see test_pipeline_characterization.py")
    subject = json.loads((directory / "meta.json").read_text())["subject"]
    with np.load(directory / "reference.npz") as data:
        markers, q = data["markers"][:FAR + AFTER + 1], data["q"][:FAR + AFTER + 1]
    from rtcosmik.config_loader import settings
    return subject, [dict(zip(settings.marker_names, frame)) for frame in markers], q


def _solver(sample, **values):
    from rtcosmik.config_loader import settings
    configured = copy.copy(settings)
    for name, value in values.items():
        setattr(configured, name, value)
    subject = sample[0]
    return HumanSolver(configured, gender=subject["gender"], height=subject["height"],
                       weight=subject["weight"])


def _forbid_acados_regeneration(monkeypatch):
    from rtcosmik.config_loader import settings
    directory = ocp_model.backend_dir("acados", settings)
    if not os.path.isfile(os.path.join(directory, ocp_model.MANIFEST_NAME)):
        pytest.skip(f"no generated acados OCP in {directory}; run run_ocp_codegen.py")
    real = solver_module.RT_SWIKA_ACADOS

    def without_regeneration(*args, build=True, **kwargs):
        assert not build, "the generated acados OCP must be reused, not regenerated"
        return real(*args, build=build, **kwargs)
    monkeypatch.setattr(solver_module, "RT_SWIKA_ACADOS", without_regeneration)


def _joint_error_deg(q, reference):
    return np.degrees(np.abs(np.asarray(q)[7:] - reference[7:])).max()


def test_a_trial_cannot_start_before_calibration():
    from rtcosmik.config_loader import settings
    with pytest.raises(RuntimeError, match="before calibrate"):
        HumanSolver(settings).start_trial({})


@pytest.mark.parametrize("ik_type,backend,code", [
    ("mhe", "fatrop", "python"), ("mhe", "acados", "c"), ("sbs", "fatrop", "python")],
    ids=["mhe-fatrop-python", "mhe-acados-c", "sbs"])
def test_a_trial_start_lands_where_stepping_on_does_not(sample, monkeypatch, ik_type, backend, code):
    if backend == "acados":
        _forbid_acados_regeneration(monkeypatch)
    _, frames, reference = sample
    solver = _solver(sample, ik_type=ik_type, mhe_backend=backend, ik_code=code)
    solver.calibrate(frames[0])

    # Measured: 54 to 109 degrees off.
    assert _joint_error_deg(solver.step(frames[FAR]), reference[FAR]) > 30

    # Measured: 3.7 degrees and 2.5 mm off, on every IK type and backend.
    q = solver.start_trial(frames[FAR])
    assert _joint_error_deg(q, reference[FAR]) < 6
    assert np.linalg.norm(q[:3] - reference[FAR][:3]) < 5e-3
    # Measured: at most 4.3 degrees (the reference ran on acados).
    for k in range(FAR + 1, FAR + AFTER + 1):
        assert _joint_error_deg(solver.step(frames[k]), reference[k]) < 6


def _geometry(model):
    return ([placement.homogeneous for placement in model.jointPlacements]
            + [frame.placement.homogeneous for frame in model.frames]
            + [model.lowerPositionLimit, model.upperPositionLimit])


@pytest.mark.parametrize("ik_type", ["mhe", "sbs"])
def test_a_trial_start_keeps_the_calibration_and_can_be_repeated(sample, ik_type):
    _, frames, _ = sample
    solver = _solver(sample, ik_type=ik_type, mhe_backend="fatrop", ik_code="python")
    solver.calibrate(frames[0])
    model, geometry, tracking = solver.model, _geometry(solver.model), solver._ik

    first = solver.start_trial(frames[FAR])
    solver.step(frames[FAR + 1])
    again = solver.start_trial(frames[FAR])

    assert solver.model is model
    for before, after in zip(geometry, _geometry(solver.model)):
        np.testing.assert_array_equal(after, before)
    if ik_type == "mhe":
        assert solver._ik is tracking      # the moving-horizon solver is not rebuilt
    np.testing.assert_array_equal(again, first)


class SpyReseed:
    """Stands in for BranchReseed: records each one made and its calls."""

    instances = []

    def __init__(self, model, hold_frames):
        self.windows = []
        SpyReseed.instances.append(self)

    def __call__(self, X, U):
        self.windows.append((type(X), type(U)))
        return []


@pytest.mark.parametrize("shoulder_reseed", [False, True])
def test_the_shoulder_reseed_restarts_with_the_trial(sample, monkeypatch, shoulder_reseed):
    SpyReseed.instances = []
    monkeypatch.setattr(solver_module, "BranchReseed", SpyReseed)
    _, frames, _ = sample
    solver = _solver(sample, mhe_backend="fatrop", ik_code="python",
                     shoulder_reseed=shoulder_reseed)
    solver.calibrate(frames[0])

    solver.start_trial(frames[FAR])

    if not shoulder_reseed:
        assert SpyReseed.instances == []
        return
    # A hold from before the gap does not carry over: a new re-seed, run once on
    # the settled window, which it rewrites in place.
    at_calibration, at_trial = SpyReseed.instances
    assert at_calibration.windows == []
    assert at_trial.windows == [(np.ndarray, np.ndarray)]
