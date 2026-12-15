"""HumanSolver applies the shoulder branch re-seed unless settings.shoulder_reseed is off.

The re-seed itself is tested in tests/unit/ik/test_shoulder_branch.py. Here a
spy stands in for it, to check where the solver calls it: after every
moving-horizon step, on every per-frame posture, never on the first-frame fit,
and with a window it can rewrite in place.
"""
import copy
import json

import numpy as np
import pytest

from replay import fixture_dir

import rtcosmik.pipeline.solver as solver_module
from rtcosmik.pipeline.solver import HumanSolver


class SpyReseed:
    """Stands in for BranchReseed: records each call and moves nothing."""

    instances = []

    def __init__(self, model, hold_frames):
        self.hold_frames = hold_frames
        self.windows, self.postures = [], []
        SpyReseed.instances.append(self)

    def __call__(self, X, U):
        self.windows.append((type(X), type(U)))
        return []

    def posture(self, q):
        self.postures.append(np.array(q))
        return q


@pytest.fixture
def frames():
    directory = fixture_dir()
    if not (directory / "reference.npz").is_file():
        pytest.skip(f"no fixture and reference in {directory}; see test_pipeline_characterization.py")
    subject = json.loads((directory / "meta.json").read_text())["subject"]
    with np.load(directory / "reference.npz") as data:
        markers = data["markers"][:4]
    from rtcosmik.config_loader import settings
    return subject, [dict(zip(settings.marker_names, frame)) for frame in markers]


def _solve(monkeypatch, frames, **values):
    """Run the four frames (one calibration, three steps); return the spies created."""
    from rtcosmik.config_loader import settings
    SpyReseed.instances = []
    monkeypatch.setattr(solver_module, "BranchReseed", SpyReseed)
    configured = copy.copy(settings)
    for name, value in values.items():
        setattr(configured, name, value)
    subject, markers = frames
    solver = HumanSolver(configured, gender=subject["gender"], height=subject["height"],
                         weight=subject["weight"])
    for frame in markers:
        solver.solve(frame)
    return SpyReseed.instances


@pytest.mark.parametrize("ik_type", ["mhe", "sbs"])
def test_the_reseed_can_be_turned_off(monkeypatch, frames, ik_type):
    assert _solve(monkeypatch, frames, ik_type=ik_type, shoulder_reseed=False) == []


def test_the_reseed_is_on_by_default():
    from rtcosmik.config_loader import DefaultSettings
    assert DefaultSettings().shoulder_reseed is True


@pytest.mark.parametrize("backend, ik_code", [("acados", "c"), ("fatrop", "python")])
def test_the_reseed_follows_every_moving_horizon_step(monkeypatch, frames, backend, ik_code):
    from rtcosmik.config_loader import settings
    (spy,) = _solve(monkeypatch, frames, shoulder_reseed=True, mhe_backend=backend,
                    ik_code=ik_code)
    assert spy.hold_frames == round(0.5 * settings.fs)
    # Three steps; the first-frame fit is not re-seeded. The re-seed rewrites the
    # window in place, so it must be handed numpy arrays, not CasADi matrices.
    assert spy.windows == [(np.ndarray, np.ndarray)] * 3
    assert spy.postures == []


def test_the_reseed_follows_every_per_frame_posture(monkeypatch, frames):
    (spy,) = _solve(monkeypatch, frames, ik_type="sbs", shoulder_reseed=True)
    assert len(spy.postures) == 3
    assert spy.windows == []
