"""HumanSolver holds locked joints at zero: in the first-frame fit and in tracking.

Run on the fixture's first frames. The limits reach the moving-horizon solvers
at calibration, like the subject's geometry, so a lock must reuse the generated
acados OCP rather than regenerate it.
"""
import copy
import json
import os

import numpy as np
import pinocchio as pin
import pytest

from replay import fixture_dir

from rtcosmik.human_model.model_utils import apply_joint_locks
from rtcosmik.ik import ocp_model
from rtcosmik.pipeline import solver as solver_module
from rtcosmik.pipeline.solver import HumanSolver

WRISTS = ["left_wrist_Z", "left_wrist_X", "right_wrist_Z", "right_wrist_X"]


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


def _solver(frames, **values):
    from rtcosmik.config_loader import settings
    configured = copy.copy(settings)
    for name, value in values.items():
        setattr(configured, name, value)
    subject, _ = frames
    return HumanSolver(configured, gender=subject["gender"], height=subject["height"],
                       weight=subject["weight"])


def _columns(model):
    return [model.joints[model.getJointId(name)].idx_q for name in WRISTS]


@pytest.mark.parametrize("ik_type,backend,code", [
    ("mhe", "fatrop", "python"), ("mhe", "acados", "c"), ("sbs", "fatrop", "python")],
    ids=["mhe-fatrop-python", "mhe-acados-c", "sbs"])
def test_locked_joints_stay_at_zero(frames, monkeypatch, ik_type, backend, code):
    if backend == "acados":
        from rtcosmik.config_loader import settings
        directory = ocp_model.backend_dir("acados", settings)
        if not os.path.isfile(os.path.join(directory, ocp_model.MANIFEST_NAME)):
            pytest.skip(f"no generated acados OCP in {directory}; run run_ocp_codegen.py")
        real = solver_module.RT_SWIKA_ACADOS

        def without_regeneration(*args, build=True, **kwargs):
            assert not build, "a lock must reuse the generated acados OCP, not regenerate it"
            return real(*args, build=build, **kwargs)
        monkeypatch.setattr(solver_module, "RT_SWIKA_ACADOS", without_regeneration)

    solver = _solver(frames, ik_type=ik_type, mhe_backend=backend, ik_code=code,
                     locked_joints=WRISTS)
    qs = np.array([solver.solve(frame) for frame in frames[1]])

    columns = _columns(solver.model)
    # Still locked after the scaling, the registration and the fit, which rebuild the model.
    np.testing.assert_array_equal(solver.model.upperPositionLimit[columns], 1e-4)
    np.testing.assert_array_equal(solver.model.lowerPositionLimit[columns], -1e-4)
    assert np.abs(qs[:, columns]).max() <= 1e-4 + 1e-9


def test_the_moving_horizon_takes_the_limits_at_calibration(frames):
    """Built on an unlocked model, then handed a locked one by set_model_params,
    the fatrop OCP holds the locked joints, as a compiled one built from the
    unlocked structural model must."""
    solver = _solver(frames, ik_type="mhe", mhe_backend="fatrop", ik_code="python")
    first, *later = frames[1]
    solver.solve(first)                               # calibration, nothing locked
    locked = pin.Model(solver.model)
    apply_joint_locks(locked, WRISTS)
    solver._ik.set_model_params(locked)
    qs = np.array([solver.solve(frame) for frame in later])
    assert np.abs(qs[:, _columns(locked)]).max() <= 1e-4 + 1e-9
