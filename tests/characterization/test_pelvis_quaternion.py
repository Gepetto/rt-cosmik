"""The pelvis quaternion of the moving-horizon IK stays of length 1.

At another length n, a rotation R is read as (1 - n^2) I + n^2 R, which squeezes
a pelvis turned far from the model's zero orientation: the fit used it to follow
landmarks the person's model does not reach, while ROS and the collision body, which
normalise the quaternion, had the whole body turned away from them.
"""
import copy
import json
import os

import numpy as np
import pinocchio as pin
import pytest

from replay import fixture_dir

from rtcosmik.ik import ocp_model
from rtcosmik.pipeline import solver as solver_module
from rtcosmik.pipeline.solver import HumanSolver

FRAMES = 200
#: Half a turn about the vertical: the pelvis is then about half a turn from the
#: model's zero orientation.
FACING_AWAY = np.array([-1.0, -1.0, 1.0])


@pytest.fixture(params=[("acados", "c", 2), ("acados", "c", 10), ("fatrop", "python", 2)],
                ids=["acados-N2", "acados-N10", "fatrop-N2"])
def tracked(request, monkeypatch):
    """The solver calibrated on the fixture's first frame, the person turned to
    face away, and the frames, their landmarks 10 % closer together horizontally
    than the person's: the model cannot reach them."""
    from rtcosmik.config_loader import settings
    directory = fixture_dir()
    if not (directory / "reference.npz").is_file():
        pytest.skip(f"no fixture and reference in {directory}; see test_pipeline_characterization.py")
    configured = copy.copy(settings)
    configured.ik_type = "mhe"
    configured.mhe_backend, configured.ik_code, configured.N = request.param
    if configured.mhe_backend == "acados":
        generated = ocp_model.backend_dir("acados", configured)
        if not os.path.isfile(os.path.join(generated, ocp_model.MANIFEST_NAME)):
            pytest.skip(f"no generated acados OCP in {generated}; run run_ocp_codegen.py")
        real = solver_module.RT_SWIKA_ACADOS

        def without_regeneration(*args, build=True, **kwargs):
            assert not build, "the generated acados OCP must be reused, not regenerated"
            return real(*args, build=build, **kwargs)
        monkeypatch.setattr(solver_module, "RT_SWIKA_ACADOS", without_regeneration)
    subject = json.loads((directory / "meta.json").read_text())["subject"]
    with np.load(directory / "reference.npz") as data:
        markers = data["markers"][:FRAMES] * FACING_AWAY
    solver = HumanSolver(configured, gender=subject["gender"], height=subject["height"],
                         weight=subject["weight"])
    named = lambda frame: dict(zip(settings.marker_names, frame))
    solver.calibrate(named(markers[0]))
    centres = markers.mean(axis=1, keepdims=True)
    return solver, [named(frame) for frame in centres + [0.9, 0.9, 1.0] * (markers - centres)]


def test_the_pelvis_quaternion_stays_of_length_one(tracked):
    solver, frames = tracked
    postures = [solver.step(frame) for frame in frames]

    np.testing.assert_allclose([np.linalg.norm(q[3:7]) for q in postures], 1.0, rtol=0, atol=1e-9)
    # What is written is the posture that was fitted, not one a consumer that
    # normalises the quaternion would see elsewhere.
    for q, frame in zip(postures[::20], frames[::20]):
        fitted = solver.fit_residual(q, frame)
        assert solver.fit_residual(pin.normalize(solver.model, q), frame) == pytest.approx(fitted, abs=1e-6)
    # Nor does it turn over from one frame to the next.
    pelvis = np.array([q[3:7] for q in postures])
    assert (np.sum(pelvis[1:] * pelvis[:-1], axis=1) > 0.99).all()


@pytest.mark.parametrize("tracked", [("fatrop", "python", 2)], indirect=True, ids=["fatrop-N2"])
def test_fatrop_does_not_leave_length_one_within_a_solve(tracked):
    # Set back to 1 after a solve that stretched the pelvis, the posture is no
    # longer the one fitted. acados takes one step a frame; fatrop goes on until
    # it converges, and went there in one frame.
    solver, frames = tracked
    lengths, solve = [], solver._ik.solve

    def recorded(*args):
        x, u = solve(*args)
        lengths.append(np.linalg.norm(np.array(x, dtype=float)[3:7], axis=0))
        return x, u
    solver._ik.solve = recorded
    for frame in frames:
        solver.step(frame)

    np.testing.assert_allclose(lengths, 1.0, rtol=0, atol=5e-3)
