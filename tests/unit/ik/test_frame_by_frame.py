"""The frame-by-frame IK (``ik_type = "sbs"``): RT_IK on markers made by the model itself."""
import numpy as np
import pinocchio as pin
import pytest

from rtcosmik.config_loader import DefaultSettings
from rtcosmik.ik import ocp_model
from rtcosmik.ik.ik import RT_IK

SETTINGS = DefaultSettings()
KEYS = list(SETTINGS.keys_to_track_list)


@pytest.fixture(scope="module")
def model():
    return ocp_model.build_structural_model(SETTINGS)


def _markers(model, q):
    data = model.createData()
    pin.framesForwardKinematics(model, data, q)
    return {key: data.oMf[model.getFrameId(key)].translation.copy() for key in KEYS}


def _posture(model, seed=0):
    """A posture well inside the joint limits."""
    low, high = model.lowerPositionLimit[7:], model.upperPositionLimit[7:]
    q = pin.neutral(model)
    q[7:] = low + (high - low) * np.random.default_rng(seed).uniform(0.4, 0.6, model.nq - 7)
    return q


def _error(model, q, markers):
    """The largest distance between the model's markers and ``markers`` (m)."""
    placed = _markers(model, q)
    return max(np.linalg.norm(placed[key] - markers[key]) for key in KEYS)


def _solve(model, q, markers):
    return RT_IK(model, markers, q, KEYS, SETTINGS.dt).solve_ik_sample_quadprog()


def test_an_offset_under_a_centimetre_is_still_corrected(model):
    """5 mm off: the IK moves the body there, whether a marker is a (3,) or a (3, 1) array."""
    q = _posture(model)
    markers = {key: value + [0.005, 0.0, 0.0] for key, value in _markers(model, q).items()}

    solved = _solve(model, q, markers)
    from_columns = _solve(model, q, {key: value.reshape(3, 1) for key, value in markers.items()})

    assert _error(model, solved, markers) < 0.001
    assert np.allclose(from_columns, solved, atol=1e-12)


def test_the_markers_of_a_moving_body_are_followed(model):
    q, velocity = _posture(model), np.random.default_rng(1).normal(scale=0.3, size=model.nv)
    target = q
    for _ in range(40):
        target = pin.integrate(model, target, velocity * SETTINGS.dt)
        q = _solve(model, q, _markers(model, target))

    assert _error(model, q, _markers(model, target)) < 0.01


def test_the_joints_stay_within_their_limits(model):
    """Markers of a posture past every upper limit: the IK stops at the limits."""
    beyond = _posture(model)
    beyond[7:] = model.upperPositionLimit[7:] + 0.3
    q = _posture(model)
    for _ in range(20):
        q = _solve(model, q, _markers(model, beyond))

    assert (q[7:] <= model.upperPositionLimit[7:] + 1e-6).all()
    assert (q[7:] >= model.lowerPositionLimit[7:] - 1e-6).all()
