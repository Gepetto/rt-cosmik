"""HumanSolver with hands (``hands=True``): the fingers fitted to the hand
markers of the frames that saw the hand, a hand not seen held, the body's
configuration returned as without hands.

Run on the fixture's first frame, held still, with hand markers placed by the
model itself; on the generated acados OCPs (run_ocp_codegen.py with hands on),
never regenerated here.
"""
import json
import os

import numpy as np
import pinocchio as pin
import pytest

from replay import fixture_dir

from rtcosmik.hands.stream import HAND_MARKERS
from rtcosmik.human_model.hand_chain import HAND_JOINTS, joint_indices
from rtcosmik.ik import ocp_model
from rtcosmik.pipeline import solver as solver_module
from rtcosmik.pipeline.solver import HumanSolver

#: Frames to settle on (2 s at 40 fps): the distal joints, each placed by one
#: marker, are the slowest.
FRAMES = 80


@pytest.fixture
def subject_and_frame(monkeypatch):
    from rtcosmik.config_loader import settings
    if settings.ik_type != "mhe" or settings.mhe_backend != "acados":
        pytest.skip("the hands' IK runs on the acados MHE")
    for hands in (False, True):
        directory = ocp_model.backend_dir("acados", settings, hands=hands)
        if not os.path.isfile(os.path.join(directory, ocp_model.MANIFEST_NAME)):
            pytest.skip(f"no generated acados OCP in {directory}; run run_ocp_codegen.py")
    directory = fixture_dir()
    if not (directory / "reference.npz").is_file():
        pytest.skip(f"no fixture and reference in {directory}; see test_pipeline_characterization.py")
    real = solver_module.RT_SWIKA_ACADOS

    def without_regeneration(*args, build=True, **kwargs):
        assert not build, "the test must reuse the generated acados OCPs"
        return real(*args, build=build, **kwargs)
    monkeypatch.setattr(solver_module, "RT_SWIKA_ACADOS", without_regeneration)
    subject = json.loads((directory / "meta.json").read_text())["subject"]
    with np.load(directory / "reference.npz") as data:
        markers = data["markers"][0]
    return subject, dict(zip(settings.marker_names, markers))


def _solver(subject, hands):
    from rtcosmik.config_loader import settings
    return HumanSolver(settings, gender=subject["gender"], height=subject["height"],
                       weight=subject["weight"], hands=hands)


def _fingers(solver, seed):
    """Finger angles well within their limits."""
    iq = joint_indices(solver.hand_model, HAND_JOINTS)[0]
    lower, upper = solver.hand_model.lowerPositionLimit[iq], solver.hand_model.upperPositionLimit[iq]
    return np.random.default_rng(seed).uniform(0.75 * lower + 0.25 * upper, 0.25 * lower + 0.75 * upper)


def _hand_markers(solver, q, fingers):
    """Where the hand markers are with the body in ``q`` and the fingers at ``fingers``."""
    model = solver.hand_model
    full = pin.neutral(model)
    full[joint_indices(model, list(solver.model.names)[1:])[0]] = q
    full[joint_indices(model, HAND_JOINTS)[0]] = fingers
    data = model.createData()
    pin.framesForwardKinematics(model, data, full)
    return {name: data.oMf[model.getFrameId(name)].translation.copy() for name in HAND_MARKERS}


def test_the_fingers_follow_the_hands_and_the_body_stays_the_bodys(subject_and_frame):
    subject, frame = subject_and_frame
    alone, solver = _solver(subject, hands=False), _solver(subject, hands=True)
    q = solver.solve(frame)
    assert np.array_equal(q, alone.solve(frame))
    assert len(q) == solver.model.nq and np.array_equal(solver.fingers, np.zeros(len(HAND_JOINTS)))
    fingers = _fingers(solver, 0)
    seen = {**frame, **_hand_markers(solver, q, fingers)}
    for _ in range(FRAMES):
        q, q_alone = solver.solve(seen), alone.solve(frame)
    assert np.degrees(np.abs(solver.fingers - fingers)).max() < 1.0
    assert len(q) == solver.model.nq
    assert np.degrees(np.abs(q[7:] - q_alone[7:])).max() < 0.5


def test_a_hand_not_seen_keeps_its_fingers(subject_and_frame):
    subject, frame = subject_and_frame
    solver = _solver(subject, hands=True)
    q = solver.solve(frame)
    first, then = _fingers(solver, 1), _fingers(solver, 2)
    for _ in range(FRAMES):
        solver.solve({**frame, **_hand_markers(solver, q, first)})
    held = solver.fingers.copy()
    left = {name: xyz for name, xyz in _hand_markers(solver, q, then).items() if name[0] == "L"}
    for _ in range(FRAMES):                    # the right hand gone, the left hand moved
        solver.solve({**frame, **left})
    right = np.arange(len(HAND_JOINTS)) < len(HAND_JOINTS) // 2
    assert np.degrees(np.abs(solver.fingers[right] - held[right])).max() < 0.5
    assert np.degrees(np.abs(solver.fingers[~right] - then[~right])).max() < 1.0
