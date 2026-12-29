"""Both MHE backends weigh each marker at each horizon node apart
(set_node_marker_weights): a hand's markers count only at the nodes whose frame
saw the hand. They bring touching tips together at those a touch was seen in
(set_node_touches). fatrop only when built for it (``node_weights=True``), which the
body's OCP is not, so that its generated function stays as it was."""
import os

import numpy as np
import pinocchio as pin
import pytest
from scipy.optimize import minimize

from rtcosmik.ik import ik as ik_module, ocp_model

WEIGHTS = [1.0, 1e-3, 1e-5]
DT = 0.025
POSTURE = np.array([0.3, -0.2])


def _arm():
    """Two revolute joints in a row, a marker frame at the end of each link."""
    model = pin.Model()
    shoulder = model.addJoint(0, pin.JointModelRZ(), pin.SE3.Identity(), "shoulder",
                              np.array([10.0]), np.array([10.0]), np.array([-3.0]), np.array([3.0]))
    elbow = model.addJoint(shoulder, pin.JointModelRZ(), pin.SE3(np.eye(3), np.array([0.5, 0.0, 0.0])),
                           "elbow", np.array([10.0]), np.array([10.0]), np.array([-3.0]), np.array([3.0]))
    for name, joint in (("A", shoulder), ("B", elbow)):
        model.addFrame(pin.Frame(name, joint, 0, pin.SE3(np.eye(3), np.array([0.5, 0.0, 0.0])),
                                 pin.FrameType.OP_FRAME))
    return model


def _digits():
    """A thumb and an index of one joint each, 10 cm long, 12 cm apart."""
    model = pin.Model()
    for name, x in (("RTHUMB4", 0.0), ("RINDEX4", 0.12)):
        joint = model.addJoint(0, pin.JointModelRZ(), pin.SE3(np.eye(3), np.array([x, 0.0, 0.0])), name + "_joint",
                               np.array([10.0]), np.array([10.0]), np.array([-3.0]), np.array([3.0]))
        model.addFrame(pin.Frame(name, joint, 0, pin.SE3(np.eye(3), np.array([0.0, 0.1, 0.0])),
                                 pin.FrameType.OP_FRAME))
    return model


@pytest.fixture(scope="module", params=["acados", "fatrop"])
def arm(request, tmp_path_factory):
    return _solver(_arm(), ["A", "B"], request.param, tmp_path_factory)


@pytest.fixture(scope="module", params=["acados", "fatrop"])
def digits(request, tmp_path_factory):
    return _solver(_digits(), ["RTHUMB4", "RINDEX4"], request.param, tmp_path_factory)


def _solver(model, markers, backend, tmp_path_factory):
    if backend == "acados":
        if ik_module.AcadosOcpSolver is None or "ACADOS_SOURCE_DIR" not in os.environ:
            pytest.skip("acados is not installed here")
        solver = ik_module.RT_SWIKA_ACADOS(model, markers, 2, DT, with_freeflyer=False,
                                           export_dir=str(tmp_path_factory.mktemp("acados")))
    else:
        solver = ik_module.RT_SWIKA_FATROP(model, markers, 2, with_freeflyer=False,
                                           node_weights=True,
                                           export_dir=str(tmp_path_factory.mktemp("fatrop")))
    solver.set_model_params(model)
    return model, solver


def _measured(model, q, markers=("A", "B")):
    data = model.createData()
    pin.framesForwardKinematics(model, data, q)
    return np.concatenate([data.oMf[model.getFrameId(name)].translation for name in markers])


def _solve(model, solver, measurements):
    solver.set_model_params(model)             # a fresh start: no warm start between cases
    anchor = np.concatenate([POSTURE, np.zeros(2)])
    x, _ = solver.solve(np.zeros((4, 2)), np.zeros((2, 2)), measurements, anchor, WEIGHTS, DT)
    return np.array(x)[:2, -1]


def test_a_marker_weighed_out_at_a_node_does_not_pull_there(arm):
    model, solver = arm
    measured = np.column_stack([_measured(model, POSTURE)] * 2)
    astray = measured.copy()
    astray[3:, -1] += 1.0                      # B a metre off at the newest node
    solver.set_node_marker_weights([[1.0, 1.0], [1.0, 0.0]])
    assert np.allclose(_solve(model, solver, astray), POSTURE, atol=1e-3)
    solver.set_node_marker_weights(None)
    assert not np.allclose(_solve(model, solver, astray), POSTURE, atol=1e-2)


def test_the_node_weights_need_a_row_per_node(arm):
    _, solver = arm
    with pytest.raises(ValueError, match="2 nodes"):
        solver.set_node_marker_weights([[1.0, 1.0]])


def test_the_bodys_fatrop_ocp_takes_no_node_weights(tmp_path):
    solver = ik_module.RT_SWIKA_FATROP(_arm(), ["A", "B"], 2, with_freeflyer=False, code="c",
                                       export_dir=str(tmp_path))
    with pytest.raises(ValueError, match="node_weights"):
        solver.set_node_marker_weights([[1.0, 1.0], [1.0, 0.0]])
    assert "node_weights" not in solver.describe()


def _tips(q):
    return np.array([[-0.1 * np.sin(q[0]), 0.1 * np.cos(q[0])], [0.12 - 0.1 * np.sin(q[1]), 0.1 * np.cos(q[1])]])


def test_tips_that_touch_are_brought_together_at_the_node_they_touch_in(digits):
    # The cost spelled out, minimised apart: both solvers have its minimum.
    model, solver = digits
    apart = np.array([-0.45, 0.45])                          # 3.3 cm between the tips
    measured = np.column_stack([_measured(model, apart, ("RTHUMB4", "RINDEX4"))] * 2)
    seen, own, together = _tips(apart), 0.2, 60.0
    solver.set_model_params(model)
    solver.set_node_marker_weights([[1.0, 1.0], [own, own]])
    solver.set_node_touches([[0.0], [together]])
    anchor, x, u = np.concatenate([apart, np.zeros(2)]), np.zeros((4, 2)), np.zeros((2, 2))
    x[:2] = apart[:, None]
    weights = [1.0, 1e-9, 1e-9]                               # the markers alone
    for _ in range(5):
        x, u = (np.array(part) for part in solver.solve(x, u, measured, anchor, weights, DT))

    def cost(q):
        tips, u = _tips(q), (seen[1] - seen[0]) / np.linalg.norm(seen[1] - seen[0])
        return own * np.sum((tips - seen) ** 2) + together * np.sum(
            (tips[1] - tips[0] - ocp_model.TOUCH_GAP * u) ** 2)

    best = minimize(cost, apart, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-14}).x
    np.testing.assert_allclose(x[:2, -1], best, atol=2e-3)
    np.testing.assert_allclose(x[:2, 0], apart, atol=2e-3)   # no touch there
    gap = np.linalg.norm(np.subtract(*_tips(x[:2, -1])))
    assert gap == pytest.approx(ocp_model.TOUCH_GAP, abs=1e-3)

    solver.set_node_touches(None)
    solver.set_node_marker_weights(None)
    for _ in range(5):
        x, u = (np.array(part) for part in solver.solve(x, u, measured, anchor, weights, DT))
    np.testing.assert_allclose(x[:2, -1], apart, atol=2e-3)


def test_the_touches_need_a_row_per_node_and_a_column_per_pair(digits):
    with pytest.raises(ValueError, match="2 nodes and 1 pairs"):
        digits[1].set_node_touches([[1.0, 1.0]])


def test_the_pairs_of_tips_are_part_of_what_fatrop_is_generated_from(digits, arm):
    described = digits[1].describe()
    if isinstance(digits[1], ik_module.RT_SWIKA_FATROP):
        assert described["touch_pairs"] == [[0, 1]]
    else:
        assert "touch_pairs" not in described                # set at runtime
    assert "touch_pairs" not in arm[1].describe()
