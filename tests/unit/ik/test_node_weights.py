"""Both MHE backends weigh each marker at each horizon node apart
(set_node_marker_weights): a hand's markers count only at the nodes whose frame
saw the hand. fatrop only when built for it (``node_weights=True``), which the
body's OCP is not, so that its generated function stays as it was."""
import os

import numpy as np
import pinocchio as pin
import pytest

from rtcosmik.ik import ik as ik_module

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


@pytest.fixture(scope="module", params=["acados", "fatrop"])
def arm(request, tmp_path_factory):
    model = _arm()
    if request.param == "acados":
        if ik_module.AcadosOcpSolver is None or "ACADOS_SOURCE_DIR" not in os.environ:
            pytest.skip("acados is not installed here")
        solver = ik_module.RT_SWIKA_ACADOS(model, ["A", "B"], 2, DT, with_freeflyer=False,
                                           export_dir=str(tmp_path_factory.mktemp("acados")))
    else:
        solver = ik_module.RT_SWIKA_FATROP(model, ["A", "B"], 2, with_freeflyer=False,
                                           node_weights=True,
                                           export_dir=str(tmp_path_factory.mktemp("fatrop")))
    solver.set_model_params(model)
    return model, solver


def _measured(model, q):
    data = model.createData()
    pin.framesForwardKinematics(model, data, q)
    return np.concatenate([data.oMf[model.getFrameId(name)].translation for name in ("A", "B")])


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
