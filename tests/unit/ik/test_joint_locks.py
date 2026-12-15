"""Joint locks: apply_joint_locks pins the named joints through their limits."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")))

from rtcosmik.human_model.model_utils import apply_joint_locks   # noqa: E402

WRISTS = ["left_wrist_Z", "left_wrist_X", "right_wrist_Z", "right_wrist_X"]


@pytest.fixture
def model():
    import example_robot_data as robex
    return robex.human.HumanLoader(height=1.7, weight=70.0, gender="m").robot.model


def _span(model, name):
    joint = model.joints[model.getJointId(name)]
    return slice(joint.idx_q, joint.idx_q + joint.nq)


def test_locked_joints_are_pinned_within_a_narrow_window(model):
    lower, upper = model.lowerPositionLimit.copy(), model.upperPositionLimit.copy()
    apply_joint_locks(model, WRISTS)
    locked = np.zeros(model.nq, dtype=bool)
    for name in WRISTS:
        locked[_span(model, name)] = True
    # Not zero-width: acados' interior-point QP needs a strict interior.
    np.testing.assert_array_equal(model.lowerPositionLimit[locked], -1e-4)
    np.testing.assert_array_equal(model.upperPositionLimit[locked], 1e-4)
    np.testing.assert_array_equal(model.lowerPositionLimit[~locked], lower[~locked])
    np.testing.assert_array_equal(model.upperPositionLimit[~locked], upper[~locked])


def test_an_unknown_joint_is_refused(model):
    with pytest.raises(ValueError, match="left_wrsit_Z"):
        apply_joint_locks(model, ["left_wrsit_Z"])
