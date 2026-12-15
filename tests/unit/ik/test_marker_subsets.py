"""Marker subsets: which joints a tracked marker set leaves unobserved, and the
compiled fatrop OCP's inputs."""
import os
import sys

import casadi
import pytest

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")))

from rtcosmik.config_loader import settings                       # noqa: E402
from rtcosmik.human_model.model_utils import unobserved_joints    # noqa: E402
from rtcosmik.ik import ik as ik_module                           # noqa: E402
from rtcosmik.ik import ocp_model                                 # noqa: E402

HANDS = ["RTHU", "LTHU", "RMID", "LMID", "RPIN", "LPIN"]
HEAD = ["Nose", "Head", "REar", "LEar", "REye", "LEye"]
BACK = ["T11", "T6"]
WRISTS = ["left_wrist_Z", "left_wrist_X", "right_wrist_Z", "right_wrist_X"]
CERVICAL = ["middle_cervical_Z", "middle_cervical_X", "middle_cervical_Y"]
THORACIC = ["middle_thoracic_Z", "middle_thoracic_X", "middle_thoracic_Y"]

#: The examples of docs/inverse-kinematics.md, "Tracking fewer landmarks":
#: markers left out, joints locked. Keep the two in step.
DOCUMENTED_EXAMPLES = {
    "without-hand-markers": (HANDS, WRISTS),
    "without-head-markers": (HEAD, CERVICAL),
    "without-back-markers": (BACK, THORACIC),
    "without-hands-or-back": (HANDS + BACK, WRISTS + THORACIC),
}


@pytest.fixture(scope="module")
def model():
    return ocp_model.build_structural_model(settings)


def _tracked(dropped):
    return [m for m in settings.keys_to_track_list if m not in dropped]


@pytest.mark.parametrize("dropped, unobserved", [
    ([], []),
    (HANDS, WRISTS),
    (HEAD, CERVICAL),
    # C7 stays on the thorax: the trunk is still observed, if less well.
    (BACK, []),
], ids=["all-markers", "without-hands", "without-head", "without-back"])
def test_joints_with_no_tracked_marker_below_them(model, dropped, unobserved):
    assert sorted(unobserved_joints(model, _tracked(dropped))) == sorted(unobserved)


def test_a_locked_joint_is_not_reported(model):
    assert unobserved_joints(model, _tracked(HANDS), locked=WRISTS[:2]) == WRISTS[2:]


@pytest.mark.parametrize("example", sorted(DOCUMENTED_EXAMPLES))
def test_the_documented_examples_leave_no_joint_unobserved(model, example):
    dropped, locked = DOCUMENTED_EXAMPLES[example]
    assert unobserved_joints(model, _tracked(dropped), locked=locked) == []


class _Library:
    """What casadi.external returns, as far as load_compiled looks."""

    def __init__(self, inputs):
        self._inputs = inputs

    def name_in(self):
        return list(self._inputs)


def test_a_compiled_ocp_with_other_inputs_is_refused(model, monkeypatch, tmp_path):
    # As generated before marker_weights: solve would pass it one input too many.
    before = ["Xin", "Uin", "marker_meas", "X0", "cost_weights", "dt", "geom",
              "lower", "upper"]
    (tmp_path / ik_module.RT_SWIKA_FATROP.C_LIBRARY).write_bytes(b"")
    monkeypatch.setattr(casadi, "external", lambda name, path: _Library(before))
    solver = ik_module.RT_SWIKA_FATROP(model, list(settings.marker_names), 3,
                                       code="c", export_dir=str(tmp_path))
    with pytest.raises(RuntimeError, match="marker_weights"):
        solver.load_compiled()


def test_a_compiled_ocp_with_the_current_inputs_loads(model, monkeypatch, tmp_path):
    (tmp_path / ik_module.RT_SWIKA_FATROP.C_LIBRARY).write_bytes(b"")
    library = _Library(ik_module.RT_SWIKA_FATROP.INPUT_NAMES)
    monkeypatch.setattr(casadi, "external", lambda name, path: library)
    solver = ik_module.RT_SWIKA_FATROP(model, list(settings.marker_names), 3,
                                       code="c", export_dir=str(tmp_path))
    assert solver.load_compiled() is library


def test_the_tracked_markers_must_be_the_ocps(model, tmp_path):
    # code="c" builds nothing until the first solve.
    solver = ik_module.RT_SWIKA_FATROP(model, list(settings.marker_names), 3,
                                       code="c", export_dir=str(tmp_path))
    with pytest.raises(ValueError, match="RSHOULDER"):
        solver.set_tracked_markers(["RASI", "RSHOULDER"])
    with pytest.raises(ValueError, match="no marker"):
        solver.set_tracked_markers([])


def test_fatrop_gets_its_own_iteration_limit_only(model, tmp_path):
    # fatrop refuses acados' option name at the first solve ("Fatrop option not
    # supported: nlp_solver_max_iter"): the benchmark's --max-iter crashed it.
    solver = ik_module.RT_SWIKA_FATROP(model, list(settings.marker_names), 3, code="c",
                                       max_iter=5, export_dir=str(tmp_path))
    assert solver._solver_options["max_iter"] == 5
    assert "nlp_solver_max_iter" not in solver._solver_options
