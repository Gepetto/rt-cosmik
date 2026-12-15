"""HumanSolver fits only the tracked markers, with no regeneration.

Run on the fixture's first frames. The moving-horizon OCP is generated for every
estimated marker (settings.marker_names); keys_to_track_list weights the others
out at runtime, so a subset must reuse the generated acados OCP.
"""
import copy
import json
import logging
import os

import numpy as np
import pytest

from replay import fixture_dir

from rtcosmik.ik import ocp_model
from rtcosmik.ik.ik import RT_SWIKA_FATROP
from rtcosmik.pipeline import solver as solver_module
from rtcosmik.pipeline.solver import HumanSolver

HANDS = ["RTHU", "LTHU", "RMID", "LMID", "RPIN", "LPIN"]
WRISTS = ["left_wrist_Z", "left_wrist_X", "right_wrist_Z", "right_wrist_X"]


@pytest.fixture
def frames():
    directory = fixture_dir()
    if not (directory / "reference.npz").is_file():
        pytest.skip(f"no fixture and reference in {directory}; see test_pipeline_characterization.py")
    subject = json.loads((directory / "meta.json").read_text())["subject"]
    with np.load(directory / "reference.npz") as data:
        markers = data["markers"][:6]
    from rtcosmik.config_loader import settings
    return subject, [dict(zip(settings.marker_names, frame)) for frame in markers]


def _without_hands():
    from rtcosmik.config_loader import settings
    return [m for m in settings.keys_to_track_list if m not in HANDS]


def _solver(frames, **values):
    from rtcosmik.config_loader import settings
    configured = copy.copy(settings)
    for name, value in values.items():
        setattr(configured, name, value)
    subject, _ = frames
    return HumanSolver(configured, gender=subject["gender"], height=subject["height"],
                       weight=subject["weight"])


def _moved(frame, markers, by=1.0):
    return {name: (np.asarray(xyz) + by if name in markers else xyz)
            for name, xyz in frame.items()}


@pytest.mark.parametrize("ik_type,backend,code", [
    ("mhe", "fatrop", "python"), ("mhe", "acados", "c"), ("sbs", "fatrop", "python")],
    ids=["mhe-fatrop-python", "mhe-acados-c", "sbs"])
def test_untracked_markers_do_not_move_the_solution(frames, monkeypatch, ik_type, backend, code):
    if backend == "acados":
        from rtcosmik.config_loader import settings
        directory = ocp_model.backend_dir("acados", settings)
        if not os.path.isfile(os.path.join(directory, ocp_model.MANIFEST_NAME)):
            pytest.skip(f"no generated acados OCP in {directory}; run run_ocp_codegen.py")
        real = solver_module.RT_SWIKA_ACADOS

        def without_regeneration(*args, build=True, **kwargs):
            assert not build, "a marker subset must reuse the generated acados OCP, not regenerate it"
            return real(*args, build=build, **kwargs)
        monkeypatch.setattr(solver_module, "RT_SWIKA_ACADOS", without_regeneration)

    values = dict(ik_type=ik_type, mhe_backend=backend, ik_code=code,
                  keys_to_track_list=_without_hands(), locked_joints=WRISTS)
    first, *later = frames[1]
    runs = []
    for markers in ([], HANDS):            # the hand markers as estimated, then a metre off
        solver = _solver(frames, **values)
        solver.solve(first)                # calibration: scaling uses every marker
        runs.append(np.array([solver.solve(_moved(frame, markers)) for frame in later]))
    np.testing.assert_allclose(runs[1], runs[0], rtol=0, atol=1e-12)


def test_weighting_a_marker_out_equals_leaving_it_out(frames):
    """The steady fatrop/python MHE, built on every marker with the hands weighted
    out, against one built on the tracked markers only."""
    from rtcosmik.config_loader import settings
    tracked = _without_hands()
    values = dict(ik_type="mhe", mhe_backend="fatrop", ik_code="python",
                  keys_to_track_list=tracked, locked_joints=WRISTS)
    first, *later = frames[1]
    weighted, reduced = _solver(frames, **values), _solver(frames, **values)
    for solver in (weighted, reduced):
        solver.solve(first)
    assert weighted._ik.markers == list(settings.marker_names)
    reduced._ik = RT_SWIKA_FATROP(reduced.model, tracked, settings.N)
    reduced._ik.set_model_params(reduced.model)
    q_weighted = np.array([weighted.solve(frame) for frame in later])
    q_reduced = np.array([reduced.solve(frame) for frame in later])
    np.testing.assert_allclose(q_weighted, q_reduced, rtol=0, atol=1e-12)


@pytest.mark.parametrize("locked, warned", [([], WRISTS), (WRISTS, [])],
                         ids=["wrists-free", "wrists-locked"])
def test_calibration_warns_of_joints_no_tracked_marker_observes(frames, caplog, locked, warned):
    solver = _solver(frames, ik_type="sbs", keys_to_track_list=_without_hands(),
                     locked_joints=locked)
    with caplog.at_level(logging.WARNING, logger=solver_module.LOGGER.name):
        solver.solve(frames[1][0])
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    reported = [m for m in messages if "no tracked marker" in m]
    if warned:
        assert len(reported) == 1
        assert all(name in reported[0] for name in warned)
    else:
        assert reported == []
