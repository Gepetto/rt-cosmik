"""Both IK types start from the same first-frame fit (spec story 21).

The per-frame IK ("sbs") and the moving-horizon estimation ("mhe") calibrate
the subject on the first frame. They used to fit it differently, so the same
person got two calibrations: on the sample, postures up to 28.5 deg apart and
marker frames up to 14.2 mm apart. Sharing the fit, the two differ only in how
later frames are tracked.
"""
import copy
import json

import numpy as np
import pytest

from replay import fixture_dir

from rtcosmik.pipeline.solver import HumanSolver


def _calibrate(ik_type, markers, subject):
    """``q`` and the marker frames' placements after calibrating on ``markers``."""
    from rtcosmik.config_loader import settings
    configured = copy.copy(settings)
    configured.ik_type = ik_type
    solver = HumanSolver(configured, gender=subject["gender"], height=subject["height"],
                         weight=subject["weight"])
    q = solver.calibrate(markers)
    model = solver.model
    frames = np.array([model.frames[model.getFrameId(name)].placement.translation
                       for name in settings.marker_names])
    return q, frames


def test_both_ik_types_start_from_the_same_first_frame_fit():
    directory = fixture_dir()
    if not (directory / "reference.npz").is_file():
        pytest.skip(f"no fixture and reference in {directory}; see test_pipeline_characterization.py")
    subject = json.loads((directory / "meta.json").read_text())["subject"]
    with np.load(directory / "reference.npz") as data:
        first_frame = data["markers"][0]          # the markers the pipeline calibrates on
    from rtcosmik.config_loader import settings
    markers = dict(zip(settings.marker_names, first_frame))

    q_mhe, frames_mhe = _calibrate("mhe", markers, subject)
    q_sbs, frames_sbs = _calibrate("sbs", markers, subject)

    np.testing.assert_array_equal(q_sbs, q_mhe)
    np.testing.assert_array_equal(frames_sbs, frames_mhe)
