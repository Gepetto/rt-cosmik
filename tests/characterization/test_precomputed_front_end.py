"""Landmarks replayed from files go through the pipeline exactly as the front end's own.

The recorded NLF output of the sample is written as landmark files, one per
camera, and replayed by PrecomputedFrontEnd: FramePipeline must then reproduce
the characterization reference bit for bit, as it does from the recorded views
themselves (test_frame_pipeline.py). Both kinds of views keep the front-end
contract (rtcosmik.front_end.check_views).
"""
import json

import numpy as np
import pytest

from replay import fixture_dir, fused_in_world, load_views
from test_pipeline_characterization import Q_ATOL

from rtcosmik.config_loader import settings
from rtcosmik.front_end import check_views
from rtcosmik.front_end.precomputed import PrecomputedFrontEnd, write_landmarks
from rtcosmik.calibration import Calibration
from rtcosmik.pipeline.frame_pipeline import FramePipeline, FrameStatus


def _fixture():
    directory = fixture_dir()
    if not (directory / "reference.npz").is_file():
        pytest.skip(f"no fixture and reference in {directory}; see test_pipeline_characterization.py")
    meta = json.loads((directory / "meta.json").read_text())
    with np.load(directory / "frontend.npz") as data:
        frontend = {key: data[key] for key in data.files}
    with np.load(directory / "reference.npz") as data:
        reference = {key: data[key] for key in data.files}
    return meta, frontend, reference


def test_recorded_nlf_views_keep_the_front_end_contract():
    _, frontend, _ = _fixture()
    cameras = frontend["valid"].shape[1]
    for views in load_views(frontend):
        check_views(views, cameras, len(settings.marker_names))


def test_replayed_landmark_files_reproduce_the_reference(tmp_path):
    meta, frontend, reference = _fixture()
    frames, cameras = frontend["valid"].shape
    for c in range(cameras):
        write_landmarks(tmp_path, c, frontend["poses3d"][:, c], frontend["poses3d_present"][:, c],
                        settings.marker_names, "NLF, recorded (sample fixture)",
                        pixels=frontend["keypoints"][:, c],
                        uncertainties=frontend["uncertainties"][:, c])

    calibration = Calibration(intrinsics=None, projections=frontend["projections"],
                              world_R=frontend["world_R1_cam"], world_T=frontend["world_T1_cam"])
    front_end = PrecomputedFrontEnd(settings, calibration, tmp_path, list(range(cameras)))
    subject = meta["subject"]
    checked = []

    def checking(frames):
        views, timings = front_end(frames)
        check_views(views, cameras, len(settings.marker_names))
        checked.append(views)
        return views, timings

    pipeline = FramePipeline(settings, calibration,
                             subject=(subject["height"], subject["weight"], subject["gender"]),
                             front_end=checking)
    out = {"frame": [], "fused": [], "markers": [], "q": []}
    for frame in range(frames):
        result = pipeline.process(frames=None)
        if result.status is FrameStatus.LOST:
            continue
        out["frame"].append(frame)
        out["fused"].append(result.fused)
        out["markers"].append(result.markers)
        out["q"].append(result.q)

    assert len(checked) == frames
    np.testing.assert_array_equal(np.asarray(out["frame"]), reference["frame"])
    np.testing.assert_allclose(np.asarray(out["fused"]), fused_in_world(reference["fused"], frontend), rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(out["markers"]), reference["markers"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(out["q"]), reference["q"], rtol=0, atol=Q_ATOL)
