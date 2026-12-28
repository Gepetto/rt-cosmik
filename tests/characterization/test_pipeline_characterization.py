"""Characterization of today's per-frame chain on the recorded sample trial.

Pins what fusion, the world transform, the filter and the IK compute from a
recorded front-end output, so later changes (``FramePipeline`` first, see
docs/adr/0005) can show they leave it unchanged. Runs on the CPU from the
fixture alone.

    RTCOSMIK_WRITE_REFERENCE=1 python3 -m pytest tests/characterization   # (re)write reference.npz
    python3 -m pytest tests/characterization                              # compare against it

Fused and filtered markers are compared for exact equality. Joint angles are
compared within an absolute tolerance of 1e-8: on the same machine, a process
that generates and compiles the acados OCP gives q up to about 2e-12 away from
one that loads the existing artifacts, each path being deterministic on its own,
and another version of acados and CasADi up to 6e-9 away.
"""
import json
import os

import numpy as np
import pytest

from replay import fixture_dir, replay

Q_ATOL = 1e-8  # rad for joint angles, m for the free-flyer translation


@pytest.fixture(scope="module")
def recording():
    directory = fixture_dir()
    if not (directory / "frontend.npz").is_file():
        pytest.skip(f"no front-end fixture in {directory}; record one with "
                    "scripts/python/eval/record_frontend_fixture.py")
    meta = json.loads((directory / "meta.json").read_text())
    with np.load(directory / "frontend.npz") as data:
        frontend = {key: data[key] for key in data.files}
    return directory, meta, frontend


@pytest.fixture(scope="module")
def replayed(recording):
    _, meta, frontend = recording
    return replay(frontend, meta["subject"])


def test_fixture_matches_current_settings(recording):
    """A fixture recorded for another marker list cannot characterize this one."""
    from rtcosmik.config_loader import settings
    _, meta, frontend = recording
    assert meta["settings"]["marker_names"] == list(settings.marker_names)
    assert meta["settings"]["nlf_indices"] == list(settings.nlf_indices)
    assert frontend["poses3d"].shape[2] == len(settings.marker_names)


def test_chain_matches_reference(recording, replayed):
    directory, _, _ = recording
    reference_path = directory / "reference.npz"

    if os.environ.get("RTCOSMIK_WRITE_REFERENCE") == "1":
        np.savez_compressed(reference_path, **replayed)
        pytest.skip(f"reference written to {reference_path}; rerun without "
                    "RTCOSMIK_WRITE_REFERENCE to compare")

    if not reference_path.is_file():
        pytest.skip(f"no reference in {directory}; write it with RTCOSMIK_WRITE_REFERENCE=1")
    with np.load(reference_path) as data:
        reference = {key: data[key] for key in data.files}

    np.testing.assert_array_equal(replayed["frame"], reference["frame"])
    np.testing.assert_allclose(replayed["fused"], reference["fused"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(replayed["markers"], reference["markers"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(replayed["q"], reference["q"], rtol=0, atol=Q_ATOL)


def test_replay_is_deterministic(recording, replayed):
    """Two replays in one process agree: the reference is not luck."""
    _, meta, frontend = recording
    again = replay(frontend, meta["subject"])
    for key in ("frame", "fused", "markers"):
        np.testing.assert_array_equal(again[key], replayed[key], err_msg=key)
    np.testing.assert_allclose(again["q"], replayed["q"], rtol=0, atol=Q_ATOL, err_msg="q")
