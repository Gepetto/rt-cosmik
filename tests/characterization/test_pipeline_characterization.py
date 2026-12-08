"""Characterization of today's per-frame chain on the recorded sample trial.

Pins what fusion, the world transform, the filter and the IK compute from a
recorded front-end output, so later changes (``FramePipeline`` first, see
docs/adr/0005) can show they leave it unchanged. Runs on the CPU from the
fixture alone.

    RTCOSMIK_WRITE_REFERENCE=1 python3 -m pytest tests/characterization   # (re)write reference.npz
    python3 -m pytest tests/characterization                              # compare against it

Markers are compared for exact equality. Joint angles too when the reference
was written with the same library versions and machine type; otherwise within
an absolute tolerance, since the IK runs compiled solver code.
"""
import json
import os
import platform

import numpy as np
import pytest

from replay import fixture_dir, replay

Q_ATOL = 1e-6  # rad for joint angles, m for the free-flyer translation


def _environment():
    """What decides whether a bit-identical IK can be expected. No host name."""
    import casadi
    import pinocchio
    return {"machine": platform.machine(), "python": platform.python_version(),
            "numpy": np.__version__, "pinocchio": pinocchio.__version__,
            "casadi": casadi.__version__}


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
    environment = _environment()

    if os.environ.get("RTCOSMIK_WRITE_REFERENCE") == "1":
        np.savez_compressed(reference_path, **replayed,
                            environment=json.dumps(environment, sort_keys=True))
        pytest.skip(f"reference written to {reference_path}; rerun without "
                    "RTCOSMIK_WRITE_REFERENCE to compare")

    if not reference_path.is_file():
        pytest.skip(f"no reference in {directory}; write it with RTCOSMIK_WRITE_REFERENCE=1")
    with np.load(reference_path) as data:
        reference = {key: data[key] for key in data.files}

    np.testing.assert_array_equal(replayed["frame"], reference["frame"])
    np.testing.assert_array_equal(replayed["fused"], reference["fused"])
    np.testing.assert_array_equal(replayed["markers"], reference["markers"])
    if json.loads(str(reference["environment"])) == environment:
        np.testing.assert_array_equal(replayed["q"], reference["q"])
    else:
        np.testing.assert_allclose(replayed["q"], reference["q"], rtol=0, atol=Q_ATOL)


def test_replay_is_deterministic(recording, replayed):
    """Two replays in one process agree exactly: the reference is not luck."""
    _, meta, frontend = recording
    again = replay(frontend, meta["subject"])
    for key in ("frame", "fused", "markers", "q"):
        np.testing.assert_array_equal(again[key], replayed[key], err_msg=key)
