"""For the NLF tests that run on the GPU: opt-in, and the TensorRT engine they share."""
import os
from pathlib import Path

import pytest

#: The GPU tests run only when asked: building the engine takes minutes.
GPU_TESTS = os.environ.get("RTCOSMIK_GPU_TESTS") == "1"


@pytest.fixture(scope="session")
def gpu():
    """Skips the test without RTCOSMIK_GPU_TESTS=1."""
    if not GPU_TESTS:
        pytest.skip("set RTCOSMIK_GPU_TESTS=1: runs NLF on the GPU")


@pytest.fixture(scope="session")
def nlf_engine(gpu, tmp_path_factory):
    """An engine for ``settings.nlf_indices``, built once per session in a
    temporary directory; skips without RTCOSMIK_GPU_TESTS=1 or the weights."""
    from rtcosmik.config_loader import settings
    from rtcosmik.front_end.nlf.crop_network import export_engine
    missing = [p for p in (settings.nlf_path, settings.cano_path) if not Path(p).exists()]
    if missing:
        pytest.skip(f"needs {', '.join(missing)}")
    path = tmp_path_factory.mktemp("engine") / "nlf.engine"
    export_engine(settings.nlf_path, settings.cano_path, settings.nlf_indices, path)
    return path
