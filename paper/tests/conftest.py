"""The paper folder's tests: the toolbox from this checkout, the paper's settings."""
import os
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
REPO = PAPER.parent
for folder in (REPO / "src", PAPER):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import pytest  # noqa: E402

#: 60 frames of COMFI 1012 Lifting in COMFI's layout, the recorded NLF views of
#: them, and expected.npz: the joint angles and markers of the paper's own runs.
FIXTURE = PAPER / "tests" / "fixtures" / "comfi_1012_lifting"


def load_settings(path):
    """The toolbox's settings from ``path``, passed to the pipeline as an argument.

    The variable is restored at once: the tests may share a session with the
    toolbox's, whose settings are the repository's.
    """
    from rtcosmik.config_loader import load_settings as load
    previous = os.environ.get("RTCOSMIK_SETTINGS_PATH")
    os.environ["RTCOSMIK_SETTINGS_PATH"] = str(path)
    try:
        return load()
    finally:
        if previous is None:
            del os.environ["RTCOSMIK_SETTINGS_PATH"]
        else:
            os.environ["RTCOSMIK_SETTINGS_PATH"] = previous


@pytest.fixture(scope="session")
def paper_settings():
    from rtcosmik_paper.settings import COMFI
    return load_settings(COMFI)


@pytest.fixture(scope="session")
def mocap_settings():
    from rtcosmik_paper.settings import COMFI_MOCAP
    return load_settings(COMFI_MOCAP)


@pytest.fixture(scope="session")
def expected():
    import numpy as np
    with np.load(FIXTURE / "expected.npz") as data:
        return {key: data[key] for key in data.files}


@pytest.fixture
def published_thorax():
    """The published formula for the test, the toolbox's again after it."""
    from rtcosmik_paper import thorax
    thorax.select(True)
    yield
    thorax.select(False)
