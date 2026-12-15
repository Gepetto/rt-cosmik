"""The front-end fixture keeps every field of the Views, held views included,
so that the characterization replay can reproduce DEGRADED and all-held LOST
frames (ADR-0007). Fixtures recorded before held was stored replay with none.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from rtcosmik.front_end import Views  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _views(held):
    pose = np.arange(6, dtype=np.float32).reshape(2, 3)
    pixels = np.zeros((2, 2), np.float32)
    return Views([pixels, pixels, None], [pose, pose + 1, None], None, [0, 1], held)


def test_held_views_survive_recording_and_replay():
    recorder_module = _load("record_frontend_fixture",
                            REPO / "scripts/python/eval/record_frontend_fixture.py")
    replay = _load("replay", REPO / "tests/characterization/replay.py")
    recorder = recorder_module.FrontendRecorder(3, 2)
    for held in [(), (1,), (0, 1)]:
        recorder.add(_views(held))

    replayed = list(replay.load_views(recorder.arrays()))

    assert [views.held for views in replayed] == [(), (1,), (0, 1)]
    assert [views.valid_cam_ids for views in replayed] == [[0, 1]] * 3
    np.testing.assert_array_equal(replayed[1].poses3d[1], _views(()).poses3d[1])
    assert replayed[2].poses3d[2] is None


def test_a_fixture_recorded_before_held_was_stored_replays_with_none():
    recorder_module = _load("record_frontend_fixture",
                            REPO / "scripts/python/eval/record_frontend_fixture.py")
    replay = _load("replay", REPO / "tests/characterization/replay.py")
    recorder = recorder_module.FrontendRecorder(3, 2)
    recorder.add(_views((1,)))
    arrays = recorder.arrays()
    del arrays["held"]

    (views,) = replay.load_views(arrays)

    assert views.held == ()
