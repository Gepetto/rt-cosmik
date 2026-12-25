"""The live process with a camera the person wears: what it is given, and what the rest still gets."""
from types import SimpleNamespace

import numpy as np
import pytest

from rtcosmik.calibration import Calibration
from rtcosmik.hands.stream import Hands
from rtcosmik.pipeline import pipeline as live
from rtcosmik.pipeline.frame_pipeline import FrameResult, FrameStatus
from rtcosmik.utils.mp_utils import create_camera_shared_ressources

SHAPE = (48, 64, 3)
K = np.array([[60.0, 0.0, 32.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]])


@pytest.fixture
def run_live(monkeypatch):
    """Runs the live process, here, on one frame set of ``cameras`` cameras, camera
    i's image all i: what its pipeline, its worn camera's tracker and its recorder got.
    ``ask``: whether the pipeline comes to the hands."""
    def run(cameras, worn_camera, turns=1, ask=True):
        got = SimpleNamespace(process=[], watched=[], hidden=[], recorded=[])
        buffers, times, locks, counters, _, stop = create_camera_shared_ressources(cameras, SHAPE)
        for i in range(cameras):
            np.frombuffer(buffers[i], dtype=np.uint8)[:] = i
            times[i][:26] = f"{100 + i}.0".ljust(26, "\0").encode()
            counters[i].value = 7 + i

        class Pipeline:
            def __init__(self, settings, calibration, **kwargs):
                pass

            def process(self, frames, advance, worn=None, locate=None):
                got.process.append((frames, locate() if ask and locate is not None else worn))
                if len(got.process) == turns:
                    stop.set()
                for counter in counters:
                    counter.value += 1
                return FrameResult(FrameStatus.LOST, hands=Hands(
                    np.full((42, 3), np.nan), np.zeros(2), np.full(2, np.nan), in_worn=("a hand",)))

        class Tracker:
            marker = None

            def __init__(self, calibration, camera_matrix, dist_coeffs, fs, shape, logger):
                got.tracker = (calibration, camera_matrix, dist_coeffs)

            def start(self, images, worn_image, advance, hands):
                got.watched.append((images, worn_image))
                got.hidden.append(hands)
                return "sought"

            def view(self):
                return "view"

            def close(self):
                got.closed = True

        class Recorder:
            def __init__(self, settings, num_cameras, **kwargs):
                got.columns = num_cameras

            def start(self):
                return self

            def record(self, counters, stamps, result):
                got.recorded.append((list(counters), list(stamps)))

            def close(self):
                pass

        monkeypatch.setattr(live, "FramePipeline", Pipeline)
        monkeypatch.setattr(live, "WornProcess", Tracker)
        monkeypatch.setattr(live, "Recorder", Recorder)
        monkeypatch.setattr(live, "start_page", lambda make_page, logger: None)
        monkeypatch.setattr("rtcosmik.front_end.estimator.EstimatorFrontEnd", lambda *a, **k: None)
        fixed = cameras - (worn_camera is not None)
        rig = Calibration([K] * fixed, np.zeros((fixed, 3, 4)), np.eye(3), np.zeros(3))
        live.PipelineProcess(SimpleNamespace(fs=40), counters, buffers, locks, times, stop, rig, SHAPE,
                             num_cameras=fixed, worn_camera=worn_camera).run()
        got.rig = rig
        return got

    # StopRequest takes SIGTERM and Ctrl-C over, in a process of its own.
    monkeypatch.setattr(live, "StopRequest", lambda stop: stop.is_set)
    return run


def test_the_last_camera_is_the_worn_one_and_the_rest_see_the_fixed_ones_only(run_live):
    got = run_live(cameras=2, worn_camera=(K, None))

    (frames, worn), = got.process
    assert [int(frame[0, 0, 0]) for frame in frames] == [0] and worn == "view"
    (images, worn_image), = got.watched
    assert len(images) == 1 and int(worn_image[0, 0, 0]) == 1
    assert got.tracker == (got.rig, K, None) and got.closed
    assert got.columns == 1 and got.recorded == [([7], [100.0])]


@pytest.mark.parametrize("ask", [True, False])
def test_the_hands_of_one_image_are_hidden_in_the_next(run_live, ask):
    got = run_live(cameras=2, worn_camera=(K, None), turns=3, ask=ask)
    assert got.hidden == [(), ("a hand",), ("a hand",)]


def test_without_one_the_cameras_are_all_fixed(run_live):
    got = run_live(cameras=2, worn_camera=None)

    (frames, worn), = got.process
    assert len(frames) == 2 and worn is None and not got.watched
    assert got.columns == 2 and got.recorded == [([7, 8], [100.0, 101.0])]
