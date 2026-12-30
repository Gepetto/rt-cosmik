"""The worn camera's tracker in a process of its own: the same views, and a run that outlives it."""
import logging
import os
import signal
from types import SimpleNamespace

import numpy as np
import pytest

from rtcosmik.calibration.worn_camera import WornTracker
from rtcosmik.pipeline.worn_process import WornProcess

from .calibration.test_worn_camera import DISTORTION, MARKER_T, K, looking
from .calibration.test_worn_camera import rig  # noqa: F401  (a fixture)
from .calibration.test_worn_tracker import AT, fixed_images, photo


@pytest.fixture
def process(rig):  # noqa: F811
    process = WornProcess(rig, K, DISTORTION, 40, (720, 1280, 3))
    yield process
    process.close()
    assert not process._process.is_alive()


def test_it_gives_what_the_tracker_does(process, rig):  # noqa: F811
    tracker = WornTracker(rig, K, DISTORTION, 40)
    image = photo(looking(AT, MARKER_T), mats=True)
    assert process.start(fixed_images(), image) is None              # no marker yet: nothing to expect
    tracker.view(fixed_images(), image)

    for step in range(45):
        images = [fixed_images()[0], None if step < 5 else fixed_images()[1]]
        worn = None if step % 10 == 9 else image
        hands = [np.full((21, 2), 50.0)]
        sought = process.start(images, worn, 2, hands)
        view, alone = process.view(), tracker.view(images, worn, 2, hands)
        assert (view is None) == (worn is None) and process.view() is view
        if view is not None:
            assert view.image is worn and view.by == alone.by
            if sought is not None:
                assert sought.image is worn and sought.pose is None

    assert view.by == "marker" and sought is not None
    np.testing.assert_allclose(view.pose, alone.pose, atol=1e-6)
    np.testing.assert_allclose(process.marker.t, tracker.marker.t, atol=1e-6)


def test_it_leaves_the_processor_to_the_pipeline(monkeypatch, rig):  # noqa: F811
    """With as many BLAS threads as cores, it halved the whole run's speed."""
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    process = WornProcess(rig, K, DISTORTION, 40, (720, 1280, 3))
    try:
        process.start(fixed_images(), None)
        process.view()                                  # it has started: its environment is its own
        with open(f"/proc/{process._process.pid}/environ") as environment:
            assert "OMP_NUM_THREADS=1" in environment.read().split("\0")
        assert "OMP_NUM_THREADS" not in os.environ      # the pipeline's own stay
    finally:
        process.close()


@pytest.mark.parametrize("ask", [True, False])
def test_a_frame_is_processed_while_it_is_located(process, monkeypatch, ask):
    """``ask``: whether the pipeline comes to the hands."""
    calls = []
    monkeypatch.setattr(process, "start", lambda images, worn_image, advance, hands: (
        calls.append((images, worn_image, advance, hands)), "sought" if worn_image else None)[1])
    monkeypatch.setattr(process, "view", lambda: "view")
    seen = []

    def body(images, advance, worn=None, locate=None):
        seen.append((images, advance, locate() if ask and locate is not None else worn))
        return SimpleNamespace(hands=SimpleNamespace(in_worn=("a hand",)) if len(seen) < 3 else None)

    for worn_image in ("a", "b", None, "c"):
        result, view = process.process(SimpleNamespace(process=body), ["fixed"], worn_image, 2)
        assert view == "view" and (result.hands is None) == (len(seen) >= 3)

    # The hands of one image are hidden in the next one.
    assert calls == [(["fixed"], "a", 2, ()), (["fixed"], "b", 2, ("a hand",)),
                     (["fixed"], None, 2, ("a hand",)), (["fixed"], "c", 2, ())]
    given = "view" if ask else "sought"
    assert seen == [(["fixed"], 2, given), (["fixed"], 2, given), (["fixed"], 2, None), (["fixed"], 2, given)]


def test_its_messages_are_the_runs_to_log(rig):  # noqa: F811
    said = []
    logger = SimpleNamespace(info=said.append, warning=said.append, error=said.append)
    process = WornProcess(rig, K, DISTORTION, 40, (720, 1280, 3), logger)
    try:
        for _ in range(45):
            process.start(fixed_images(), photo(looking(AT, MARKER_T)))
            process.view()
    finally:
        process.close()
    assert len(said) == 1 and said[0].startswith("[WORN] the marker is placed, seen by 2")


def test_ctrl_c_is_not_its_to_handle(process):
    image = photo(looking(AT, MARKER_T))
    process.start(fixed_images(), image)
    assert process.view() is not None                                # started
    os.kill(process._process.pid, signal.SIGINT)
    process.start(fixed_images(), image)
    assert process.view() is not None


def test_closed_it_is_over_even_when_it_had_to_be_killed(process, monkeypatch):
    os.kill(process._process.pid, signal.SIGSTOP)                    # it cannot end by itself
    monkeypatch.setattr(process, "_connection", None)
    process.close()
    assert process._process.exitcode is not None


def test_the_run_goes_on_without_it(process, caplog):
    process.start(fixed_images(), photo(looking(AT, MARKER_T)))
    process._process.kill()
    process._process.join()

    with caplog.at_level(logging.ERROR):
        for _ in range(3):
            process.view()
            assert process.start(fixed_images(), photo(looking(AT, MARKER_T))) is None
    assert process.view() is None and process.marker is None
    assert len(caplog.records) == 1 and "going on without it" in caplog.text
