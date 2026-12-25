"""The worn camera's tracker in a process of its own: the same views, and a run that outlives it."""
import logging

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
