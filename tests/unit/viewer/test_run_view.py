"""The offline run's page (RunView): each frame, the plots, and looking back (Timeline)."""
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from rtcosmik.calibration import Calibration
from rtcosmik.config_loader import settings
from rtcosmik.pipeline.frame_pipeline import CalibratedModel, FrameResult, FrameStatus
from rtcosmik.viewer.page import Page
from rtcosmik.viewer.run_view import RunView
from rtcosmik.viewer.timeline import Timeline

from .test_comfi_scene import SAMPLE_CAMERAS, human, needs_sample

FS = 40
MARKERS = np.arange(len(settings.marker_names) * 3, dtype=float).reshape(-1, 3) / 100


@pytest.fixture
def view():
    """A run of three frames: calibrated, tracked 1 cm further, then lost."""
    view = RunView(settings.joint_angles_names, FS)
    person = human()
    calibrated = CalibratedModel(person.model, person.model.createData(), person.visual_model,
                                 person.collision_model)
    q = np.array(person.q0, dtype=float)
    q[7 + 3] = 0.5      # a knee bent, 28.6 degrees
    view.show(0, FrameResult(FrameStatus.CALIBRATING, markers=MARKERS, q=q,
                             calibrated_model=calibrated))
    view.show(1, FrameResult(FrameStatus.TRACKING, markers=MARKERS + 0.01, q=q,
                             reba={"reba": 4}))
    view.show(2, FrameResult(FrameStatus.LOST))
    yield view
    view.close()


def landmarks(view):
    return view._points["landmarks"][0].points


def someone_moves(timeline, frame):
    """As the browser does: the value, then the event with who moved it."""
    timeline.slider._impl.value = frame
    timeline._on_slider(SimpleNamespace(client=object()))


def test_the_page_follows_the_run(view):
    assert view.timeline.slider.value == 2 and view._status.value == "lost"
    # The last person would otherwise stay on screen as if still measured.
    assert len(landmarks(view)) == 0
    assert not any(handle.visible for _, handle in view.person.meshes)


def test_the_slider_shows_an_earlier_frame_again(view):
    someone_moves(view.timeline, 1)

    np.testing.assert_allclose(landmarks(view), MARKERS + 0.01, atol=1e-6)
    assert all(handle.visible for _, handle in view.person.meshes)
    assert (view._status.value, view._reba.value) == ("tracking", "4")
    assert view.timeline._time.value == "0.03"


def test_the_hands_are_shown_with_their_frame():
    from rtcosmik.hands.stream import Hands
    view = RunView(settings.joint_angles_names, FS)
    try:
        hands = np.full((42, 3), np.nan)
        hands[21:] = [0.1, 0.2, 0.3]                # the left hand only
        view.show(0, FrameResult(FrameStatus.LOST, hands=Hands(hands, np.array([0, 1]),
                                                              np.full(2, np.nan))))
        view.show(1, FrameResult(FrameStatus.LOST))
        assert len(view._points["hands"][0].points) == 0

        someone_moves(view.timeline, 0)
        np.testing.assert_allclose(view._points["hands"][0].points, hands[21:], atol=1e-6)
    finally:
        view.close()


def test_a_run_going_on_does_not_take_the_page_from_who_looks_back(view):
    someone_moves(view.timeline, 1)
    view.show(3, FrameResult(FrameStatus.LOST))
    assert view.timeline.slider.value == 1 and view.timeline.slider.max == 3

    someone_moves(view.timeline, 3)             # back at the end, it follows again
    view.show(4, FrameResult(FrameStatus.LOST))
    assert view.timeline.slider.value == 4


def test_the_plots_hold_the_whole_run(view):
    view.draw_plots()

    times, angles = view.plots["joint_angles"].data[0], np.array(view.plots["joint_angles"].data[1:])
    np.testing.assert_allclose(times, [0.0, 1 / FS, 2 / FS])
    assert angles[3, 1] == pytest.approx(np.degrees(0.5))
    assert np.isnan(angles[:, 2]).all()         # lost: nothing measured
    np.testing.assert_array_equal(view.plots["status"].data[1], [0, 1, 3])
    np.testing.assert_array_equal(view.plots["reba"].data[1], [np.nan, 4, np.nan])


@needs_sample
def test_looking_back_shows_the_images_of_then():
    view = RunView(settings.joint_angles_names, FS, Calibration.load(SAMPLE_CAMERAS, [0, 2]))
    try:
        for frame in range(FS):         # 1 s, each frame a little brighter
            image = np.full((720, 1280, 3), 5 * frame, np.uint8)
            view.show(frame, FrameResult(FrameStatus.LOST), [image, image])
        kept = {id(state.images) for state in view.timeline._states}
        assert len(kept) == 10          # images are kept ten times a second
        someone_moves(view.timeline, 9)
        assert abs(view._images[0].image.mean() - 5 * 8) < 2    # frame 8's, the last before it
    finally:
        view.close()


def test_it_plays_at_the_runs_speed_up_to_the_end():
    page, drawn, done = Page(), [], threading.Event()
    try:
        def draw(frame, state):
            drawn.append((frame, state, time.monotonic()))
            if frame == 19:
                done.set()
        timeline = Timeline(page, FS, draw, follow=False)
        for frame in range(20):
            timeline.add(frame, f"state {frame}")
        assert not drawn
        timeline.go(0)
        started = time.monotonic()
        timeline.play()
        assert done.wait(5.0)
        assert 0.4 < time.monotonic() - started < 1.0       # 19 frames at 40 a second
        frames = [frame for frame, _, _ in drawn]
        assert frames == sorted(frames) and drawn[-1][1] == "state 19"
        timeline.pause()
        assert timeline._button.label == "Play"
    finally:
        page.close()
