"""The live viewer (LiveView): what it shows of each frame, and to whom."""
import os

import numpy as np
import psutil
import pytest

from rtcosmik.calibration import Calibration
from rtcosmik.config_loader import settings
from rtcosmik.pipeline.frame_pipeline import CalibratedModel, FrameResult, FrameStatus
from rtcosmik.viewer.live_view import LiveView

from .test_comfi_scene import SAMPLE_CAMERAS, human, needs_sample
from .test_run_view import calibrated_with_hands, drawn_with

pytestmark = needs_sample
START = 1_765_650_000.0
IMAGE = np.full((720, 1280, 3), 128, np.uint8)
MARKERS = np.zeros((len(settings.marker_names), 3)) + [0.0, 0.0, 1.0]


@pytest.fixture
def view():
    view = LiveView(Calibration.load(SAMPLE_CAMERAS, [0, 2]), images_per_s=10)
    yield view
    view.close()


def calibrated():
    person = human()
    return np.array(person.q0, dtype=float), CalibratedModel(
        person.model, person.model.createData(), person.visual_model, person.collision_model)


def person_meshes(view):
    return [handle for _, handle in view.person.meshes]


def test_it_is_served_on_this_computer_only(view):
    addresses = {tuple(c.laddr) for c in psutil.Process(os.getpid()).connections("inet")
                 if c.status == psutil.CONN_LISTEN and c.laddr.port == view.port}
    assert {ip for ip, _ in addresses} == {"127.0.0.1"}
    assert view.web_url == f"http://127.0.0.1:{view.port}"


def test_a_second_session_takes_another_port(view):
    second = LiveView(view.calibration)
    try:
        assert second.port != view.port
    finally:
        second.close()


def test_the_person_and_the_landmarks_follow_each_frame(view):
    q, model = calibrated()
    view.show(FrameResult(FrameStatus.CALIBRATING, markers=MARKERS, q=q, calibrated_model=model),
              [IMAGE, IMAGE], START)
    before = np.array([handle.position for handle in person_meshes(view)])
    moved = q.copy()
    moved[0] += 0.5
    markers = MARKERS + [0.5, 0.0, 0.0]
    markers[3] = np.nan                     # one not seen: left out
    view.show(FrameResult(FrameStatus.TRACKING, markers=markers, q=moved, reba={"reba": 4}),
              [IMAGE, IMAGE], START + 0.025)

    after = np.array([handle.position for handle in person_meshes(view)])
    assert len(before) > 10
    np.testing.assert_allclose(after - before, np.tile([0.5, 0.0, 0.0], (len(before), 1)), atol=1e-6)
    np.testing.assert_allclose(view._points["landmarks"][0].points, np.delete(markers, 3, axis=0), atol=1e-6)
    assert (view._status.value, view._reba.value) == ("tracking", "4")


def test_a_lost_person_is_not_left_on_the_page(view):
    q, model = calibrated()
    view.show(FrameResult(FrameStatus.CALIBRATING, markers=MARKERS, q=q, calibrated_model=model),
              [IMAGE, IMAGE], START)
    view.show(FrameResult(FrameStatus.TRACKING, markers=MARKERS, q=q, reba={"reba": 4}),
              [IMAGE, IMAGE], START + 0.0125)
    assert view._reba.value == "4"
    view.show(FrameResult(FrameStatus.LOST), [IMAGE, IMAGE], START + 0.025)
    assert view._reba.value == ""
    assert not any(handle.visible for handle in person_meshes(view))
    assert len(view._points["landmarks"][0].points) == 0 and view._status.value == "lost"

    view.show(FrameResult(FrameStatus.TRACKING, markers=MARKERS, q=q), [IMAGE, IMAGE], START + 0.05)
    assert all(handle.visible for handle in person_meshes(view))


def test_the_hands_seen_are_drawn_beside_the_landmarks(view):
    from rtcosmik.hands.stream import Hands
    q, model = calibrated()
    view.show(FrameResult(FrameStatus.CALIBRATING, markers=MARKERS, q=q, calibrated_model=model),
              [IMAGE, IMAGE], START)
    assert "hands" not in view._points              # a run without hands: as it was
    hands = np.full((42, 3), np.nan)
    hands[:21] = [0.3, 0.0, 1.0]                     # the right hand only
    view.show(FrameResult(FrameStatus.TRACKING, markers=MARKERS, q=q,
                          hands=Hands(hands, np.array([2, 0]), np.array([0.5, np.nan]))),
              [IMAGE, IMAGE], START + 0.025)
    np.testing.assert_allclose(view._points["hands"][0].points, hands[:21], atol=1e-6)

    view.show(FrameResult(FrameStatus.LOST), [IMAGE, IMAGE], START + 0.05)
    assert len(view._points["hands"][0].points) == 0


def test_a_person_with_hands_is_drawn_with_the_fingers_seen_last(view):
    q, calibrated, (first, second) = calibrated_with_hands()
    view.show(FrameResult(FrameStatus.CALIBRATING, markers=MARKERS, q=q, calibrated_model=calibrated,
                          fingers=np.full(40, np.nan)), [IMAGE, IMAGE], START)
    assert drawn_with(view.person, calibrated, q, np.zeros(40))       # not seen yet: straight
    view.show(FrameResult(FrameStatus.TRACKING, markers=MARKERS, q=q, fingers=first),
              [IMAGE, IMAGE], START + 0.025)
    assert drawn_with(view.person, calibrated, q, first)
    view.show(FrameResult(FrameStatus.LOST), [IMAGE, IMAGE], START + 0.05)
    # The left hand not seen any more: it keeps its fingers.
    view.show(FrameResult(FrameStatus.TRACKING, markers=MARKERS, q=q,
                          fingers=np.concatenate([second[:20], np.full(20, np.nan)])),
              [IMAGE, IMAGE], START + 0.075)
    assert drawn_with(view.person, calibrated, q, np.concatenate([second[:20], first[20:]]))


def test_a_new_person_replaces_the_last(view):
    q, model = calibrated()
    for k in range(2):
        view.show(FrameResult(FrameStatus.CALIBRATING, markers=MARKERS, q=q,
                              calibrated_model=model), [IMAGE, IMAGE], START + k)
    names = [handle.name for handle in person_meshes(view)]
    assert len(names) == len(set(names))
    assert all(handle.visible for handle in person_meshes(view))


def test_images_are_shown_ten_times_a_second(view, monkeypatch):
    shown = []
    monkeypatch.setattr(view, "show_image", lambda index, rgb: shown.append(index))
    for frame in range(80):                 # 2 s at 40 fps, the capture times jittered
        view.show(FrameResult(FrameStatus.LOST), [IMAGE, None],
                  START + frame / 40 + (0.002 if frame % 2 else -0.002))
    assert shown == [0] * 20                # the second camera is off


def test_the_landmarks_are_drawn_where_the_camera_sees_them(view):
    from rtcosmik.viewer.page import camera_in_world
    axes, centre = camera_in_world(view.calibration, 1)
    ahead, behind = centre + 2.0 * axes[:, 2], centre - 2.0 * axes[:, 2]
    pixels, in_front = view._pixels(1, np.array([ahead, behind]))
    assert in_front.tolist() == [True, False]
    K = view.calibration.intrinsics[1]
    np.testing.assert_allclose(pixels, [[K[0, 2], K[1, 2]]], atol=1e-6)   # on its axis
