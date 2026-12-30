"""The live viewer (LiveView): what it shows of each frame, and to whom."""
import os
from types import SimpleNamespace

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
    # The body's three landmarks of that hand would cover it; the left hand's stay.
    assert len(view._points["landmarks"][0].points) == len(MARKERS) - 3

    view.show(FrameResult(FrameStatus.LOST), [IMAGE, IMAGE], START + 0.05)
    assert len(view._points["hands"][0].points) == 0


def test_the_close_up_follows_the_hands_until_it_is_unticked(view, monkeypatch):
    from rtcosmik.hands.stream import Hands
    far, towards = np.array([0.0, -3.0, 2.0]), np.array([0.0, 0.0, 1.0])
    browser = SimpleNamespace(camera=SimpleNamespace(position=far, look_at=towards, fov=1.3,
                                                     up_direction=np.array([0.0, 0.0, 1.0])))
    monkeypatch.setattr(view.server, "get_clients", lambda: {0: browser})

    def show(k, x):
        points = np.full((42, 3), np.nan)
        points[:21], points[21:] = [x - 0.2, 0.0, 1.0], [x + 0.2, 0.0, 1.2]
        hands = Hands(points, np.array([2, 2]), np.array([0.5, 0.5])) if np.isfinite(x) else None
        view.show(FrameResult(FrameStatus.TRACKING, markers=MARKERS, hands=hands), [IMAGE, IMAGE],
                  START + k / 40)

    view.show(FrameResult(FrameStatus.TRACKING, markers=MARKERS), [IMAGE, IMAGE], START)
    assert view._close_up is None                   # a run without hands: as it was
    show(1, 0.0)
    np.testing.assert_array_equal(browser.camera.position, far)
    view._close_up.value = True
    for k in range(2, 122):
        show(k, 1.0)                                # they are 1 m aside
    np.testing.assert_allclose(browser.camera.look_at, [1.0, 0.0, 1.1], atol=0.01)
    offset = browser.camera.position - browser.camera.look_at
    assert 0.3 < np.linalg.norm(offset) < 0.8
    np.testing.assert_allclose(offset / np.linalg.norm(offset), (far - towards) / np.linalg.norm(far - towards))
    browser.camera.position = browser.camera.look_at + [0.0, 0.0, 1.0]     # turned with the mouse
    show(122, 1.0)
    np.testing.assert_allclose(browser.camera.position - browser.camera.look_at, [0.0, 0.0, 1.0], atol=1e-6)
    show(123, np.nan)                               # not seen: it stays
    np.testing.assert_allclose(browser.camera.look_at, [1.0, 0.0, 1.1], atol=0.01)

    view._close_up.value = False
    show(124, 1.0)
    np.testing.assert_array_equal(browser.camera.position, far)
    np.testing.assert_array_equal(browser.camera.look_at, towards)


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


K = np.array([[700.0, 0.0, 640.0], [0.0, 700.0, 360.0], [0.0, 0.0, 1.0]])


@pytest.fixture
def worn_view():
    view = LiveView(Calibration.load(SAMPLE_CAMERAS, [0, 2]), images_per_s=10, worn_matrix=K)
    yield view
    view.close()


def test_a_worn_camera_is_drawn_where_it_is_while_it_is_known(worn_view):
    from rtcosmik.calibration.worn_camera import Marker, WornView
    result = FrameResult(FrameStatus.TRACKING, markers=MARKERS)
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    pose = np.c_[turn, -turn @ [0.5, 0.2, 1.7]]                  # a camera at (0.5, 0.2, 1.7)
    marker = Marker(np.eye(3), np.array([0.4, 0.1, 0.8]), 0.2)

    worn_view.show(result, [IMAGE, IMAGE], START, WornView(IMAGE, K, None, None), None)
    assert not worn_view._worn.visible and worn_view._worn_status.value == "marker not placed yet"
    assert worn_view._worn_help.visible and "white border" in worn_view._worn_help.content
    worn_view.show(result, [IMAGE, IMAGE], START + 0.2, WornView(IMAGE, K, None, pose, "marker"), marker)
    assert worn_view._worn.visible and worn_view._worn_status.value == "located by the marker"
    assert not worn_view._worn_help.visible
    np.testing.assert_allclose(worn_view._worn.position, [0.5, 0.2, 1.7], atol=1e-9)
    np.testing.assert_allclose(worn_view._marker.position, marker.t)
    worn_view.show(result, [IMAGE, IMAGE], START + 0.3, WornView(IMAGE, K, None, pose, "scene"), marker)
    assert worn_view._worn.visible and worn_view._worn_status.value == "followed by the scene"
    worn_view.show(result, [IMAGE, IMAGE], START + 0.4, WornView(IMAGE, K, None, None), marker)
    assert not worn_view._worn.visible and worn_view._worn_status.value == "lost: show it the marker"
    worn_view.show(result, [IMAGE, IMAGE], START + 0.6, None, marker)
    assert not worn_view._worn.visible and worn_view._worn_status.value == "no image"


def test_the_worn_cameras_image_has_the_points_only_when_it_is_located(worn_view, monkeypatch):
    from rtcosmik.calibration.worn_camera import WornView
    shown = {}
    monkeypatch.setattr(worn_view, "show_image", lambda index, rgb: shown.update({index: rgb}))
    result = FrameResult(FrameStatus.TRACKING, markers=np.zeros((1, 3)) + [0.0, 0.0, 2.0])
    pose = np.c_[np.eye(3), np.zeros(3)]                         # the point 2 m ahead: the middle

    worn_view.show(result, [IMAGE, IMAGE], START, WornView(IMAGE, K, None, None), None)
    assert set(shown) == {0, 1, 2} and (shown[2] == 128).all()
    worn_view.show(result, [IMAGE, IMAGE], START + 0.2, WornView(IMAGE, K, None, pose, "marker"), None)
    assert tuple(shown[2][180, 320]) == (230, 38, 38)


def test_the_scene_the_worn_camera_is_followed_by_is_drawn_when_asked(worn_view):
    from rtcosmik.calibration.worn_camera import WornView
    result, scene = FrameResult(FrameStatus.TRACKING, markers=MARKERS), np.random.rand(30, 3)
    pose = np.c_[np.eye(3), np.zeros(3)]

    worn_view.show(result, [IMAGE, IMAGE], START, WornView(IMAGE, K, None, pose, "scene", scene), None)
    np.testing.assert_allclose(worn_view._scene.points, scene, atol=1e-3)
    assert worn_view._scene.visible
    worn_view._show_scene.value = False
    worn_view.show(result, [IMAGE, IMAGE], START + 0.2, WornView(IMAGE, K, None, pose, "scene", scene), None)
    assert not worn_view._scene.visible


def test_without_a_worn_camera_the_page_says_nothing_of_it(view):
    view.show(FrameResult(FrameStatus.TRACKING, markers=MARKERS), [IMAGE, IMAGE], START)
    assert not hasattr(view, "_worn_status")


def test_the_page_is_seen_from_the_worn_camera_when_asked(worn_view, monkeypatch):
    from rtcosmik.calibration.worn_camera import WornView
    before = dict(position=np.array([0.0, -3.0, 2.0]), look_at=np.array([0.0, 0.0, 1.0]), fov=1.3,
                  up_direction=np.array([0.0, 0.0, 1.0]))
    camera = SimpleNamespace(**before)
    monkeypatch.setattr(worn_view.server, "get_clients", lambda: {0: SimpleNamespace(camera=camera)})
    result = FrameResult(FrameStatus.TRACKING, markers=MARKERS)
    turn = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])     # it looks along +y, upright
    seen = WornView(IMAGE, K, None, np.c_[turn, -turn @ [0.5, 0.2, 1.3]], "marker")

    worn_view.show(result, [IMAGE, IMAGE], START, seen, None)
    assert camera.position is before["position"]
    worn_view._close_up.value = True
    worn_view.show(result, [IMAGE, IMAGE], START + 0.1, seen, None)
    np.testing.assert_allclose(camera.position, [0.5, 0.2, 1.3], atol=1e-9)
    along = camera.look_at - camera.position
    np.testing.assert_allclose(along / np.linalg.norm(along), [0.0, 1.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(camera.up_direction, [0.0, 0.0, 1.0], atol=1e-9)
    assert camera.fov == pytest.approx(2 * np.arctan(360 / 700))
    assert not worn_view._worn.visible
    worn_view.show(result, [IMAGE, IMAGE], START + 0.2, WornView(IMAGE, K, None, None), None)
    np.testing.assert_allclose(camera.position, [0.5, 0.2, 1.3], atol=1e-9)       # lost: it stays

    worn_view._close_up.value = False
    worn_view.show(result, [IMAGE, IMAGE], START + 0.3, seen, None)
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(camera, name), value)
