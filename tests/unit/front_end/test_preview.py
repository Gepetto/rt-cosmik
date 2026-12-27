"""The previews of a rig, drawn in the viewer.

Each set of frames is drawn as its mode says: the images, the estimator's
landmarks over them, or the views fused in 3D. Live, the sets are read as the
pipeline reads them, so a camera that stops does not freeze the preview. The
estimator is a stub, so no GPU.
"""
import logging
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")))

from rtcosmik.calibration import Calibration      # noqa: E402
from rtcosmik.camera.camera import FrameSet, NewestFrames      # noqa: E402
from rtcosmik.config_loader import settings      # noqa: E402
from rtcosmik.front_end import Views      # noqa: E402
from rtcosmik.front_end import preview as preview_module      # noqa: E402
from rtcosmik.front_end.preview import Preview, preview_live, show_newest      # noqa: E402
from rtcosmik.utils.mp_utils import create_camera_shared_ressources      # noqa: E402

SHAPE = (72, 128, 3)
K = np.array([[100.0, 0.0, 64.0], [0.0, 100.0, 36.0], [0.0, 0.0, 1.0]])
J = len(settings.marker_names)


class Rig:
    """Shared memory as camera processes fill it, read as the pipeline reads it."""

    def __init__(self, num_cameras):
        (self.buffers, self.stamps, self.locks, self.counters, _, _) = \
            create_camera_shared_ressources(num_cameras, SHAPE)
        self.now = 0.0
        self.reader = NewestFrames(self.counters, self.buffers, self.locks, self.stamps, SHAPE,
                                   logger=logging.getLogger("rig"), clock=lambda: self.now)

    def grab(self, i, value):
        with self.locks[i]:
            np.frombuffer(self.buffers[i], dtype=np.uint8)[:] = value
            self.stamps[i].value = b"1797156000.250000"
            self.counters[i].value += 1


@pytest.fixture
def previews():
    """Makes previews, and closes their pages."""
    made = []

    def make(*args, **kwargs):
        made.append(Preview(*args, **kwargs))
        return made[-1]
    yield make
    for preview in made:
        preview.close()


def halves(preview):
    """The mean of each of the two cameras' images, as shown."""
    return tuple(preview.page._images[index].image.mean() for index in (0, 1))


def test_a_stopped_camera_does_not_freeze_the_preview(previews):
    # The previews used to wait for a new frame from every camera.
    rig = Rig(2)
    preview = previews("cameras", camera_ids=[0, 2])
    preview.page._image_period = 0.0
    rig.grab(0, 10)
    rig.grab(1, 20)
    assert show_newest(rig.reader, preview)
    assert halves(preview) == (10, 20)

    # Camera 2 stops; camera 0 goes on.
    rig.now = 0.1
    rig.grab(0, 11)
    assert not show_newest(rig.reader, preview)       # not yet offline: waited for
    rig.now = 0.7
    rig.grab(0, 12)
    assert show_newest(rig.reader, preview)           # offline: left out
    assert halves(preview) == (12, 20)                # its last image stays


def test_the_images_need_no_calibration(previews):
    preview = previews("cameras", camera_ids=[0, 2])
    preview.show([np.full(SHAPE, 60, np.uint8), np.full(SHAPE, 180, np.uint8)], 0.0)
    assert halves(preview) == (60, 180)


class StubFrontEnd:
    """Every view sees the same landmarks; draw() paints the images white."""

    def __init__(self, poses):
        self.poses = poses

    def __call__(self, frames):
        cameras = list(range(len(frames)))
        return Views([None] * len(frames), [self.poses] * len(frames), None, cameras), {}

    def draw(self, frames):
        return [np.full_like(frame, 255) for frame in frames]


def test_the_landmarks_are_drawn_over_each_view(previews):
    front_end = StubFrontEnd(np.ones((J, 3)))
    preview = previews("landmarks", camera_ids=[0, 2], front_end=front_end)
    preview.show([np.zeros(SHAPE, np.uint8)] * 2, 0.0)
    assert halves(preview) == (255, 255)              # the estimator's drawing


def test_the_fused_points_are_drawn_in_3d_by_side(previews):
    # Two cameras at the same place see the person 2 m ahead: the fused points
    # are theirs, in the world, which is the reference camera's frame here.
    calibration = Calibration(intrinsics=[K, K], projections=np.stack([np.eye(3, 4)] * 2),
                              world_R=np.eye(3), world_T=np.zeros(3), cameras=(0, 2))
    poses = np.random.default_rng(0).normal(0.0, 0.3, (J, 3)) + [0.0, 0.0, 2.0]
    preview = previews("fused", camera_ids=[0, 2], calibration=calibration,
                       front_end=StubFrontEnd(poses), settings=settings)
    preview.show([np.zeros(SHAPE, np.uint8)] * 2, 0.0)

    points, colours = preview.page._points["fused"]
    np.testing.assert_allclose(points.points, poses, atol=1e-6)
    right, left = settings.marker_names.index("RKNE"), settings.marker_names.index("LKNE")
    assert colours[right].tolist() != colours[left].tolist()
    # The reference camera's own landmarks, beside the fused ones.
    np.testing.assert_allclose(preview.page._points["camera_0"][0].points, poses, atol=1e-6)
    assert preview.page._images[0].image.max() > 0    # with the images, the points on them


class ShortRig:
    """A rig that gives one set of images, then stops."""
    made = []

    def __init__(self, settings, cameras, cam_params=None, logger=None):
        self.given, self.sets = (list(cameras), cam_params), 1
        ShortRig.made.append(self)

    def stopping(self):
        return not self.sets

    def read(self):
        self.sets -= 1
        return FrameSet([np.full(SHAPE, 60, np.uint8)] * 2, [1797156000.0] * 2, [1, 1], None)

    def run(self, work):
        work()
        return 0


@pytest.mark.parametrize("calibrated", [False, True])
def test_a_live_preview_opens_the_calibrated_cameras_or_the_attached_ones(monkeypatch, calibrated):
    shown = []

    class Page:
        web_url, port = "http://127.0.0.1:8080", 8080

        def __init__(self, mode, camera_ids, *_):
            pass

        def show(self, frames, captured):
            shown.append((len(frames), captured))

        def close(self):
            shown.append("closed")

    monkeypatch.setattr(preview_module, "CameraRig", ShortRig)
    monkeypatch.setattr(preview_module, "Preview", Page)
    # The calibration may put another camera first: the preview follows its order.
    monkeypatch.setattr(preview_module.Calibration, "load", lambda path, cameras: SimpleNamespace(
        intrinsics=[K, K], cameras=(2, 0)))
    cam_params = "rig" if calibrated else None

    assert preview_live(settings, "cameras", [0, 2], cam_params) == 0

    assert ShortRig.made[-1].given == ([2, 0] if calibrated else [0, 2], cam_params)
    assert shown == [(2, 1797156000.0), "closed"]
