"""The previews of a rig, drawn in the viewer (ticket 74, slice 3; ticket 73).

Each set of frames is drawn as its mode says: the images, the estimator's
landmarks over them, or the views fused in 3D. Live, the sets are read as the
pipeline reads them, so a camera that stops does not freeze the preview. The
recording is read back from a file; the estimator is a stub, so no GPU.
"""
import logging
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")))

from rtcosmik.calibration import Calibration      # noqa: E402
from rtcosmik.camera.camera import NewestFrames      # noqa: E402
from rtcosmik.config_loader import settings      # noqa: E402
from rtcosmik.front_end import Views      # noqa: E402
from rtcosmik.front_end.preview import Preview, show_newest      # noqa: E402
from rtcosmik.utils.mp_utils import create_camera_shared_ressources      # noqa: E402

from ..viewer.recording import Recorded      # noqa: E402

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
            self.stamps[i].value = b"2026-12-13 10:00:00.250000"
            self.counters[i].value += 1


def images(rows, camera_id):
    """The frames at which camera ``camera_id``'s image was drawn, and the images."""
    path = f"/world/cameras/camera_{camera_id}/image"
    drawn = [(frame, values["EncodedImage:blob"]) for frame, values in rows.get(path, [])
             if frame is not None and "EncodedImage:blob" in values]
    return ([frame for frame, _ in drawn],
            [cv2.imdecode(np.asarray(blob[0], np.uint8), cv2.IMREAD_COLOR) for _, blob in drawn])


def test_a_stopped_camera_does_not_freeze_the_preview(tmp_path):
    # Ticket 73: the previews waited for a new frame from every camera.
    rig = Rig(2)
    recorded = Recorded(tmp_path / "preview.rrd")
    preview = Preview(recorded.stream, "images", camera_ids=[0, 2])
    rig.grab(0, 10)
    rig.grab(1, 20)
    assert show_newest(rig.reader, preview, 0)

    # Camera 2 stops; camera 0 goes on.
    rig.now = 0.1
    rig.grab(0, 11)
    assert not show_newest(rig.reader, preview, 1)       # not yet offline: waited for
    rig.now = 0.7
    rig.grab(0, 12)
    assert show_newest(rig.reader, preview, 1)           # offline: left out
    rows = recorded.read()

    assert images(rows, 0)[0] == [0, 1]
    assert images(rows, 2)[0] == [0]


def test_the_images_need_no_calibration(tmp_path):
    recorded = Recorded(tmp_path / "preview.rrd")
    preview = Preview(recorded.stream, "images", camera_ids=[0, 2])
    preview.show(0, [np.full(SHAPE, 60, np.uint8), np.full(SHAPE, 180, np.uint8)])
    rows = recorded.read()

    for camera_id, value in ((0, 60), (2, 180)):
        frames, shown = images(rows, camera_id)
        assert frames == [0] and abs(float(shown[0].mean()) - value) < 2


class StubFrontEnd:
    """Every view sees the same landmarks; draw() paints the images white."""

    def __init__(self, poses):
        self.poses = poses

    def __call__(self, frames):
        cameras = list(range(len(frames)))
        return Views([None] * len(frames), [self.poses] * len(frames), None, cameras), {}

    def draw(self, frames):
        return [np.full_like(frame, 255) for frame in frames]


def test_the_landmarks_are_drawn_over_each_view(tmp_path):
    recorded = Recorded(tmp_path / "preview.rrd")
    front_end = StubFrontEnd(np.ones((J, 3)))
    preview = Preview(recorded.stream, "landmarks", camera_ids=[0, 2], front_end=front_end)
    preview.show(0, [np.zeros(SHAPE, np.uint8)] * 2)
    rows = recorded.read()

    for camera_id in (0, 2):
        assert images(rows, camera_id)[1][0].mean() > 250       # the estimator's drawing


def test_the_fused_points_are_drawn_in_3d_by_side(tmp_path):
    # Two cameras at the same place see the person 2 m ahead: the fused points
    # are theirs, in the world, which is the reference camera's frame here.
    calibration = Calibration(intrinsics=[K, K], projections=np.stack([np.eye(3, 4)] * 2),
                              world_R=np.eye(3), world_T=np.zeros(3), cameras=(0, 2))
    poses = np.random.default_rng(0).normal(0.0, 0.3, (J, 3)) + [0.0, 0.0, 2.0]
    recorded = Recorded(tmp_path / "preview.rrd")
    preview = Preview(recorded.stream, "fused", camera_ids=[0, 2], calibration=calibration,
                      front_end=StubFrontEnd(poses), settings=settings)
    preview.show(0, [np.zeros(SHAPE, np.uint8)] * 2)
    rows = recorded.read()

    np.testing.assert_allclose(Recorded.at(rows, "/world/markers/fused", "Points3D:positions", 0),
                               poses, atol=1e-6)
    colours = Recorded.at(rows, "/world/markers/fused", "Points3D:colors", 0)
    right, left = settings.marker_names.index("RKNE"), settings.marker_names.index("LKNE")
    assert colours[right] != colours[left]
    # The reference camera's own landmarks, beside the fused ones.
    np.testing.assert_allclose(Recorded.at(rows, "/world/markers/camera_0", "Points3D:positions", 0),
                               poses, atol=1e-6)
    assert images(rows, 0)[0] == [0]                     # with the images
