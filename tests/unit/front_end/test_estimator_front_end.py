"""EstimatorFrontEnd: the one way to run an estimator on frames.

The estimator is faked (no GPU, no model): a PoseEstimator that answers with
fixed 2D points and a fixed tracked box, so what the front end does around it
is what is tested.
"""
import numpy as np
import pytest
import torch

import rtcosmik.front_end.estimator as module
from rtcosmik.config_loader import settings
from rtcosmik.front_end.estimator import EstimatorFrontEnd, PoseEstimator

POINTS = [[20.0, 30.0], [40.0, 30.0], [60.0, 30.0]]
BOX = [10.0, 10.0, 70.0, 50.0]       # x, y, width, height


def camera_matrix(width, height):
    return np.array([[width, 0.0, width / 2], [0.0, width, height / 2], [0.0, 0.0, 1.0]])


K = camera_matrix(80, 60)


class FakeEstimator(PoseEstimator):
    built = []

    def __init__(self, **arguments):
        self.arguments = arguments
        self.Kt = torch.zeros((len(arguments["cam_Ks"]), 3, 3))
        self.held_views = (1,)
        FakeEstimator.built.append(self)

    def estimate_from_frames(self, frames):
        out = {"poses2d": [torch.tensor([POINTS]) for _ in frames],
               "poses3d": [torch.full((1, 3, 3), 1000.0) for _ in frames],
               "uncertainties": [torch.zeros((0, 3)) for _ in frames]}
        return out, {"pose_ms": 1.0}, None, [torch.tensor([BOX]) for _ in frames]


@pytest.fixture
def front_end(monkeypatch):
    chosen = []
    FakeEstimator.built = []
    monkeypatch.setattr(module, "estimator_class",
                        lambda settings, pose_estimator=None: chosen.append(pose_estimator) or FakeEstimator)
    monkeypatch.setattr(module, "estimator_arguments",
                        lambda settings, cameras, pose_estimator=None: {"cameras": cameras})
    return chosen


def test_the_views_carry_the_held_ones_and_the_cameras_come_from_the_intrinsics(front_end):
    built = EstimatorFrontEnd(settings, [K] * 2, image_size=(80, 60))
    views, timings = built([np.zeros((60, 80, 3), np.uint8)] * 2)
    assert FakeEstimator.built[0].arguments["cameras"] == 2
    assert views.valid_cam_ids == [0, 1] and views.held == (1,) and timings == {"pose_ms": 1.0}
    np.testing.assert_allclose(views.poses3d[0], np.ones((3, 3)))   # metres


def test_the_estimator_is_the_settings_unless_one_is_asked_for(front_end):
    matrix = camera_matrix(settings.width, settings.height)
    EstimatorFrontEnd(settings, [matrix])
    EstimatorFrontEnd(settings, [matrix], pose_estimator="nlf")
    assert front_end == [settings.pose_estimator, "nlf"]


def test_draw_shows_the_last_frames_landmarks_and_tracked_box(front_end):
    built = EstimatorFrontEnd(settings, [K] * 2, image_size=(80, 60))
    frames = [np.zeros((60, 80, 3), np.uint8)] * 2
    with pytest.raises(RuntimeError, match="estimated first"):
        built.draw(frames)
    built(frames)

    drawn = built.draw(frames)

    assert len(drawn) == 2 and not frames[0].any()          # the frames given are untouched
    for image in drawn:
        assert tuple(image[10, 40]) == (0, 255, 0)          # the box's top edge, green
        around = image[27:34, 37:44].reshape(-1, 3)       # a landmark, yellow (anti-aliased)
        assert (around == (0, 255, 255)).all(axis=1).any()


@pytest.mark.parametrize("size", [(640, 480), (1920, 1080), (1280, 960)])
def test_images_of_another_size_than_the_calibrations_are_refused(front_end, size):
    """At 640x480 with a calibration at 1280x720, the person was drawn 0.8 m off."""
    matrix = camera_matrix(1280, 720)
    with pytest.raises(RuntimeError, match=f"{size[0]}x{size[1]}.*calibrat"):
        EstimatorFrontEnd(settings, [matrix] * 2, image_size=size)
    assert FakeEstimator.built == [], "refused before anything loads"
    EstimatorFrontEnd(settings, [matrix] * 2, image_size=(1280, 720))


def test_a_lens_off_its_images_centre_is_not_another_size(front_end):
    """COMFI's 72 calibrations: up to 7 % of the image."""
    matrix = camera_matrix(1280, 720)
    matrix[:2, 2] += (-0.04 * 1280, 0.07 * 720)
    EstimatorFrontEnd(settings, [matrix], image_size=(1280, 720))


def test_a_gpu_the_computer_does_not_have_is_refused_by_its_name(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(RuntimeError, match="cuda:7.*settings.device"):
        PoseEstimator("detector.engine", (80, 60), [K], [0], device="cuda:7")
