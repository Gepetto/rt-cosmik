"""A view whose detection box was held from an earlier frame is flagged (ADR-0007).

When the detector misses the tracked person in a view, NLFEstimator keeps the
last box for up to ten frames, so NLF still estimates a pose from that region.
Such a view is flagged as held. The box selection runs on the CPU here, on an
estimator built without its models.
"""
from types import SimpleNamespace

import torch

from rtcosmik.front_end.nlf.estimator import NLFEstimator
from rtcosmik.front_end.views import Views, extract_views

PERSON = (100, 100, 200, 400, 0.9)          # x1, y1, x2, y2, confidence
NEARBY = (105, 100, 205, 400, 0.9)          # the same person, moved a little
ELSEWHERE = (900, 100, 1000, 400, 0.95)     # too far from the tracked box to match


class _Boxes:
    def __init__(self, boxes):
        self.xyxy = torch.tensor([b[:4] for b in boxes], dtype=torch.float32).reshape(-1, 4)
        self.conf = torch.tensor([b[4] for b in boxes], dtype=torch.float32).reshape(-1)

    def __len__(self):
        return len(self.conf)


def _detection(*boxes):
    """What the detector returns for one view: its boxes."""
    return SimpleNamespace(boxes=_Boxes(boxes))


def _estimator(cameras=1):
    estimator = NLFEstimator.__new__(NLFEstimator)     # no models are loaded
    estimator.device, estimator.geom_dtype, estimator.C = "cpu", torch.float32, cameras
    estimator._locked_boxes_xyxy = [None] * cameras
    estimator._lock_missing_count = [0] * cameras
    estimator._start_tracking("every_frame")
    return estimator


def _select(estimator, detection):
    """(number of boxes handed to NLF, held) for camera 0."""
    box, held = estimator._select_locked_box_xywh(detection, 0)
    return box.shape[0], held


def test_a_detection_of_the_tracked_person_is_not_held():
    estimator = _estimator()
    assert _select(estimator, _detection(PERSON)) == (1, False)
    assert _select(estimator, _detection(NEARBY)) == (1, False)


def test_without_a_detection_the_box_is_held_ten_frames_then_dropped():
    estimator = _estimator()
    _select(estimator, _detection(PERSON))
    assert [_select(estimator, _detection()) for _ in range(11)] == [(1, True)] * 10 + [(0, False)]


def test_without_a_matching_detection_the_box_is_held_then_another_is_taken():
    estimator = _estimator()
    _select(estimator, _detection(PERSON))
    assert ([_select(estimator, _detection(ELSEWHERE)) for _ in range(11)]
            == [(1, True)] * 10 + [(1, False)])


def test_the_estimator_publishes_which_views_were_held():
    estimator = _estimator(cameras=2)
    detections = iter([[_detection(PERSON), _detection(PERSON)],
                       [_detection(NEARBY), _detection()]])
    estimator.yolo = SimpleNamespace(predict=lambda frames, **kwargs: next(detections))
    estimator.imgsz, estimator.conf, estimator.Kt, estimator.weights = 640, 0.2, None, None
    estimator.W, estimator.H = 1280, 720
    estimator.preprocess_batch = lambda frames: None
    estimator._start_tracking("every_frame")
    estimator.layout = None    # per-view detection
    estimator.backend = "torchscript"
    estimator.nlf0 = SimpleNamespace(estimate_poses_batched=lambda imgs, boxes, **kwargs: {
        "poses2d": [torch.tensor([[[150.0, 120.0], [250.0, 380.0]]] * len(box)) for box in boxes],
        "uncertainties": [torch.full((len(box), 2), 0.03) for box in boxes]})  # a person

    estimator.estimate_from_frames([None, None])
    assert estimator.held_views == ()
    estimator.estimate_from_frames([None, None])
    assert estimator.held_views == (1,)


def test_views_carry_the_held_cameras_that_saw_someone():
    person = [torch.zeros(3, 2)]
    nlf_out = {"poses2d": [person, [], person],
               "poses3d": [[torch.zeros(3, 3)], [], [torch.zeros(3, 3)]]}

    views = extract_views(nlf_out, 3, held=(1, 2))

    assert views.valid_cam_ids == [0, 2]
    assert views.held == (2,)
    assert extract_views(nlf_out, 3).held == ()
    assert extract_views({}, 3, held=(0,)).held == ()
    assert Views([None], [None], None, []).held == ()
