"""NLF is always handed one box per camera, so it never compiles itself again live.

NLF compiles itself for each new number of boxes in its batch, on the second
call with it, for seconds (measured: 3.8 s for 3 boxes out of 4). A view
without a box -- the person out of it for more than ten frames, or its camera
offline (ticket 24) -- gets the whole image as a placeholder box instead, and
NLF's output for it is dropped: what comes out is as if it had had no box.
"""
from types import SimpleNamespace

import torch

from rtcosmik.front_end.nlf.estimator import NLFEstimator
from rtcosmik.front_end.views import extract_views

W, H = 1280, 720
PERSON = (100.0, 100.0, 200.0, 400.0, 0.9)     # x1, y1, x2, y2, confidence
JOINTS = 3


class _Boxes:
    def __init__(self, boxes):
        self.xyxy = torch.tensor([b[:4] for b in boxes], dtype=torch.float32).reshape(-1, 4)
        self.conf = torch.tensor([b[4] for b in boxes], dtype=torch.float32).reshape(-1)

    def __len__(self):
        return len(self.conf)


class _NLF:
    """Records the boxes it is given; one person per box, as NLF returns them."""

    def __init__(self):
        self.boxes = None

    def estimate_poses_batched(self, imgs, boxes, **kwargs):
        self.boxes = [box.clone() for box in boxes]
        return {"poses2d": [torch.ones(len(box), JOINTS, 2) for box in boxes],
                "poses3d": [torch.ones(len(box), JOINTS, 3) for box in boxes],
                "uncertainties": [torch.full((len(box), JOINTS), 0.03) for box in boxes]}  # a person


def _estimator(detections):
    """An estimator without its models, whose detector sees ``detections``:
    per view, a list of boxes."""
    cameras = len(detections)
    estimator = NLFEstimator.__new__(NLFEstimator)     # no models are loaded
    estimator.device, estimator.geom_dtype, estimator.C = "cpu", torch.float32, cameras
    estimator.W, estimator.H = W, H
    estimator._locked_boxes_xyxy = [None] * cameras
    estimator._lock_missing_count = [0] * cameras
    estimator.imgsz, estimator.conf, estimator.Kt, estimator.weights = 640, 0.2, None, None
    estimator.preprocess_batch = lambda frames: None
    estimator.yolo = SimpleNamespace(predict=lambda frames, **kwargs: [
        SimpleNamespace(boxes=_Boxes(boxes)) for boxes in detections])
    estimator._start_tracking("every_frame")
    estimator.layout = None    # per-view detection
    estimator.backend, estimator.nlf0 = "torchscript", _NLF()
    return estimator


def test_a_view_without_a_box_gets_the_whole_image():
    estimator = _estimator([[PERSON], [], [PERSON]])

    estimator.estimate_from_frames([None] * 3)

    assert [len(box) for box in estimator.nlf0.boxes] == [1, 1, 1]
    assert estimator.nlf0.boxes[1].tolist() == [[0.0, 0.0, W - 1.0, H - 1.0]]


def test_the_output_for_the_placeholder_is_dropped():
    estimator = _estimator([[PERSON], [], [PERSON]])

    out, _, _, _ = estimator.estimate_from_frames([None] * 3)

    assert [len(view) for view in out["poses2d"]] == [1, 0, 1]
    assert [len(view) for view in out["poses3d"]] == [1, 0, 1]
    assert [len(view) for view in out["uncertainties"]] == [1, 0, 1]
    views = extract_views(out, 3)
    assert views.valid_cam_ids == [0, 2]
    assert views.poses3d[1] is None


def test_a_frame_where_every_view_has_a_box_is_handed_over_unchanged():
    estimator = _estimator([[PERSON], [PERSON]])

    out, _, _, _ = estimator.estimate_from_frames([None] * 2)

    assert [box.tolist() for box in estimator.nlf0.boxes] == [[[100.0, 100.0, 100.0, 300.0]]] * 2
    assert [len(view) for view in out["poses2d"]] == [1, 1]
