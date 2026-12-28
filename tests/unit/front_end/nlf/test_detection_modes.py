"""How the detector sees the views (``settings.detection_mode``): one image per view,
or all of them tiled into one image (rtcosmik.front_end.tiling).

Which engine each mode loads, which camera counts are detected tiled, and, with a
stub detector, that the boxes found in the tiled image reach each view's tracking
in that view's pixels. On the GPU, opt-in (RTCOSMIK_GPU_TESTS=1): tiled and
per-view detection find the same person on the sample.
"""
import copy
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rtcosmik import model_weights
from rtcosmik.front_end import tiling
from rtcosmik.front_end.nlf.estimator import NLFEstimator

W, H = 1280, 720
K = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]])


def _engine(folder, name, meta):
    (folder / name).write_bytes(b"")
    (folder / f"{name}.meta").write_text(meta)


def _settings(folder, mode, tiled_imgsz=(736, 1280)):
    return SimpleNamespace(yolo_path=str(folder / "det.engine"), detection_mode=mode,
                           yolo_imgsz=640, yolo_tiled_imgsz=tiled_imgsz)


@pytest.fixture
def weights(tmp_path):
    for cameras in range(1, 7):
        _engine(tmp_path, f"det_b{cameras}.engine", f"{cameras},640")
    _engine(tmp_path, "det_tiled_736x1280.engine", "1,736x1280")
    return tmp_path


@pytest.mark.parametrize("cameras", [2, 3, 4])
def test_two_to_four_cameras_are_detected_tiled_with_the_tiled_engine(weights, cameras):
    settings = _settings(weights, "tiled")

    assert model_weights.detection_for(settings, cameras) == "tiled"
    assert model_weights.detector_engine(settings, cameras) == str(weights / "det_tiled_736x1280.engine")


@pytest.mark.parametrize("cameras", [1, 5, 6])
def test_other_camera_counts_are_detected_per_view_and_the_log_says_why(weights, cameras, caplog):
    settings = _settings(weights, "tiled")

    with caplog.at_level(logging.INFO, logger="rtcosmik.model_weights"):
        assert model_weights.detection_for(settings, cameras) == "per_view"
        assert model_weights.detector_engine(settings, cameras) == str(weights / f"det_b{cameras}.engine")
    assert f"tiled detection takes 2 to 4 cameras: each of the {cameras} views" in caplog.text


@pytest.mark.parametrize("cameras", [1, 4, 6])
def test_per_view_detection_loads_the_engine_of_the_camera_count(weights, cameras):
    settings = _settings(weights, "per_view")

    assert model_weights.detection_for(settings, cameras) == "per_view"
    assert model_weights.detector_engine(settings, cameras) == str(weights / f"det_b{cameras}.engine")


def test_the_tiled_engine_is_the_one_built_for_the_image_size_in_the_settings(weights):
    _engine(weights, "det_tiled_1088x1280.engine", "1,1088x1280")

    assert model_weights.detector_engine(_settings(weights, "tiled", (1088, 1280)), 4) \
        == str(weights / "det_tiled_1088x1280.engine")


def test_a_missing_tiled_engine_says_how_to_build_it(weights):
    with pytest.raises(FileNotFoundError, match=r"(?s)No detector engine for tiled detection at "
                                                r"640x1280 .*bash scripts/bash/fetch_models.sh"):
        model_weights.detector_engine(_settings(weights, "tiled", (640, 1280)), 4)


@pytest.mark.parametrize("meta", ["1,640x1280", "4,736x1280", None], ids=["size", "batch", "none"])
def test_a_tiled_engine_not_recorded_for_its_size_is_refused(weights, meta):
    meta_path = weights / "det_tiled_736x1280.engine.meta"
    if meta is None:
        meta_path.unlink()
    else:
        meta_path.write_text(meta)
    with pytest.raises(RuntimeError, match=f"(?s)records {meta or 'nothing'}.*fetch_models.sh"):
        model_weights.detector_engine(_settings(weights, "tiled"), 4)


def test_the_estimator_arguments_carry_the_detection_that_runs(weights, monkeypatch):
    from rtcosmik.config_loader import settings
    chosen = copy.copy(settings)
    chosen.yolo_path, chosen.detection_mode = str(weights / "det.engine"), "tiled"

    tiled, single = (model_weights.estimator_arguments(chosen, n) for n in (4, 1))

    assert (tiled["detection"], tiled["tiled_imgsz"]) == ("tiled", (736, 1280))
    assert tiled["yolo_path"] == str(weights / "det_tiled_736x1280.engine")
    assert (single["detection"], single["yolo_path"]) == ("per_view", str(weights / "det_b1.engine"))


def _build(**kwargs):
    """An estimator built from arguments no model file stands behind."""
    arguments = dict(yolo_path="none.engine", nlf_path="none.torchscript", cano_path="none.npy",
                     image_size=(W, H), cam_Ks=[K] * 4, indices=[0, 1])
    return NLFEstimator(**{**arguments, **kwargs})


def test_an_unknown_detection_mode_stops_the_estimator_at_once():
    with pytest.raises(ValueError, match="detection is 'tile'; expected one of"):
        _build(detection="tile")


@pytest.mark.parametrize("cameras", [1, 5])
def test_tiled_detection_of_another_camera_count_stops_the_estimator_at_once(cameras):
    with pytest.raises(ValueError, match=f"tiled detection takes 2 to 4 cameras, not {cameras}"):
        _build(detection="tiled", cam_Ks=[K] * cameras)


def test_a_tiled_image_the_detector_cannot_take_stops_the_estimator_at_once():
    with pytest.raises(ValueError, match="not a multiple of 32"):
        _build(detection="tiled", tiled_imgsz=(720, 1280))


class _Detector:
    """Finds one person per view in the tiled image, at ``boxes`` (view pixels); records its input."""

    def __init__(self, layout, boxes):
        self.layout, self.boxes, self.images = layout, boxes, []

    def predict(self, images, **kwargs):
        self.images.append(images)
        in_canvas = []
        for view, box in enumerate(self.boxes):
            (x0, y0), (sx, sy) = self.layout.origins[view], self.layout.scale
            in_canvas.append([box[0] * sx + x0, box[1] * sy + y0, box[2] * sx + x0, box[3] * sy + y0])
        found = SimpleNamespace(xyxy=torch.tensor(in_canvas), conf=torch.full((len(in_canvas),), 0.9))
        return [SimpleNamespace(boxes=found)]


class _NLF:
    def __init__(self):
        self.boxes = None

    def estimate_poses_batched(self, imgs, boxes, **kwargs):
        self.boxes = [box.clone() for box in boxes]
        return {"poses2d": [torch.ones(len(box), 2, 2) for box in boxes],
                "poses3d": [torch.ones(len(box), 2, 3) for box in boxes],
                "uncertainties": [torch.full((len(box), 2), 0.03) for box in boxes]}  # a person


def test_the_boxes_found_in_the_tiled_image_reach_each_view_in_its_pixels():
    boxes = [(100.0, 50.0, 400.0, 700.0), (900.0, 10.0, 1200.0, 600.0), (0.0, 0.0, 1280.0, 720.0)]
    estimator = NLFEstimator.__new__(NLFEstimator)     # no models are loaded
    estimator.device, estimator.geom_dtype, estimator.C = "cpu", torch.float32, 3
    estimator.W, estimator.H, estimator.imgsz, estimator.conf = W, H, 640, 0.2
    estimator._locked_boxes_xyxy, estimator._lock_missing_count = [None] * 3, [0] * 3
    estimator.Kt = estimator.weights = None
    estimator._start_tracking("every_frame")
    estimator.layout = tiling.layout(3, (H, W), (736, 1280))
    estimator._canvas = torch.full((1, 3, 736, 1280), tiling.PAD)
    estimator.preprocess_batch = lambda frames: torch.rand(3, 3, H, W)
    estimator.yolo = _Detector(estimator.layout, boxes)
    estimator.backend, estimator.nlf0 = "torchscript", _NLF()

    estimator.estimate_from_frames([None] * 3)

    assert [tuple(image.shape) for image in estimator.yolo.images] == [(1, 3, 736, 1280)]
    for view, (x1, y1, x2, y2) in enumerate(boxes):
        assert torch.allclose(estimator.nlf0.boxes[view][0, :4],
                              torch.tensor([x1, y1, x2 - x1, y2 - y1]), atol=0.05)


# ---- On the GPU, opt-in ----

def test_tiled_and_per_view_detection_find_the_same_person_on_the_sample(gpu):
    import cv2
    from ultralytics import YOLO
    from rtcosmik.calibration.files import load_camera_parameters
    from rtcosmik.config_loader import settings
    sample = Path(__file__).resolve().parents[4] / "data" / "comfi_sample"
    chosen = copy.copy(settings)
    chosen.detection_mode = "tiled"
    tiled_engine = model_weights.tiled_engine_path(settings.yolo_path, settings.yolo_tiled_imgsz)
    missing = [str(p) for p in (sample, tiled_engine) if not Path(p).exists()]
    if missing:
        pytest.skip(f"needs {', '.join(missing)} (bash scripts/bash/fetch_models.sh)")
    cameras = (0, 2, 4, 6)
    mtxs = load_camera_parameters(str(sample / "cam_params" / "2112"), cameras)[0]
    estimator = NLFEstimator(**model_weights.estimator_arguments(chosen, 4), image_size=(W, H),
                             cam_Ks=mtxs, warmup=False)
    per_view = YOLO(model_weights.resolve_detector_engine(settings.yolo_path, 4), task="detect")
    captures = [cv2.VideoCapture(str(sample / "videos" / "2112" / "RobotWelding" / f"camera_{c}.mp4"))
                for c in cameras]
    overlaps, misses = [], 0
    for _ in range(100):
        frames = [capture.read()[1] for capture in captures]
        with torch.inference_mode():
            tiled = estimator.detect(frames, estimator.preprocess_batch(frames))
            reference = per_view.predict(frames, imgsz=settings.yolo_imgsz, classes=0,
                                         conf=settings.yolo_conf, device=settings.device,
                                         verbose=False, half=True)
        for found, ref in zip(tiled, reference):
            if len(ref.boxes) == 0:
                continue
            best = ref.boxes.xyxy[ref.boxes.conf.argmax()]
            iou = max((_iou(best, box) for box in found.boxes.xyxy), default=0.0)
            overlaps.append(iou)
            misses += iou < 0.5
    print(f"tiled against per-view boxes, 100 frame sets: IoU median {np.median(overlaps):.3f}, "
          f"min {min(overlaps):.3f}, {misses} of {len(overlaps)} views without a match")
    # Measured over the sample's 800 frame sets: median 0.983, at least 0.79, no miss.
    assert np.median(overlaps) > 0.95 and misses == 0


def _iou(a, b):
    lt, rb = torch.maximum(a[:2], b[:2]), torch.minimum(a[2:], b[2:])
    inter = (rb - lt).clamp(min=0).prod()
    return float(inter / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - inter))
