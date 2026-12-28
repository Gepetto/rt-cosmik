"""Which runs NLF: the TorchScript model, or its crop network as a TensorRT engine
(``settings.nlf_backend``).

On the CPU: the setting reaches every entry point that builds an estimator
(``estimator_arguments``); an unknown backend, a missing engine or more cameras
than the engine takes stop the estimator at once, before any model loads; and,
with a stub engine, the TensorRT path hands each view's box to the engine as a
crop and gives its landmarks back in that view's camera frame.

On the GPU, opt-in (RTCOSMIK_GPU_TESTS=1, conftest.py): the crops of
``rtcosmik.front_end.nlf.crops`` through TorchScript's own crop network give what
TorchScript gives from the whole images, and the two backends give the same
landmarks and joint angles on the sample.
"""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rtcosmik.config_loader import DefaultSettings, settings
from rtcosmik.front_end.nlf.estimator import NLFEstimator
from rtcosmik.front_end.views import extract_views

REPO_ROOT = Path(__file__).resolve().parents[4]
SAMPLE = REPO_ROOT / "data" / "comfi_sample"
FIXTURE = REPO_ROOT / "data" / "fixtures" / "sample_2112_RobotWelding"
CAMERAS = (0, 2, 4, 6)
W, H, P = 1280, 720, 5
K = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]])


def test_every_entry_point_gets_the_backend_from_the_settings(monkeypatch):
    import rtcosmik.model_weights as model_weights
    monkeypatch.setattr(model_weights, "tiled_detector_engine",
                        lambda base, imgsz: f"{base} tiled at {imgsz[0]}x{imgsz[1]}")
    chosen = copy.copy(settings)
    chosen.nlf_backend = "torchscript"      # not the default: read from the settings

    args = model_weights.estimator_arguments(chosen, 4)

    assert args == {"yolo_path": f"{settings.yolo_path} tiled at 736x1280", "detection": "tiled",
                    "tiled_imgsz": (736, 1280), "trigger": "every_frame",
                    "nlf_path": settings.nlf_path,
                    "cano_path": settings.cano_path, "indices": settings.nlf_indices,
                    "conf": settings.yolo_conf, "imgsz": settings.yolo_imgsz,
                    "device": settings.device, "backend": "torchscript",
                    "engine_path": settings.nlf_engine_path}


def test_the_engine_is_looked_for_beside_the_nlf_weights():
    for loaded in (settings, DefaultSettings()):
        assert loaded.nlf_backend == "tensorrt"
        assert loaded.nlf_engine_path == str(Path(loaded.nlf_path).with_suffix(".engine"))


def _build(**kwargs):
    """An estimator built from arguments no model file stands behind."""
    arguments = dict(yolo_path="none.engine", nlf_path="none.torchscript", cano_path="none.npy",
                     image_size=(W, H), cam_Ks=[K] * 4, indices=list(range(P)))
    return NLFEstimator(**{**arguments, **kwargs})


def test_an_unknown_backend_stops_the_estimator_at_once():
    with pytest.raises(ValueError, match="nlf_backend is 'onnx'; expected one of"):
        _build(backend="onnx")


def test_the_tensorrt_backend_without_an_engine_says_how_to_build_it(tmp_path):
    missing = tmp_path / "nlf.engine"
    with pytest.raises(FileNotFoundError, match=f"no NLF engine at {missing}; build it with "
                                                "scripts/python/core/export_nlf_engine.py"):
        _build(backend="tensorrt", engine_path=missing)


def test_more_cameras_than_the_engine_takes_stop_the_estimator_at_once(tmp_path):
    engine = tmp_path / "nlf.engine"
    engine.write_bytes(b"")
    with pytest.raises(ValueError, match="9 cameras, and the NLF engine takes at most 8 crops"):
        _build(backend="tensorrt", engine_path=engine, cam_Ks=[K] * 9)


class _StubEngine:
    """Sees each landmark on its crop's axis, 3 m away; records the crops."""

    def __init__(self):
        self.crops = None

    def __call__(self, images, K_crop):
        self.crops = images
        points = torch.zeros(len(images), P, 3)
        points[..., 2] = 3000.0
        return points, torch.full((len(images), P), 0.04)


class _Boxes:
    def __init__(self, boxes):
        self.xyxy = torch.tensor([b[:4] for b in boxes], dtype=torch.float32).reshape(-1, 4)
        self.conf = torch.tensor([b[4] for b in boxes], dtype=torch.float32).reshape(-1)

    def __len__(self):
        return len(self.conf)


def _tensorrt_estimator(intrinsics, detections):
    """A TensorRT-backend estimator on the CPU, with a stub engine, whose
    detector sees ``detections``: per view, (x1, y1, x2, y2, confidence) boxes."""
    cameras = len(intrinsics)
    estimator = NLFEstimator.__new__(NLFEstimator)     # no models are loaded
    estimator.device, estimator.geom_dtype, estimator.C = "cpu", torch.float32, cameras
    estimator.W, estimator.H, estimator.imgsz, estimator.conf = W, H, 640, 0.2
    estimator._locked_boxes_xyxy = [None] * cameras
    estimator._lock_missing_count = [0] * cameras
    estimator.backend, estimator.engine = "tensorrt", _StubEngine()
    estimator._start_tracking("every_frame")
    estimator.layout = None    # per-view detection
    estimator._K64 = np.stack(intrinsics)
    estimator.Kt = torch.from_numpy(estimator._K64).float()
    estimator.preprocess_batch = lambda frames: torch.zeros(cameras, 3, H, W)
    estimator.yolo = SimpleNamespace(predict=lambda frames, **kwargs: [
        SimpleNamespace(boxes=_Boxes(boxes)) for boxes in detections])
    return estimator


def test_the_tensorrt_backend_gives_each_view_its_landmarks_in_its_own_frame():
    # Two cameras with different intrinsics, a box in each away from the centre.
    other = np.array([[800.0, 0.0, 600.0], [0.0, 800.0, 380.0], [0.0, 0.0, 1.0]])
    estimator = _tensorrt_estimator([K, other], [[(900, 100, 1050, 400, 0.9)],
                                                 [(100, 200, 300, 600, 0.9)]])

    out, _, _, _ = estimator.estimate_from_frames([None, None])

    assert estimator.engine.crops.shape == (2, 3, 256, 256)
    for view, centre in ((0, (975.0, 250.0)), (1, (200.0, 400.0))):
        assert out["poses3d"][view].shape == (1, P, 3)
        assert out["uncertainties"][view].shape == (1, P)
        assert torch.allclose(out["poses2d"][view][0], torch.tensor(centre).expand(P, 2),
                              atol=1e-2)
        assert torch.allclose(out["poses3d"][view].norm(dim=-1), torch.tensor(3000.0))


def test_with_the_tensorrt_backend_a_view_without_a_box_gives_nothing():
    estimator = _tensorrt_estimator([K, K], [[(900, 100, 1050, 400, 0.9)], []])

    out, _, _, _ = estimator.estimate_from_frames([None, None])
    views = extract_views(out, 2)

    # Still one crop per camera: the engine's batch stays the same.
    assert estimator.engine.crops.shape[0] == 2
    assert views.valid_cam_ids == [0] and views.poses3d[1] is None


# ---- On the GPU, opt-in ----

def _sample(frames):
    """The sample's first ``frames`` frame sets (BGR), the intrinsics, the
    fixture's calibration and subject."""
    import cv2
    from rtcosmik.calibration.files import load_camera_parameters
    missing = [str(p) for p in (FIXTURE, SAMPLE, settings.nlf_path, settings.cano_path)
               if not Path(p).exists()]
    if missing:
        pytest.skip(f"needs {', '.join(missing)}")
    captures = [cv2.VideoCapture(str(SAMPLE / "videos" / "2112" / "RobotWelding"
                                     / f"camera_{c}.mp4")) for c in CAMERAS]
    sets = [[capture.read()[1] for capture in captures] for _ in range(frames)]
    mtxs = load_camera_parameters(str(SAMPLE / "cam_params" / "2112"), CAMERAS)[0]
    with np.load(FIXTURE / "frontend.npz") as data:
        fixture = {key: data[key] for key in data.files}
    subject = json.loads((FIXTURE / "meta.json").read_text())["subject"]
    return sets, [np.asarray(K, np.float64) for K in mtxs], fixture, subject


def test_the_crops_through_torchscripts_crop_network_give_torchscripts_landmarks(gpu, monkeypatch):
    from rtcosmik.front_end.nlf import crops
    # The release computes its sampling coordinates with matrix products, which
    # TF32 rounds (the estimator turns it on: nlf.set_inference_precision);
    # crops.py computes them in float32 regardless. Measured with TF32 on: 1.8 mm
    # median, which is the release's warp moving, not crops.py.
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    (frames,), mtxs, fixture, _ = _sample(1)
    # As the TorchScript backend loads and feeds it: its own fp16 backbone, fp16 images.
    release = torch.jit.load(settings.nlf_path).eval().to("cuda")
    cano = torch.from_numpy(np.load(settings.cano_path)[settings.nlf_indices]).float().cuda()
    images = torch.from_numpy(np.stack([f[..., ::-1] for f in frames]).copy()).cuda()
    images = images.permute(0, 3, 1, 2).half() / 255
    # The square around each view's keypoints, as a detector box would be.
    boxes = []
    for points in fixture["keypoints"][0]:
        size = 1.2 * (points.max(0) - points.min(0)).max()
        boxes.append([*((points.min(0) + points.max(0)) / 2 - size / 2), size, size])
    boxes = np.array(boxes)
    Kt = torch.from_numpy(np.stack(mtxs)).float().cuda()

    with torch.no_grad():
        whole = release.estimate_poses_batched(
            images, [torch.tensor(b[None], dtype=torch.float32).cuda() for b in boxes],
            intrinsic_matrix=Kt, weights=release.get_weights_for_canonical_points(cano),
            num_aug=1)
        cropped, K_crop, R = crops.crop_views(images, np.stack(mtxs), boxes, list(range(4)))
        points, _ = release.crop_model.predict_multi_same_canonicals(cropped, K_crop, cano)
        poses3d, poses2d = crops.to_camera_frame(points, R, Kt)

    error = (poses3d - torch.cat(whole["poses3d"])).norm(dim=-1)
    print(f"crops.py against TorchScript's own crop: median {error.median():.4f} mm, "
          f"max {error.max():.4f} mm")
    # Measured: 0.17 mm median, 0.47 mm at most; fp16 rounding of the two warps,
    # amplified by NLF's least-squares depth. The backends differ by 2.1 mm
    # median on the sample (test below).
    assert error.median() < 0.5
    assert error.max() < 2.0


def test_the_backends_give_the_same_landmarks_and_joint_angles_on_the_sample(nlf_engine):
    from rtcosmik.front_end.estimator import EstimatorFrontEnd
    from rtcosmik.calibration import Calibration
    from rtcosmik.pipeline.frame_pipeline import FramePipeline
    frames, mtxs, fixture, subject = _sample(100)
    calibration = Calibration(intrinsics=mtxs, projections=fixture["projections"],
                              world_R=fixture["world_R1_cam"], world_T=fixture["world_T1_cam"])
    runs = {}
    for backend, engine_path in (("torchscript", None), ("tensorrt", nlf_engine)):
        chosen = copy.copy(settings)
        chosen.nlf_backend, chosen.nlf_engine_path = backend, str(engine_path)
        chosen.detection_mode = "per_view"      # the backends compared on the same boxes
        front_end, views = EstimatorFrontEnd(chosen, calibration.intrinsics, image_size=(W, H)), []

        def recorded(frame_set, front_end=front_end, views=views):
            views.append(front_end(frame_set))
            return views[-1]

        pipeline = FramePipeline(chosen, calibration,
                                 subject=(subject["height"], subject["weight"], subject["gender"]),
                                 front_end=recorded)
        results = [pipeline.process(frame_set) for frame_set in frames]
        runs[backend] = [v for v, _ in views], results
        del front_end, pipeline
        torch.cuda.empty_cache()

    (ts_views, ts_results), (trt_views, trt_results) = runs["torchscript"], runs["tensorrt"]
    landmark = np.concatenate([
        np.linalg.norm(a.poses3d[i] - b.poses3d[i], axis=-1).ravel() * 1000
        for a, b in zip(ts_views, trt_views) for i in range(len(CAMERAS))
        if a.poses3d[i] is not None and b.poses3d[i] is not None])
    angle = np.degrees(np.abs(np.stack([a.q[7:] - b.q[7:] for a, b in zip(ts_results, trt_results)
                                        if a.q is not None and b.q is not None])))
    print(f"TensorRT against TorchScript, 100 frame sets: landmarks median {np.median(landmark):.2f} "
          f"mm, p99 {np.percentile(landmark, 99):.2f}, max {landmark.max():.2f}; joint angles "
          f"median {np.median(angle):.3f} deg, max {angle.max():.2f}")
    assert [r.status for r in ts_results] == [r.status for r in trt_results]
    assert np.median(landmark) < 3.0 and landmark.max() < 30.0
    assert np.median(angle) < 0.2 and angle.max() < 5.0
