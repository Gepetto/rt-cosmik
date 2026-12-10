"""NLF's crop network as a TensorRT engine (rtcosmik.nlf.crop_network).

On the CPU: the sidecar refuses an engine that is not the one it describes, or
that was built for other vertices, other NLF weights, another TensorRT or another
GPU; and the plain-PyTorch restatement of the crop network gives the released
TorchScript model's landmarks on the sample's crops (skipped without the weights
and the sample).

On the GPU, opt-in because building the engine takes minutes: the engine against
TorchScript on the same crops.

    RTCOSMIK_GPU_TESTS=1 python3 -m pytest tests/unit/nlf/test_crop_network.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from rtcosmik.config_loader import settings
from rtcosmik.nlf import crop_network
from rtcosmik.nlf.crop_network import inv3x3

REPO_ROOT = Path(__file__).resolve().parents[3]
SAMPLE = REPO_ROOT / "data" / "comfi_sample"
FIXTURE = REPO_ROOT / "data" / "fixtures" / "sample_2112_RobotWelding" / "frontend.npz"
CAMERAS = (0, 2, 4, 6)
GPU_TESTS = os.environ.get("RTCOSMIK_GPU_TESTS") == "1"

META = {"vertices": [10, 20], "nlf_sha256": "a" * 64, "tensorrt": "10.0", "gpu": "GPU A",
        "max_crops": 8}
EXPECTED = {key: META[key] for key in ("vertices", "nlf_sha256", "tensorrt", "gpu")}


def test_sidecar_names_the_engine_it_was_written_with(tmp_path):
    engine = tmp_path / "nlf.engine"
    crop_network.write_engine(engine, b"engine bytes", META)

    meta = crop_network.checked_meta(engine, engine.read_bytes(), EXPECTED)

    assert meta["vertices"] == [10, 20] and len(meta["engine_sha256"]) == 64
    assert sorted(f.name for f in tmp_path.iterdir()) == ["nlf.engine", "nlf.engine.json"]


def test_sidecar_of_another_engine_is_refused(tmp_path):
    engine = tmp_path / "nlf.engine"
    crop_network.write_engine(engine, b"engine bytes", META)
    with pytest.raises(RuntimeError, match="not the sidecar of this engine.*export_nlf_engine"):
        crop_network.checked_meta(engine, b"another engine", EXPECTED)


def test_sidecar_without_the_engine_hash_is_refused(tmp_path):
    engine = tmp_path / "nlf.engine"
    engine.write_bytes(b"engine bytes")
    crop_network.meta_path(engine).write_text(json.dumps(META))
    with pytest.raises(RuntimeError, match="export_nlf_engine"):
        crop_network.checked_meta(engine, b"engine bytes", EXPECTED)


def test_engine_without_a_sidecar_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="no sidecar.*export_nlf_engine"):
        crop_network.checked_meta(tmp_path / "nlf.engine", b"engine bytes", EXPECTED)


@pytest.mark.parametrize("key, here, told", [
    ("vertices", [10, 30], "for other vertices than settings.nlf_indices"),
    ("nlf_sha256", "b" * 64, "from other NLF weights"),
    ("tensorrt", "10.3", "with TensorRT 10.0, and 10.3 is installed"),
    ("gpu", "GPU B", "on a GPU A, and this is a GPU B"),
])
def test_engine_built_from_anything_else_is_refused(tmp_path, key, here, told):
    engine = tmp_path / "nlf.engine"
    crop_network.write_engine(engine, b"engine bytes", META)
    with pytest.raises(RuntimeError, match=f"was built {told}; .*export_nlf_engine"):
        crop_network.checked_meta(engine, b"engine bytes", {**EXPECTED, key: here})


def test_more_crops_than_the_engine_takes_are_refused_with_both_numbers():
    engine = object.__new__(crop_network.CropEngine)
    engine.max_crops = 8
    with pytest.raises(ValueError, match="9 crops.*at most 8"):
        engine(torch.zeros(9, 3, 256, 256), torch.eye(3).repeat(9, 1, 1))


def test_inv3x3_inverts_an_intrinsic_matrix():
    K = torch.tensor([[[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]]])
    expected = torch.tensor([[[0.001, 0.0, -0.64], [0.0, 0.001, -0.36], [0.0, 0.0, 1.0]]])
    assert torch.allclose(inv3x3(K), expected, atol=1e-7)


def _needs(*paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        pytest.skip(f"needs {', '.join(missing)}")


def _sample_crops(side=256):
    """8 crops of the sample's person, the first two frames of its four cameras: the
    square around the fixture's keypoints, 1.2 times their extent, resized to
    ``side``. Returns RGB crops in [0, 1] and the crop cameras' intrinsics."""
    import cv2
    from rtcosmik.camera.cam_utils import load_camera_parameters
    _needs(FIXTURE, SAMPLE / "videos" / "2112" / "RobotWelding", SAMPLE / "cam_params" / "2112")
    keypoints = np.load(FIXTURE)["keypoints"]
    mtxs = load_camera_parameters(str(SAMPLE / "cam_params" / "2112"), CAMERAS)[0]
    images, intrinsics = [], []
    for view, (camera, K) in enumerate(zip(CAMERAS, mtxs)):
        K = np.asarray(K, dtype=np.float64)
        capture = cv2.VideoCapture(str(SAMPLE / "videos" / "2112" / "RobotWelding"
                                       / f"camera_{camera}.mp4"))
        for frame in range(2):
            ok, bgr = capture.read()
            assert ok
            points = keypoints[frame, view]
            size = 1.2 * (points.max(0) - points.min(0)).max()
            x0, y0 = (points.min(0) + points.max(0)) / 2 - size / 2
            s = side / size
            crop = cv2.warpAffine(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                                  np.array([[s, 0, -x0 * s], [0, s, -y0 * s]]), (side, side))
            images.append(torch.from_numpy(crop).permute(2, 0, 1).float() / 255)
            intrinsics.append(torch.tensor([[K[0, 0] * s, 0, (K[0, 2] - x0) * s],
                                            [0, K[1, 1] * s, (K[1, 2] - y0) * s],
                                            [0, 0, 1]], dtype=torch.float32))
        capture.release()
    return torch.stack(images), torch.stack(intrinsics)


def _cano():
    return torch.from_numpy(np.load(settings.cano_path)[settings.nlf_indices]).float()


def test_the_restated_crop_network_gives_torchscripts_landmarks():
    _needs(settings.nlf_path, settings.cano_path)
    images, intrinsics = _sample_crops()
    release = crop_network.load_release(settings.nlf_path)
    model = crop_network.NLFCrop(release, _cano()).eval()

    with torch.no_grad():
        expected, expected_sigma = release.crop_model.predict_multi_same_canonicals(
            images, intrinsics, _cano())
        points, sigma = model(images, intrinsics)

    # Measured: 0.0013 mm median, 0.006 mm at most; uncertainties within 1e-7.
    assert (points - expected).norm(dim=-1).max() < 0.02
    assert (sigma - expected_sigma).abs().max() < 1e-5


def test_a_file_that_is_not_an_engine_is_refused(tmp_path):
    trt = pytest.importorskip("tensorrt")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    _needs(settings.nlf_path)
    engine = tmp_path / "nlf.engine"
    meta = crop_network.engine_meta(settings.nlf_path, settings.nlf_indices)
    crop_network.write_engine(engine, b"not an engine", {**meta, "max_crops": 8})
    assert meta["tensorrt"] == trt.__version__
    with pytest.raises(RuntimeError, match="could not load.*export_nlf_engine"):
        crop_network.CropEngine(engine, settings.nlf_path, settings.nlf_indices)


@pytest.mark.skipif(not GPU_TESTS, reason="set RTCOSMIK_GPU_TESTS=1: builds the NLF engine")
def test_the_engine_gives_torchscripts_landmarks_on_the_same_crops(tmp_path):
    _needs(settings.nlf_path, settings.cano_path)
    images, intrinsics = _sample_crops()
    engine_path = tmp_path / "nlf.engine"
    crop_network.export_engine(settings.nlf_path, settings.cano_path, settings.nlf_indices,
                               engine_path)
    engine = crop_network.CropEngine(engine_path, settings.nlf_path, settings.nlf_indices)
    release = crop_network.load_release(settings.nlf_path).to("cuda")

    with torch.no_grad():
        expected, expected_sigma = release.crop_model.predict_multi_same_canonicals(
            images.cuda(), intrinsics.cuda(), _cano().cuda())
    points, sigma = engine(images.cuda(), intrinsics.cuda())

    error = (points - expected).norm(dim=-1)
    print(f"engine against TorchScript fp32: median {error.median():.2f} mm, "
          f"max {error.max():.2f} mm; uncertainty max {(sigma - expected_sigma).abs().max():.4f}")
    assert sorted(f.name for f in tmp_path.iterdir()) == ["nlf.engine", "nlf.engine.json"]
    # Measured, fp16 engine against fp32 TorchScript: 0.72 mm median, 3.6 mm at
    # most; uncertainties within 0.0003.
    assert error.median() < 2.0
    assert error.max() < 10.0
    assert (sigma - expected_sigma).abs().max() < 0.001
