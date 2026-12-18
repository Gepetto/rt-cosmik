"""FAH as the hand estimator: what it refuses before FAH loads its models, and,
on the GPU, the hands it finds."""
import os
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

from rtcosmik.calibration import Calibration
from rtcosmik.hands.fah import FAHEstimator

SAMPLE = Path(__file__).resolve().parents[3] / "data" / "comfi_sample"


def test_without_its_tensorrt_engines_fah_is_refused(tmp_path, monkeypatch):
    # It would otherwise run, several times slower, without saying so.
    fah = types.ModuleType("fah")
    fah.load = lambda *args, **kwargs: pytest.fail("FAH loaded without its engines")
    monkeypatch.setitem(sys.modules, "fah", fah)

    with pytest.raises(FileNotFoundError, match=r"fah-s-pose-fp16\.engine is not in .*weights/trt.*scripts/bash/fetch_fah\.sh"):
        FAHEstimator(str(tmp_path))


@pytest.fixture(scope="module")
def fah_on_the_gpu():
    """FAH-S on its engines, from ``settings.fah_dir``; skips without
    RTCOSMIK_GPU_TESTS=1, FAH's files or the sample trial."""
    if os.environ.get("RTCOSMIK_GPU_TESTS") != "1":
        pytest.skip("set RTCOSMIK_GPU_TESTS=1: runs FAH on the GPU")
    if not (SAMPLE / "videos").is_dir():
        pytest.skip("sample trial not fetched")
    from rtcosmik.config_loader import settings
    try:
        return FAHEstimator(settings.fah_dir)
    except FileNotFoundError as missing:
        pytest.skip(str(missing))


def test_fah_finds_the_sample_persons_hands_without_mano(fah_on_the_gpu, tmp_path, monkeypatch):
    # MANO may not be distributed: FAH runs without it (docker/patches/fah.patch).
    monkeypatch.setenv("MANO_DIR", str(tmp_path / "no-mano"))
    capture = cv2.VideoCapture(str(SAMPLE / "videos" / "2112" / "RobotWelding" / "camera_0.mp4"))
    capture.set(cv2.CAP_PROP_POS_FRAMES, 350)        # the welder's two hands in view
    image = capture.read()[1]
    K = Calibration.load(SAMPLE / "cam_params" / "2112", [0]).intrinsics[0]

    hands = fah_on_the_gpu(image, K)

    assert sorted(bool(hand["is_right"]) for hand in hands) == [False, True]
    for hand in hands:
        joints2d, joints3d = np.asarray(hand["joints2d"]), np.asarray(hand["joints3d"])
        x0, y0, x1, y1 = hand["bbox"]
        margin = 0.1 * max(x1 - x0, y1 - y0)
        assert joints2d.shape == (21, 2) and joints3d.shape == (21, 3)
        assert ((joints2d >= [x0 - margin, y0 - margin]) & (joints2d <= [x1 + margin, y1 + margin])).all()
        # In front of the camera, and a hand's size from the wrist to the middle fingertip.
        assert (joints3d[:, 2] > 0.5).all() and 0.1 < np.linalg.norm(joints3d[12] - joints3d[0]) < 0.25
