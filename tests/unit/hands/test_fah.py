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
from rtcosmik.hands.fah import CONTACT_EVERY, DETECT_EVERY, FAHEstimator, _Contact, _Followed

SAMPLE = Path(__file__).resolve().parents[3] / "data" / "comfi_sample"


def test_without_its_tensorrt_engines_fah_is_refused(tmp_path, monkeypatch):
    # It would otherwise run, several times slower, without saying so.
    fah = types.ModuleType("fah")
    fah.load = lambda *args, **kwargs: pytest.fail("FAH loaded without its engines")
    monkeypatch.setitem(sys.modules, "fah", fah)

    with pytest.raises(FileNotFoundError, match=r"fah-s-pose-fp16\.engine is not in .*weights/trt.*scripts/bash/fetch_fah\.sh"):
        FAHEstimator(str(tmp_path))


def test_without_its_contact_head_fah_is_refused(tmp_path, monkeypatch):
    # FAH would only warn, and a tool held would be drawn as a touch.
    fah = types.ModuleType("fah")
    fah.load = lambda *args, **kwargs: pytest.fail("FAH loaded without its contact head")
    monkeypatch.setitem(sys.modules, "fah", fah)
    engines = tmp_path / "weights" / "trt"
    engines.mkdir(parents=True)
    for engine in ("fah-s-pose-fp16.engine", "detector-640-fp16.engine"):
        (engines / engine).touch()

    with pytest.raises(FileNotFoundError, match=r"fah-s/contact\.pt is missing.*fetch_fah\.sh"):
        FAHEstimator(str(tmp_path))


def test_the_contact_head_runs_for_a_worn_camera_only():
    class Graphs:
        def __init__(self, forward):
            self.forward = forward

    head = types.SimpleNamespace(contact_on=True, n_vert=400)
    estimator = types.SimpleNamespace(graphed=Graphs("forward"), _forward="forward",
                                      model=types.SimpleNamespace(keypoint_head=head))
    with_contact = estimator.graphed
    contact = _Contact(estimator)
    without = estimator.graphed

    assert not head.contact_on and without is not with_contact and without.forward == "forward"
    with contact:
        assert head.contact_on and estimator.graphed is with_contact
    assert not head.contact_on and estimator.graphed is without


def _hand(box, right=True):
    """A hand FAH found, whose box in the next image it expects at ``box``."""
    return {"pred_box": np.array(box, dtype=np.float32), "det_score": 0.8, "score": 0.9, "is_right": right}


def test_a_worn_cameras_hands_are_followed_from_image_to_image():
    image, detected = np.zeros((720, 1280, 3), np.uint8), []
    boxes = _Followed(lambda image: detected.append(1) or "detected")
    two = [_hand([600, 300, 700, 400]), _hand([1200, 650, 1300, 750], right=False)]

    assert boxes(image, []) == "detected"               # nothing to follow yet
    followed, scores, is_right = boxes(image, two)
    np.testing.assert_array_equal(followed, [[600, 300, 700, 400], [1200, 650, 1279, 719]])
    assert scores.tolist() == pytest.approx([0.8, 0.8]) and is_right.tolist() == [True, False]
    assert len(detected) == 1

    # Sought again when one is lacking: out of the image, or not found.
    assert boxes(image, two[:1]) == "detected"
    assert boxes(image, [two[0], _hand([1300, 300, 1400, 400])]) == "detected"
    # And now and then, for a hand that came, or a box that left its hand.
    detected.clear()
    for _ in range(3 * DETECT_EVERY):
        boxes(image, two)
    assert len(detected) == 3


def _on_the_gpu(boxes):
    """FAH-S on its engines, from ``settings.fah_dir``, finding the hands in
    ``boxes``; skips without RTCOSMIK_GPU_TESTS=1, FAH's files or the sample trial."""
    if os.environ.get("RTCOSMIK_GPU_TESTS") != "1":
        pytest.skip("set RTCOSMIK_GPU_TESTS=1: runs FAH on the GPU")
    if not (SAMPLE / "videos").is_dir():
        pytest.skip("sample trial not fetched")
    from rtcosmik.config_loader import settings
    try:
        return FAHEstimator(settings.fah_dir, boxes)
    except FileNotFoundError as missing:
        pytest.skip(str(missing))


@pytest.fixture(scope="module")
def fah_on_the_gpu():
    return _on_the_gpu("detector")


@pytest.fixture(scope="module")
def fah_on_the_forearms():
    return _on_the_gpu("body")


def _the_welder():
    """The sample frame with the welder's two hands in view, and its intrinsics."""
    capture = cv2.VideoCapture(str(SAMPLE / "videos" / "2112" / "RobotWelding" / "camera_0.mp4"))
    capture.set(cv2.CAP_PROP_POS_FRAMES, 350)
    return capture.read()[1], Calibration.load(SAMPLE / "cam_params" / "2112", [0]).intrinsics[0]


#: The welder's forearms in that frame (px), where NLF placed them (measured once).
FOREARMS = [{"is_right": True, "wrist": np.array([698.9, 344.9]), "elbow": np.array([704.3, 278.1]), "length": 67.0},
            {"is_right": False, "wrist": np.array([816.9, 332.6]), "elbow": np.array([789.2, 276.3]), "length": 62.7}]


def _like_a_hand(hand):
    joints2d, joints3d = np.asarray(hand["joints2d"]), np.asarray(hand["joints3d"])
    assert joints2d.shape == (21, 2) and joints3d.shape == (21, 3)
    # In front of the camera, and a hand's size from the wrist to the middle fingertip.
    assert (joints3d[:, 2] > 0.5).all() and 0.1 < np.linalg.norm(joints3d[12] - joints3d[0]) < 0.25


def test_fah_finds_the_sample_persons_hands_without_mano(fah_on_the_gpu, tmp_path, monkeypatch):
    # MANO may not be distributed: FAH runs without it (docker/patches/fah.patch).
    monkeypatch.setenv("MANO_DIR", str(tmp_path / "no-mano"))
    image, K = _the_welder()

    hands = fah_on_the_gpu(image, K)

    assert sorted(bool(hand["is_right"]) for hand in hands) == [False, True]
    for hand in hands:
        _like_a_hand(hand)
        joints2d = np.asarray(hand["joints2d"])
        x0, y0, x1, y1 = hand["bbox"]
        margin = 0.1 * max(x1 - x0, y1 - y0)
        assert ((joints2d >= [x0 - margin, y0 - margin]) & (joints2d <= [x1 + margin, y1 + margin])).all()


def test_on_the_forearms_fah_finds_the_hands_there_without_its_detector(fah_on_the_forearms, monkeypatch):
    # FAH answers for any box it is given, a hand there or not: the hand stream
    # gives it only the forearms whose hand NLF is sure of.
    from fah.detector import WiLoRHandDetector

    def not_run(*args, **kwargs):
        raise AssertionError("FAH ran its hand detector")

    monkeypatch.setattr(WiLoRHandDetector, "__call__", not_run)
    image, K = _the_welder()

    hands = fah_on_the_forearms(image, K, FOREARMS)

    assert sorted(bool(hand["is_right"]) for hand in hands) == [False, True]
    for hand in hands:
        _like_a_hand(hand)
        arm = next(arm for arm in FOREARMS if arm["is_right"] == bool(hand["is_right"]))
        length = np.linalg.norm(arm["wrist"] - arm["elbow"])
        assert np.linalg.norm(np.asarray(hand["joints2d"])[0] - arm["wrist"]) < length
    assert fah_on_the_forearms(image, K, []) == []


def test_a_worn_cameras_image_is_looked_at_between_two_of_a_fixed_one(fah_on_the_forearms, fah_on_the_gpu):
    image, K = _the_welder()
    before = fah_on_the_forearms(image, K, FOREARMS)

    hands, detected = fah_on_the_forearms(image, K, None), fah_on_the_gpu(image, K)

    assert [hand["is_right"] for hand in hands] == [hand["is_right"] for hand in detected]
    for hand, same in zip(hands, detected):             # the first one, with the detector
        np.testing.assert_allclose(hand["joints2d"], same["joints2d"], atol=0.5)
    fah_on_the_forearms(image, K, FOREARMS)
    followed = {hand["is_right"]: hand for hand in fah_on_the_forearms(image, K, None)}
    assert len(followed) == 2
    for hand in hands:                                  # the next, on their boxes
        assert np.linalg.norm(hand["joints2d"] - followed[hand["is_right"]]["joints2d"], axis=1).mean() < 5
    after = fah_on_the_forearms(image, K, FOREARMS)
    for hand, same in zip(after, before):
        np.testing.assert_allclose(hand["joints2d"], same["joints2d"], atol=0.5)


def test_a_hand_on_an_object_is_told_in_some_of_the_worn_cameras_images(fah_on_the_gpu, tmp_path, monkeypatch):
    # The welder's are empty in that one. Without MANO, as above.
    monkeypatch.setenv("MANO_DIR", str(tmp_path / "no-mano"))
    image, K = _the_welder()

    images = [fah_on_the_gpu(image, K, None) for _ in range(2 * CONTACT_EVERY)]

    told = [hands for hands in images if any("contact_score" in hand for hand in hands)]
    assert len(told) == 2
    for hands in told:
        assert len(hands) == 2 and all(0 <= hand["contact_score"] < 0.5 for hand in hands)
    assert not any("contact_score" in hand for hand in fah_on_the_gpu(image, K))
