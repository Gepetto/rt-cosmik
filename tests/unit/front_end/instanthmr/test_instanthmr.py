"""InstantHMR as the pose estimator (``settings.pose_estimator = "instanthmr"``).

On the CPU, with its files (scripts/bash/fetch_instanthmr.sh), on a frame of
the sample: the vendored inference takes the calibrated principal point as a
shifted image would give it, which ignoring it would not; BGR crops give what
the RGB image gives; and the landmarks carried onto its mesh sit on its own
face keypoints, the hand landmarks at its knuckles. Without files: the setting
chooses the estimator and its arguments everywhere, and missing files stop it
at once, saying how to fetch them.

On the GPU, opt-in (RTCOSMIK_GPU_TESTS=1): the whole estimator on the sample's
four views keeps the front-end contract, near NLF's landmarks, and locates the
person's surface for the collision body.
"""
import copy
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from rtcosmik.config_loader import settings
from rtcosmik.front_end import check_views
from rtcosmik.front_end.instanthmr.estimator import InstantHMREstimator, instanthmr_files
from rtcosmik.front_end.mhr import KNUCKLES, MHRLandmarks

REPO_ROOT = Path(__file__).resolve().parents[4]
SAMPLE = REPO_ROOT / "data" / "comfi_sample"
FIXTURE = REPO_ROOT / "data" / "fixtures" / "sample_2112_RobotWelding"
CAMERAS = (0, 2, 4, 6)
FILES = instanthmr_files(settings.instanthmr_dir, "medium-commercial")
FRAME = 100

needs_files = pytest.mark.skipif(
    not all(path.is_file() for path in FILES.values()) or not FIXTURE.exists(),
    reason="needs InstantHMR's files (scripts/bash/fetch_instanthmr.sh) and the sample fixture")


@pytest.fixture(scope="module")
def hmr():
    from rtcosmik.front_end.third_party.instanthmr import InstantHMR
    return InstantHMR(FILES["model"], FILES["body"], device="cpu", max_batch=1)


@pytest.fixture(scope="module")
def view():
    """Camera 0's frame FRAME (BGR), its intrinsics, and a box around NLF's keypoints there."""
    from rtcosmik.calibration.files import load_camera_parameters
    capture = cv2.VideoCapture(str(SAMPLE / "videos" / "2112" / "RobotWelding" / "camera_0.mp4"))
    capture.set(cv2.CAP_PROP_POS_FRAMES, FRAME)
    image = capture.read()[1]
    K = np.asarray(load_camera_parameters(str(SAMPLE / "cam_params" / "2112"), [0])[0][0], float)
    with np.load(FIXTURE / "frontend.npz") as data:
        keypoints = data["keypoints"][FRAME, 0]
    lo, hi = keypoints.min(0), keypoints.max(0)
    margin = 0.05 * (hi - lo)
    return image, K, np.concatenate((lo - margin, hi + margin)).astype(np.float32)


def _predict(hmr, image, K, box, **arguments):
    return hmr.predict(image, [box], focal=float(np.sqrt(K[0, 0] * K[1, 1])), **arguments)[0]


@needs_files
def test_the_principal_point_is_taken_as_a_shifted_image_takes_it(hmr, view):
    image, K, box = view
    centre = (K[0, 2], K[1, 2])
    given = _predict(hmr, image, K, box, principal_point=centre, bgr=True).joints_3d_cam
    h, w = image.shape[:2]
    dx, dy = K[0, 2] - w / 2, K[1, 2] - h / 2
    shifted = cv2.warpAffine(image, np.float32([[1, 0, -dx], [0, 1, -dy]]), (w, h))
    moved = _predict(hmr, shifted, K, box - np.float32([dx, dy, dx, dy]), bgr=True).joints_3d_cam
    ignored = _predict(hmr, image, K, box, bgr=True).joints_3d_cam      # the image centre
    agree = np.median(np.linalg.norm(given - moved, axis=1))
    off = np.median(np.linalg.norm(given - ignored, axis=1))
    assert agree < 0.01 and off > 3 * agree, (agree, off)


@needs_files
def test_bgr_crops_give_what_the_rgb_image_gives(hmr, view):
    image, K, box = view
    from_bgr = _predict(hmr, image, K, box, bgr=True).joints_3d_cam
    from_rgb = _predict(hmr, cv2.cvtColor(image, cv2.COLOR_BGR2RGB), K, box).joints_3d_cam
    np.testing.assert_allclose(from_bgr, from_rgb, atol=1e-5)


@needs_files
def test_the_landmarks_on_the_mesh_sit_on_its_own_keypoints(hmr, view):
    from rtcosmik.front_end.third_party.instanthmr import JOINT_NAMES
    image, K, box = view
    person = _predict(hmr, image, K, box, principal_point=(K[0, 2], K[1, 2]), bgr=True)
    landmarks = MHRLandmarks(FILES["mapping"], hmr.faces, settings.nlf_indices,
                             settings.marker_names, JOINT_NAMES)
    points = landmarks(person.vertices_cam, person.joints_3d_cam)
    index = {name: i for i, name in enumerate(settings.marker_names)}
    for ours, theirs in (("Nose", "nose"), ("LEye", "left_eye"), ("REye", "right_eye"),
                         ("LEar", "left_ear"), ("REar", "right_ear")):
        gap = np.linalg.norm(points[index[ours]] - person.joints_3d_cam[JOINT_NAMES.index(theirs)])
        assert gap < 0.012, (ours, gap)
    for ours, theirs in KNUCKLES.items():
        np.testing.assert_array_equal(points[index[ours]], person.joints_3d_cam[JOINT_NAMES.index(theirs)])
    width = np.linalg.norm(points[index["RASI"]] - points[index["LASI"]])
    assert 0.15 < width < 0.35, width


def test_the_setting_chooses_the_estimator_and_its_arguments(monkeypatch):
    import rtcosmik.model_weights as model_weights
    from rtcosmik.front_end.nlf.estimator import NLFEstimator
    monkeypatch.setattr(model_weights, "tiled_detector_engine", lambda base, imgsz: "detector")
    chosen = copy.copy(settings)
    assert model_weights.estimator_class(chosen) is NLFEstimator
    assert "instanthmr_dir" not in model_weights.estimator_arguments(chosen, 4)
    chosen.pose_estimator = "instanthmr"
    assert model_weights.estimator_class(chosen) is InstantHMREstimator
    args = model_weights.estimator_arguments(chosen, 4)
    assert (args["instanthmr_dir"], args["instanthmr_model"], args["marker_names"]) == (
        settings.instanthmr_dir, "medium-commercial", list(settings.marker_names))
    assert "nlf_path" not in args          # each estimator gets its own arguments
    # NLF's, on request: the tools that always use NLF (placing the cameras).
    nlf_args = model_weights.estimator_arguments(chosen, 4, "nlf")
    assert "nlf_path" in nlf_args and "instanthmr_dir" not in nlf_args


def test_missing_files_stop_the_estimator_at_once_and_say_how_to_fetch_them(tmp_path):
    K = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]])
    with pytest.raises(FileNotFoundError, match="fetch_instanthmr.sh"):
        InstantHMREstimator(instanthmr_dir=tmp_path, instanthmr_model="medium-commercial",
                            marker_names=settings.marker_names, yolo_path="none.engine",
                            image_size=(1280, 720),
                            cam_Ks=[K] * 4, indices=settings.nlf_indices)


def test_detecting_only_when_lost_is_refused_at_once(tmp_path):
    # No uncertainty says when a view loses the person: a view they left would
    # be fused as seen until the end. The settings make it "every_frame".
    K = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="every_frame"):
        InstantHMREstimator(instanthmr_dir=tmp_path, instanthmr_model="medium-commercial",
                            marker_names=settings.marker_names, yolo_path="none.engine",
                            image_size=(1280, 720), cam_Ks=[K] * 4, indices=settings.nlf_indices,
                            trigger="when_lost")


def test_the_sessions_and_the_crops_are_on_the_estimators_gpu(monkeypatch):
    # The crops are cut on the estimator's device and handed to ONNX Runtime by
    # address: read on another GPU, they are another GPU's memory.
    from rtcosmik.front_end.instanthmr import estimator as module
    from rtcosmik.front_end.third_party import instanthmr as vendored

    built = []
    monkeypatch.setattr(module, "InstantHMR", lambda *args, **kwargs: built.append(kwargs) or
                        SimpleNamespace(provider="TensorrtExecutionProvider", faces=None))
    monkeypatch.setattr(module, "MHRLandmarks", lambda *args: None)
    estimator = InstantHMREstimator.__new__(InstantHMREstimator)
    estimator._files = instanthmr_files("weights", "medium-commercial")
    estimator._device = lambda model, cache: "tensorrt"
    estimator.device, estimator._cameras, estimator.surface_indices = "cuda:1", 2, None
    estimator.indices, estimator._marker_names = [], []
    estimator.logger = logging.getLogger("test")
    estimator._load_model()
    assert [kwargs["device_id"] for kwargs in built] == [1, 1]

    bound = []
    binding = SimpleNamespace(bind_input=lambda *args: bound.append(args),
                              bind_cpu_input=lambda *args: None, bind_output=lambda *args: None,
                              copy_outputs_to_cpu=lambda: [None] * 4)
    hmr = vendored.InstantHMR.__new__(vendored.InstantHMR)
    hmr.device_id, hmr.n_crops, hmr.input_size = 1, 2, 288
    hmr.network = SimpleNamespace(io_binding=lambda: binding, run_with_iobinding=lambda b: None)
    hmr.estimate_crops(1234, np.zeros((2, 3)), np.zeros((2, 4)), 1000.0, (640.0, 360.0))
    assert bound[0][:3] == ("image", "cuda", 1)

    options = vendored._with_device(
        [("TensorrtExecutionProvider", {"trt_fp16_enable": True}), "CUDAExecutionProvider",
         "CPUExecutionProvider"], 1)
    assert options == [("TensorrtExecutionProvider", {"trt_fp16_enable": True, "device_id": 1}),
                       ("CUDAExecutionProvider", {"device_id": 1}), "CPUExecutionProvider"]


# ---- On the GPU, opt-in ----

@needs_files
def test_the_estimator_on_the_sample_keeps_the_contract_near_nlf(gpu):
    import rtcosmik.model_weights as model_weights
    from rtcosmik.calibration.files import load_camera_parameters
    from rtcosmik.human_model.collision_body import surface_points
    from rtcosmik.front_end.views import extract_views
    chosen = copy.copy(settings)
    chosen.pose_estimator = "instanthmr"
    try:
        arguments = model_weights.estimator_arguments(chosen, len(CAMERAS))
    except (FileNotFoundError, RuntimeError) as exc:
        pytest.skip(f"no detector engine: {exc}")
    mtxs = load_camera_parameters(str(SAMPLE / "cam_params" / "2112"), CAMERAS)[0]
    surface = surface_points()[0]
    estimator = model_weights.estimator_class(chosen)(
        **arguments, image_size=(1280, 720), cam_Ks=[np.asarray(K, float) for K in mtxs],
        surface_indices=surface)
    captures = [cv2.VideoCapture(str(SAMPLE / "videos" / "2112" / "RobotWelding" / f"camera_{c}.mp4"))
                for c in CAMERAS]
    with np.load(FIXTURE / "frontend.npz") as data:
        nlf = data["poses3d"]
    for frame in range(5):
        out = estimator.estimate_from_frames([capture.read()[1] for capture in captures])[0]
        views = extract_views(out, len(CAMERAS))
        check_views(views, len(CAMERAS), len(settings.marker_names))
        assert views.valid_cam_ids == [0, 1, 2, 3] and views.uncertainties is None
        for c in range(len(CAMERAS)):
            assert np.median(np.linalg.norm(views.poses3d[c] - nlf[frame, c], axis=1)) < 0.15
        body = extract_views(estimator.surface(), len(CAMERAS))
        check_views(body, len(CAMERAS), len(surface))


@pytest.fixture(scope="session")
def gpu():
    if os.environ.get("RTCOSMIK_GPU_TESTS") != "1":
        pytest.skip("set RTCOSMIK_GPU_TESTS=1: runs InstantHMR on the GPU")
