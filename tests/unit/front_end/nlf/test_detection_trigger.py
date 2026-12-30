"""When the detector runs (``settings.detection_trigger``): on every frame, or on
the first frame and when a view loses the person, each view's box following
NLF's keypoints of the previous frame in between.

The keypoint box (the rectangle around NLF's 2D keypoints) is turned into the box
the detector would give by KEYPOINT_BOX: width and height factors, x and y
shifts. With "when_lost", the detector runs on the next frame after a view
without a box or a keypoint box that is unusable. With either trigger, a view
whose NLF uncertainty says its box holds nobody is dropped, and on a frame the
detector runs, a person extending past the detector box (part of them hidden)
is cropped with their whole extent. On the GPU, opt-in (RTCOSMIK_GPU_TESTS=1):
detecting when lost against detecting on every frame on the sample.
"""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rtcosmik.front_end.estimator import KEYPOINT_BOX
from rtcosmik.front_end.nlf.estimator import NLFEstimator

W, H = 1280, 720
K = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]])
BOX = (400.0, 100.0, 600.0, 600.0)          # x1, y1, x2, y2: where the detector finds the person
SEEN, NOBODY = 0.03, 1.0                    # NLF's uncertainty on the person, on an empty box
never = lambda frame, view: False           # noqa: E731


class _Boxes:
    def __init__(self, boxes):
        self.xyxy = torch.tensor([b[:4] for b in boxes], dtype=torch.float32).reshape(-1, 4)
        self.conf = torch.full((len(boxes),), 0.9)

    def __len__(self):
        return len(self.conf)


class _Scene:
    """The person, at BOX moved ``motion`` pixels right per frame, in every view but
    those where they are ``gone(frame, view)``; ``hidden(frame, view)`` of their
    height, from their feet up, is behind something."""

    def __init__(self, motion=0.0, gone=never, hidden=lambda frame, view: 0.0):
        self.motion, self.gone, self.hidden, self.frame = motion, gone, hidden, 0

    def box(self):
        shift = self.motion * self.frame
        return (BOX[0] + shift, BOX[1], BOX[2] + shift, BOX[3])

    def visible(self, view):
        """The part of the person the detector sees in ``view``."""
        x1, y1, x2, y2 = self.box()
        return (x1, y1, x2, y2 - self.hidden(self.frame, view) * (y2 - y1))


class _Detector:
    """Finds the person where they are, except where they are gone or ``missed(frame,
    view)``; records the frames it runs on."""

    def __init__(self, scene, missed=never):
        self.scene, self.missed, self.passes = scene, missed, []

    def predict(self, frames, **kwargs):
        f = self.scene.frame
        self.passes.append(f)
        return [SimpleNamespace(boxes=_Boxes([] if self.scene.gone(f, v) or self.missed(f, v)
                                             else [self.scene.visible(v)]))
                for v in range(len(frames))]


def _keypoints(box):
    """The corners of the keypoints of a person the detector finds at ``box``: the
    rectangle KEYPOINT_BOX turns into ``box``."""
    x1, y1, x2, y2 = box
    w, h = (x2 - x1) / KEYPOINT_BOX[0], (y2 - y1) / KEYPOINT_BOX[1]
    cx, cy = (x1 + x2) / 2 - KEYPOINT_BOX[2] * w, (y1 + y2) / 2 - KEYPOINT_BOX[3] * h
    return [[cx - w / 2, cy - h / 2], [cx + w / 2, cy + h / 2]]


class _NLF:
    """The person's keypoints where they are, in every view given a box (whatever
    the box), uncertain where they are gone or ``unseen(frame, view)``; records the
    boxes."""

    def __init__(self, scene):
        self.scene, self.boxes, self.unseen = scene, [], never

    def estimate_poses_batched(self, imgs, boxes, **kwargs):
        self.boxes.append([box.clone() for box in boxes])
        corners = _keypoints(self.scene.box())
        f = self.scene.frame
        sigma = [NOBODY if self.scene.gone(f, v) or self.unseen(f, v) else SEEN for v in range(len(boxes))]
        return {"poses2d": [torch.tensor([corners] * len(b)).reshape(len(b), 2, 2) for b in boxes],
                "poses3d": [torch.ones(len(b), 2, 3) for b in boxes],
                "uncertainties": [torch.full((len(b), 2), s) for b, s in zip(boxes, sigma)]}


def _estimator(trigger="when_lost", motion=0.0, gone=never, missed=never, hidden=lambda frame, view: 0.0,
               cameras=2):
    estimator = NLFEstimator.__new__(NLFEstimator)     # no models are loaded
    estimator.device, estimator.geom_dtype, estimator.C = "cpu", torch.float32, cameras
    estimator.W, estimator.H, estimator.imgsz, estimator.conf = W, H, 640, 0.2
    estimator._locked_boxes_xyxy, estimator._lock_missing_count = [None] * cameras, [0] * cameras
    estimator.Kt = estimator.weights = None
    estimator.layout = None
    estimator.preprocess_batch = lambda frames: None
    estimator.scene = _Scene(motion, gone, hidden)
    estimator.yolo = _Detector(estimator.scene, missed)
    estimator.backend, estimator.nlf0 = "torchscript", _NLF(estimator.scene)
    estimator._start_tracking(trigger)
    return estimator


def _run(estimator, frames):
    """Per frame, the held views and each view's number of poses; the tracked boxes
    the estimator returns go to ``estimator.tracked``."""
    held, poses, estimator.tracked = [], [], []
    for frame in range(frames):
        estimator.scene.frame = frame
        out, _, _, tracked = estimator.estimate_from_frames([None] * estimator.C)
        held.append(estimator.held_views)
        poses.append([len(view) for view in out["poses3d"]])
        estimator.tracked.append(tracked)
    return held, poses


def _given(estimator, frame, view=0):
    """The xyxy box NLF was given in ``view`` on ``frame``."""
    x, y, w, h = estimator.nlf0.boxes[frame][view][0, :4].tolist()
    return [x, y, x + w, y + h]


def _moved(shift):
    return [BOX[0] + shift, BOX[1], BOX[2] + shift, BOX[3]]


def test_while_no_view_is_lost_the_detector_runs_on_the_first_frame_only():
    estimator = _estimator()
    _run(estimator, 6)
    assert estimator.yolo.passes == [0]


def test_on_every_frame_the_detector_runs_on_every_frame():
    estimator = _estimator("every_frame")
    _run(estimator, 4)
    assert estimator.yolo.passes == [0, 1, 2, 3]


def test_between_detections_the_box_is_where_the_keypoints_were_on_the_previous_frame():
    # The person walks 10 px right per frame.
    estimator = _estimator(motion=10.0)
    _run(estimator, 4)
    for frame, shift in ((0, 0.0), (1, 0.0), (2, 10.0), (3, 20.0)):
        for view in range(2):
            assert _given(estimator, frame, view) == pytest.approx(_moved(shift), abs=1e-3), (frame, view)


def test_the_box_between_detections_is_the_keypoint_box_turned_into_the_detectors():
    # The keypoints' rectangle is smaller than the detector's box and off its centre:
    # the box between detections is the detector's, not the keypoints'.
    (x1, y1), (x2, y2) = _keypoints(BOX)
    assert x2 - x1 < BOX[2] - BOX[0] and y2 - y1 < BOX[3] - BOX[1]
    estimator = _estimator()
    _run(estimator, 2)
    assert _given(estimator, 1) == pytest.approx(list(BOX), abs=1e-3)


def test_between_detections_no_view_is_held():
    estimator = _estimator()
    held, _ = _run(estimator, 3)
    assert held == [(), (), ()]


def test_a_view_whose_box_holds_nobody_is_dropped_until_the_detector_finds_the_person_again():
    # The person is gone from view 1 on frames 2-4: dropped from the first of them,
    # the detector on every following frame, held box included, until frame 5
    # finds them; then the keypoints again.
    estimator = _estimator(gone=lambda frame, view: view == 1 and 2 <= frame <= 4)
    held, poses = _run(estimator, 7)
    assert [p[1] for p in poses] == [1, 1, 0, 0, 0, 1, 1]
    assert [p[0] for p in poses] == [1] * 7
    assert held[3] == ()                      # its held box showed nobody: dropped, not held
    assert estimator.yolo.passes == [0, 3, 4, 5]


def test_a_view_held_at_a_detection_is_followed_by_its_keypoints():
    # View 0 loses the person on frame 2; at the detection of frame 3 the detector
    # misses them in view 1, whose box is held: NLF still sees them there, so frame 4
    # follows their keypoints, without the detector.
    estimator = _estimator(gone=lambda frame, view: (frame, view) == (2, 0),
                           missed=lambda frame, view: (frame, view) == (3, 1))
    held, poses = _run(estimator, 6)
    assert held[3] == (1,) and poses[3] == [1, 1]
    assert held[4] == () and poses[4] == [1, 1]
    assert estimator.yolo.passes == [0, 3]


def test_a_view_without_a_box_makes_the_detector_run_on_every_frame():
    estimator = _estimator(missed=lambda frame, view: view == 1)
    _run(estimator, 4)
    assert estimator.yolo.passes == [0, 1, 2, 3]


def test_a_keypoint_box_mostly_outside_the_image_makes_the_detector_run_on_the_next_frame():
    # 850 px right per frame: on frame 1 the person is at x 1250-1450, 30 of their
    # 200 px inside the 1280-pixel image (under a quarter), so frame 2 runs the detector.
    estimator = _estimator(motion=850.0)
    _run(estimator, 3)
    assert estimator.yolo.passes == [0, 2]


def test_on_every_frame_a_held_box_showing_nobody_is_dropped():
    # The person leaves view 1 on frame 1: the detector misses them, the box is held,
    # and NLF finds nobody in it: the view is dropped, not held.
    estimator = _estimator("every_frame", gone=lambda frame, view: view == 1 and frame >= 1)
    held, poses = _run(estimator, 3)
    assert held == [(), (), ()]
    assert poses == [[1, 1], [1, 0], [1, 0]]
    assert estimator.yolo.passes == [0, 1, 2]


def test_on_every_frame_a_detection_where_nlf_finds_nobody_is_dropped():
    # The detector still finds a box in view 1 (say, a poster of a person), NLF
    # finds nobody in it.
    estimator = _estimator("every_frame")
    estimator.nlf0.unseen = lambda frame, view: view == 1
    held, poses = _run(estimator, 2)
    assert held == [(), ()]
    assert poses == [[1, 0], [1, 0]]


def test_on_every_frame_a_held_box_with_the_person_still_in_it_is_kept():
    estimator = _estimator("every_frame", missed=lambda frame, view: (frame, view) == (1, 1))
    held, poses = _run(estimator, 2)
    assert held[1] == (1,) and poses[1] == [1, 1]


HIDE_60 = (BOX[0], BOX[1], BOX[2], BOX[1] + 0.4 * (BOX[3] - BOX[1]))   # what the detector sees of BOX


def test_with_nobody_hidden_nlf_crops_the_detector_box():
    # Walking 10 px right per frame: the box from the previous keypoints lags 10 px,
    # their union is 5 % larger than the detector box, under HIDDEN_EXTENT.
    estimator = _estimator("every_frame", motion=10.0)
    _run(estimator, 3)
    for frame in range(3):
        assert _given(estimator, frame, 1) == pytest.approx(_moved(10.0 * frame), abs=1e-3), frame


def test_a_person_partly_hidden_is_cropped_with_their_whole_extent():
    # From frame 1, view 1 sees only the person's upper 40 %: NLF still gets their
    # whole box, from the previous frame's keypoints; view 0 its detector box.
    estimator = _estimator("every_frame", hidden=lambda frame, view: 0.6 if view == 1 and frame >= 1 else 0.0)
    _run(estimator, 3)
    for frame in (1, 2):
        assert _given(estimator, frame, 1) == pytest.approx(list(BOX), abs=1e-3), frame
        assert _given(estimator, frame, 0) == pytest.approx(list(BOX), abs=1e-3), frame


def test_the_tracked_box_of_a_partly_hidden_person_stays_the_detectors():
    estimator = _estimator("every_frame", hidden=lambda frame, view: 0.6 if view == 1 and frame >= 1 else 0.0)
    _run(estimator, 2)
    x, y, w, h = estimator.tracked[1][1][0, :4].tolist()
    assert [x, y, x + w, y + h] == pytest.approx(list(HIDE_60), abs=1e-3)
    assert estimator._locked_boxes_xyxy[1].tolist() == pytest.approx(list(HIDE_60), abs=1e-3)


def test_on_the_first_frame_a_partly_hidden_person_is_cropped_as_detected():
    # No keypoints yet.
    estimator = _estimator("every_frame", hidden=lambda frame, view: 0.6 if view == 1 else 0.0)
    _run(estimator, 1)
    assert _given(estimator, 0, 1) == pytest.approx(list(HIDE_60), abs=1e-3)


def test_a_detector_box_mostly_off_the_keypoints_is_cropped_alone():
    # 150 px right in one frame: the detector box overlaps the previous keypoint box
    # on a quarter of itself, too little for the same person; their union, 1.75
    # times the detector box, is not used.
    estimator = _estimator("every_frame", motion=150.0)
    _run(estimator, 2)
    assert _given(estimator, 1, 1) == pytest.approx(_moved(150.0), abs=1e-3)


def test_a_detection_with_when_lost_crops_a_partly_hidden_person_whole_too():
    # View 0 loses the person on frame 2, so frame 3 detects; view 1 is 60 % hidden
    # from frame 3: NLF gets its whole box.
    estimator = _estimator(gone=lambda frame, view: (frame, view) == (2, 0),
                           hidden=lambda frame, view: 0.6 if view == 1 and frame >= 3 else 0.0)
    _run(estimator, 4)
    assert 3 in estimator.yolo.passes
    assert _given(estimator, 3, 1) == pytest.approx(list(BOX), abs=1e-3)


class _TiledDetector(_Detector):
    """Finds the person where they are, in every view of the tiled image."""

    def __init__(self, scene, layout):
        super().__init__(scene)
        self.layout = layout

    def predict(self, images, **kwargs):
        self.passes.append(self.scene.frame)
        (sx, sy), box = self.layout.scale, self.scene.box()
        in_canvas = [[box[0] * sx + x0, box[1] * sy + y0, box[2] * sx + x0, box[3] * sy + y0]
                     for x0, y0 in self.layout.origins]
        return [SimpleNamespace(boxes=_Boxes(in_canvas))]


# ---- Something the detector takes for a person ----

ROBOT = (300.0, 420.0, 520.0, 640.0)        # a robot arm, beside the person at BOX


def _beside_a_robot(trigger="every_frame", person=lambda frame: True, robot=lambda frame: True):
    """One view of a robot arm the detector takes for a person, and of the person
    on the frames it finds them; NLF finds nobody in a box on the robot."""
    estimator = _estimator(trigger, cameras=1)

    def predict(frames, **kwargs):
        f = estimator.scene.frame
        return [SimpleNamespace(boxes=_Boxes([ROBOT] * robot(f) + [BOX] * person(f)))]

    estimator.yolo = SimpleNamespace(predict=predict)
    estimator.nlf0.unseen = lambda f, v: _given(estimator, -1)[1] == ROBOT[1]
    return estimator


@pytest.mark.parametrize("trigger", ["every_frame", "when_lost"])
def test_a_box_where_nlf_finds_nobody_for_ten_frames_is_left_for_the_person(trigger):
    estimator = _beside_a_robot(trigger, person=lambda f: f > 0)      # the robot is found first

    _, poses = _run(estimator, 30)

    assert poses == [[0]] * 10 + [[1]] * 20


def test_once_left_it_is_not_taken_when_the_detector_misses_the_person():
    estimator = _beside_a_robot(person=lambda f: f > 0 and f % 5 != 0)

    held, poses = _run(estimator, 40)

    assert poses[11:] == [[1]] * 29
    assert [f for f in range(11, 40) if held[f]] == [15, 20, 25, 30, 35]      # held on the person


def test_a_person_who_comes_where_nobody_was_is_seen():
    estimator = _beside_a_robot(person=lambda f: False)
    _run(estimator, 25)
    estimator.nlf0.unseen = never                   # someone is in that box now

    _, poses = _run(estimator, 30)

    assert poses == [[1]] * 30
    assert not any(estimator._nobody_boxes)         # and it is a place like any other


def test_a_person_hidden_for_under_ten_frames_is_not_left_for_another():
    estimator = _beside_a_robot()
    estimator.nlf0.unseen = lambda f, v: f < 9      # the first box is the tracked person's

    _, poses = _run(estimator, 12)

    assert poses == [[0]] * 9 + [[1]] * 3
    assert all(_given(estimator, f) == list(ROBOT) for f in range(12))


def test_tiled_detection_follows_the_keypoints_between_detections_too():
    from rtcosmik.front_end import tiling
    estimator = _estimator(motion=10.0)
    estimator.layout = tiling.layout(2, (H, W), (736, 1280))
    estimator._canvas = torch.zeros(1, 3, 736, 1280)
    estimator.preprocess_batch = lambda frames: torch.zeros(2, 3, H, W)
    estimator.yolo = _TiledDetector(estimator.scene, estimator.layout)

    _run(estimator, 4)

    assert estimator.yolo.passes == [0]
    assert _given(estimator, 3, 1) == pytest.approx(_moved(20.0), abs=0.05)


def test_an_unknown_trigger_stops_the_estimator_at_once():
    with pytest.raises(ValueError, match=r"trigger is 'sometimes'; expected one of \('every_frame', 'when_lost'\)"):
        NLFEstimator(yolo_path="none.engine", nlf_path="none.torchscript", cano_path="none.npy",
                     image_size=(W, H), cam_Ks=[K] * 2, indices=[0, 1], trigger="sometimes")


def test_the_estimator_arguments_carry_the_trigger(monkeypatch):
    import rtcosmik.model_weights as model_weights
    from rtcosmik.config_loader import settings
    monkeypatch.setattr(model_weights, "detector_engine", lambda settings, cameras: "detector.engine")
    chosen = copy.copy(settings)
    chosen.detection_trigger = "when_lost"
    assert model_weights.estimator_arguments(chosen, 4)["trigger"] == "when_lost"


# ---- On the GPU, opt-in ----

def test_cropping_on_the_gpu_compiles_nothing(gpu):
    """``Tensor.prod`` did, on the second frame of a session: 0.3 s, and the
    process then read its text files as ASCII."""
    import locale
    estimator = _estimator()
    estimator.device = "cuda"
    detected = [torch.tensor([[400.0, 100.0, 200.0, 200.0]], device="cuda")] * 2
    before = locale.nl_langinfo(locale.CODESET)

    crops = estimator._crop_boxes(detected, [torch.tensor(BOX, device="cuda")] * 2)

    assert [c.tolist() for c in crops] == [[[400.0, 100.0, 200.0, 500.0]]] * 2
    assert locale.nl_langinfo(locale.CODESET) == before


def test_detecting_when_lost_tracks_the_sample_like_detection_on_every_frame(gpu):
    import cv2
    from rtcosmik.calibration.files import load_camera_parameters
    from rtcosmik.config_loader import settings
    from rtcosmik.front_end.estimator import EstimatorFrontEnd
    from rtcosmik.calibration import Calibration
    from rtcosmik.pipeline.frame_pipeline import FramePipeline
    root = Path(__file__).resolve().parents[4]
    sample, fixture = root / "data" / "comfi_sample", root / "data" / "fixtures" / "sample_2112_RobotWelding"
    missing = [str(p) for p in (sample, fixture, settings.nlf_path) if not Path(p).exists()]
    if missing:
        pytest.skip(f"needs {', '.join(missing)}")
    cameras = (0, 2, 4, 6)
    captures = [cv2.VideoCapture(str(sample / "videos" / "2112" / "RobotWelding" / f"camera_{c}.mp4"))
                for c in cameras]
    frames = [[capture.read()[1] for capture in captures] for _ in range(100)]
    mtxs = load_camera_parameters(str(sample / "cam_params" / "2112"), cameras)[0]
    with np.load(fixture / "frontend.npz") as data:
        calibration = Calibration(intrinsics=mtxs, projections=data["projections"],
                                  world_R=data["world_R1_cam"], world_T=data["world_T1_cam"])
    subject = json.loads((fixture / "meta.json").read_text())["subject"]
    runs = {}
    for trigger in ("every_frame", "when_lost"):
        chosen = copy.copy(settings)
        chosen.detection_trigger = trigger
        chosen.nlf_backend, chosen.detection_mode = "torchscript", "per_view"   # as measured
        front_end, views = EstimatorFrontEnd(chosen, calibration.intrinsics, image_size=(W, H)), []

        def recorded(frame_set, front_end=front_end, views=views):
            views.append(front_end(frame_set))
            return views[-1]

        pipeline = FramePipeline(chosen, calibration,
                                 subject=(subject["height"], subject["weight"], subject["gender"]),
                                 front_end=recorded)
        results = [pipeline.process(f) for f in frames]
        runs[trigger] = [v for v, _ in views], results
        del front_end, pipeline
        torch.cuda.empty_cache()

    (every, every_results), (lost, lost_results) = runs["every_frame"], runs["when_lost"]
    landmark = np.concatenate([
        np.linalg.norm(a.poses3d[i] - b.poses3d[i], axis=-1).ravel() * 1000
        for a, b in zip(every, lost) for i in range(len(cameras))
        if a.poses3d[i] is not None and b.poses3d[i] is not None])
    angle = np.degrees(np.abs(np.stack([a.q[7:] - b.q[7:] for a, b in zip(every_results, lost_results)
                                        if a.q is not None and b.q is not None])))
    print(f"when lost against every frame, 100 frame sets: landmarks median {np.median(landmark):.2f} mm, "
          f"p99 {np.percentile(landmark, 99):.2f}, max {landmark.max():.2f}; joint angles median "
          f"{np.median(angle):.3f} deg, max {angle.max():.2f}")
    assert [r.status for r in every_results] == [r.status for r in lost_results]
    # Measured: landmarks 7.38 mm median, 46.7 mm at most; joint angles 0.304 deg
    # median, 2.32 deg at most. A guard against regressions, not an error: over
    # the whole sample both triggers score alike against the motion capture.
    assert np.median(landmark) < 10.0 and landmark.max() < 90.0
    assert np.median(angle) < 0.5 and angle.max() < 4.0
