"""FramePipeline against the characterization reference, and its per-frame contract.

The parity test replays the recorded front-end output through FramePipeline
with an injected front end and compares to ``reference.npz``, which was written
by today's chain (see replay.py). The behaviour tests use synthetic views and
stub the solver, so they run without the fixture.
"""
import dataclasses
import json
import logging
import types

import numpy as np
import pytest

from replay import fixture_dir, fused_in_world, load_views
from test_pipeline_characterization import Q_ATOL

from rtcosmik.front_end import Views
from rtcosmik.fusion import Fusion
from rtcosmik.calibration import Calibration
from rtcosmik.hands.stream import Hands
from rtcosmik.hands.touch import NO_TOUCH, Touch
from rtcosmik.pipeline.frame_pipeline import CalibratedModel, FramePipeline, FrameStatus


class RecordedFrontEnd:
    """Stands in for the detector + NLF: returns the next recorded ``Views``."""

    def __init__(self, views):
        self._views = iter(views)

    def __call__(self, frames):
        return next(self._views), {}


def test_frame_pipeline_matches_reference():
    directory = fixture_dir()
    if not (directory / "reference.npz").is_file():
        pytest.skip(f"no fixture and reference in {directory}; see test_pipeline_characterization.py")
    meta = json.loads((directory / "meta.json").read_text())
    with np.load(directory / "frontend.npz") as data:
        frontend = {key: data[key] for key in data.files}
    with np.load(directory / "reference.npz") as data:
        reference = {key: data[key] for key in data.files}

    calibration = Calibration(intrinsics=None, projections=frontend["projections"],
                              world_R=frontend["world_R1_cam"], world_T=frontend["world_T1_cam"])
    subject = meta["subject"]
    from rtcosmik.config_loader import settings
    pipeline = FramePipeline(settings, calibration,
                             subject=(subject["height"], subject["weight"], subject["gender"]),
                             front_end=RecordedFrontEnd(load_views(frontend)))

    out = {"frame": [], "fused": [], "markers": [], "q": []}
    statuses, valid_views = [], []
    for frame in range(frontend["valid"].shape[0]):
        result = pipeline.process(frames=None)
        statuses.append(result.status)
        valid_views.append(result.valid_views)
        if result.status is FrameStatus.LOST:
            continue
        out["frame"].append(frame)
        out["fused"].append(result.fused)
        out["markers"].append(result.markers)
        out["q"].append(result.q)

    assert statuses[0] is FrameStatus.CALIBRATING
    # Every camera saw the subject in every frame of the sample.
    assert set(statuses[1:]) == {FrameStatus.TRACKING}
    assert set(valid_views) == {frontend["projections"].shape[0]}
    np.testing.assert_array_equal(np.asarray(out["frame"]), reference["frame"])
    # The recorded fused points are in the reference camera's frame.
    np.testing.assert_allclose(np.asarray(out["fused"]), fused_in_world(reference["fused"], frontend), rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(out["markers"]), reference["markers"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(out["q"]), reference["q"], rtol=0, atol=Q_ATOL)


def test_a_recalibration_is_a_fresh_calibration():
    """Recalibrating a running pipeline gives the markers and joint angles of a
    new pipeline started on the same frame: nothing of the first calibration stays."""
    directory = fixture_dir()
    if not (directory / "reference.npz").is_file():
        pytest.skip(f"no fixture and reference in {directory}; see test_pipeline_characterization.py")
    subject = json.loads((directory / "meta.json").read_text())["subject"]
    with np.load(directory / "frontend.npz") as data:
        frontend = {key: data[key] for key in data.files}
    views = list(load_views(frontend))
    calibration = Calibration(intrinsics=None, projections=frontend["projections"],
                              world_R=frontend["world_R1_cam"], world_T=frontend["world_T1_cam"])
    from rtcosmik.config_loader import settings

    def pipeline(views):
        return FramePipeline(settings, calibration,
                             subject=(subject["height"], subject["weight"], subject["gender"]),
                             front_end=RecordedFrontEnd(views))

    start, after = 200, 20
    running = pipeline(views)
    for _ in range(start):
        running.process(None)
    running.recalibrate()
    recalibrated = [running.process(None) for _ in range(after)]
    fresh = pipeline(views[start:])
    started = [fresh.process(None) for _ in range(after)]

    assert recalibrated[0].status is FrameStatus.CALIBRATING
    for again, new in zip(recalibrated, started):
        assert again.status is new.status
        np.testing.assert_array_equal(again.markers, new.markers)
        np.testing.assert_allclose(again.q, new.q, rtol=0, atol=Q_ATOL)


# ---- Per-frame contract, on synthetic views with a stub solver ----

C, J = 2, 43


def _q(value):
    """A configuration, one entry per joint angle name, every entry ``value``."""
    from rtcosmik.config_loader import settings
    return np.full(len(settings.joint_angles_names), value)


class StubSolver:
    """Records calls instead of solving; every entry of q is the call count.

    ``fit_residual`` returns the class's ``residual``, and is not in ``calls``.
    """

    instances = []
    residual = 0.0
    # A calibration scales these (HumanSolver's); FrameResult.calibrated_model holds them.
    model = data = visual_model = collision_model = hand_model = hand_visual_model = None

    def __init__(self, *args, hands=False, **kwargs):
        self.calls = []
        # With hands, the markers it was given, and finger angles to give back.
        self.hands, self.frames, self.advances, self.touches = hands, [], [], []
        self.fingers = np.arange(40.0) if hands else None
        StubSolver.instances.append(self)

    def calibrate(self, mks):
        self.calls.append("calibrate")
        self.frames.append(mks)
        return _q(0.0)

    def step(self, mks, advance=1, touches=None):
        self.calls.append("step")
        self.frames.append(mks)
        self.advances.append(advance)
        self.touches.append(touches)
        return _q(float(len(self.calls)))

    def fit_residual(self, q, mks):
        return StubSolver.residual

    def start_trial(self, mks):
        self.calls.append("start_trial")
        return _q(-1.0)


def _calibration():
    projections = np.stack([np.hstack([np.eye(3), np.zeros((3, 1))])] * C)
    return Calibration(intrinsics=None, projections=projections,
                       world_R=np.eye(3), world_T=np.zeros(3))


def _seen():
    pose = np.random.default_rng(0).normal(size=(J, 3)).astype(np.float32)
    return Views([np.zeros((J, 2), np.float32)] * C, [pose] * C, None, list(range(C)))


def _unseen():
    return Views([None] * C, [None] * C, None, [])


def _seen_by_one():
    """The second camera lost the subject; the first still sees it."""
    seen = _seen()
    return Views([seen.keypoints[0], None], [seen.poses3d[0], None], None, [0])


@pytest.fixture
def stub_solver(monkeypatch):
    """Replace HumanSolver inside frame_pipeline; yields the created stub's calls."""
    import rtcosmik.pipeline.frame_pipeline as module
    StubSolver.instances = []
    StubSolver.residual = 0.0
    monkeypatch.setattr(module, "HumanSolver", StubSolver)
    return StubSolver.instances


def _pipeline(views, settings=None):
    if settings is None:
        from rtcosmik.config_loader import settings
    return FramePipeline(settings, _calibration(), front_end=RecordedFrontEnd(views))


def test_lost_frames_reach_neither_filter_nor_solver(stub_solver):
    pipeline = _pipeline([_unseen(), _seen(), _unseen(), _seen()])

    results = [pipeline.process(None) for _ in range(4)]

    assert [r.status for r in results] == [FrameStatus.LOST, FrameStatus.CALIBRATING,
                                           FrameStatus.LOST, FrameStatus.TRACKING]
    assert stub_solver[0].calls == ["calibrate", "step"]
    lost = results[0]
    assert lost.fused is None and lost.markers is None and lost.q is None


def test_first_fused_frame_calibrates_then_tracks(stub_solver):
    pipeline = _pipeline([_seen()] * 3)

    statuses = [pipeline.process(None).status for _ in range(3)]

    assert statuses == [FrameStatus.CALIBRATING, FrameStatus.TRACKING, FrameStatus.TRACKING]
    assert stub_solver[0].calls == ["calibrate", "step", "step"]


def test_a_frame_with_fewer_views_than_cameras_is_degraded(stub_solver):
    pipeline = _pipeline([_seen_by_one(), _seen(), _seen_by_one()])

    results = [pipeline.process(None) for _ in range(3)]

    # Calibration reports its views but stays calibrating; a degraded frame is still fitted.
    assert [r.status for r in results] == [FrameStatus.CALIBRATING, FrameStatus.TRACKING,
                                           FrameStatus.DEGRADED]
    assert [r.valid_views for r in results] == [1, C, 1]
    assert [r.fused_views for r in results] == [(0,), (0, 1), (0,)]
    assert stub_solver[0].calls == ["calibrate", "step", "step"]
    assert results[2].markers is not None and results[2].q is not None


def test_lost_frames_are_counted_until_a_view_returns(stub_solver):
    pipeline = _pipeline([_unseen(), _seen(), _unseen(), _unseen(), _seen_by_one(), _seen()])

    results = [pipeline.process(None) for _ in range(6)]

    assert [r.status for r in results] == [
        FrameStatus.LOST, FrameStatus.CALIBRATING, FrameStatus.LOST, FrameStatus.LOST,
        FrameStatus.DEGRADED, FrameStatus.TRACKING]
    assert [r.consecutive_lost for r in results] == [1, 0, 1, 2, 0, 0]
    assert [r.valid_views for r in results] == [0, C, 0, 0, 1, C]
    assert [r.fused_views for r in results] == [(), (0, 1), (), (), (0,), (0, 1)]


def _seen_without(landmark):
    """Both cameras see the subject, but neither has ``landmark``."""
    seen = _seen()
    pose = seen.poses3d[0].copy()
    pose[landmark] = np.nan
    return Views(seen.keypoints, [pose] * C, None, list(range(C)))


def test_a_frame_with_a_landmark_no_view_saw_is_lost(stub_solver):
    pipeline = _pipeline([_seen(), _seen_without(5), _seen()])

    results = [pipeline.process(None) for _ in range(3)]

    assert [r.status for r in results] == [FrameStatus.CALIBRATING, FrameStatus.LOST,
                                           FrameStatus.TRACKING]
    lost = results[1]
    assert lost.missing.tolist() == [landmark == 5 for landmark in range(J)]
    assert np.isnan(lost.fused[5]).all()
    assert np.isfinite(np.delete(lost.fused, 5, axis=0)).all()
    assert lost.markers is None and lost.q is None
    assert (lost.valid_views, lost.fused_views, lost.consecutive_lost) == (C, (0, 1), 1)
    assert not results[2].missing.any()
    assert stub_solver[0].calls == ["calibrate", "step"]


def test_the_filter_never_sees_a_frame_with_a_missing_landmark(stub_solver, monkeypatch):
    import rtcosmik.pipeline.frame_pipeline as module
    filtered = []

    class SpyFilter:
        """Stands in for MarkerFilter: records each frame it is given and returns it."""

        def __init__(self, *args):
            pass

        def __call__(self, frame, advance=1):
            filtered.append(np.array(frame))
            return np.asarray(frame, dtype=float)

    monkeypatch.setattr(module, "MarkerFilter", SpyFilter)
    pipeline = _pipeline([_seen(), _seen_without(5), _seen()])

    [pipeline.process(None) for _ in range(3)]

    assert len(filtered) == 2
    assert all(np.isfinite(frame).all() for frame in filtered)


def test_calibration_waits_for_a_frame_with_every_landmark(stub_solver):
    pipeline = _pipeline([_seen_without(0), _seen()])

    results = [pipeline.process(None) for _ in range(2)]

    assert [r.status for r in results] == [FrameStatus.LOST, FrameStatus.CALIBRATING]
    assert stub_solver[0].calls == ["calibrate"]


# Recovery after a gap (ADR-0007): the filter always re-seeds; the IK restarts
# only when stepping on misses the markers by more than settings.restart_residual.

def _seen_at(offset):
    """Both cameras see the subject, moved by ``offset`` metres along every axis."""
    seen = _seen()
    pose = seen.poses3d[0] + np.float32(offset)
    return Views(seen.keypoints, [pose] * C, None, list(range(C)))


def test_after_a_gap_the_filter_restarts_from_the_returning_frame(stub_solver):
    with_gap = _pipeline([_seen_at(0.0), _unseen(), _seen_at(1.0)])
    without = _pipeline([_seen_at(0.0), _seen_at(1.0)])

    back = [with_gap.process(None) for _ in range(3)][-1]
    followed = [without.process(None) for _ in range(2)][-1]

    returning = _seen_at(1.0).poses3d[0]
    np.testing.assert_allclose(back.markers, returning, rtol=0, atol=1e-9)
    # Without the gap the filter still lags behind the step: the re-seed is real.
    assert np.abs(followed.markers - returning).max() > 0.1


def test_a_gap_that_stepping_on_follows_does_not_restart(stub_solver):
    StubSolver.residual = 0.019          # below the default 0.020 m
    pipeline = _pipeline([_seen(), _unseen(), _seen()])

    results = [pipeline.process(None) for _ in range(3)]

    assert stub_solver[0].calls == ["calibrate", "step"]
    assert [r.restarted for r in results] == [False, False, False]


def test_a_gap_that_stepping_on_misses_restarts_the_ik(stub_solver):
    StubSolver.residual = 0.021
    pipeline = _pipeline([_seen(), _unseen(), _seen()])

    results = [pipeline.process(None) for _ in range(3)]

    assert stub_solver[0].calls == ["calibrate", "step", "start_trial"]
    assert [r.restarted for r in results] == [False, False, True]
    assert results[2].status is FrameStatus.TRACKING
    np.testing.assert_array_equal(results[2].q, _q(-1.0))   # the restart's q


def test_without_a_gap_the_ik_never_restarts(stub_solver):
    StubSolver.residual = 1.0
    pipeline = _pipeline([_unseen(), _seen(), _seen(), _seen()])

    results = [pipeline.process(None) for _ in range(4)]

    # A gap before the calibration only delays it.
    assert stub_solver[0].calls == ["calibrate", "step", "step"]
    assert not any(r.restarted for r in results)


def test_restarts_are_at_least_the_interval_apart(stub_solver, caplog):
    import logging
    StubSolver.residual = 1.0
    # 0.1 s at 40 Hz: 4 processed frames.
    settings = _settings_with(restart_interval=0.1)
    pipeline = _pipeline([_seen(), _unseen(), _seen(), _unseen(), _seen(), _seen(),
                          _unseen(), _seen()], settings)

    with caplog.at_level(logging.INFO, logger="rtcosmik.pipeline.frame_pipeline"):
        results = [pipeline.process(None) for _ in range(8)]

    assert [r.restarted for r in results] == [False, False, True, False, False, False,
                                              False, True]
    assert stub_solver[0].calls.count("start_trial") == 2
    withheld = [r for r in caplog.records if r.levelno == logging.WARNING
                and r.name == "rtcosmik.pipeline.frame_pipeline"]
    assert len(withheld) == 1 and "withheld" in withheld[0].getMessage()


def test_without_a_restart_residual_the_ik_never_restarts(stub_solver):
    StubSolver.residual = 1.0
    pipeline = _pipeline([_seen_at(0.0), _unseen(), _seen_at(1.0)],
                         _settings_with(restart_residual=None))

    results = [pipeline.process(None) for _ in range(3)]

    assert stub_solver[0].calls == ["calibrate", "step"]
    assert not any(r.restarted for r in results)
    # The filter still re-seeds.
    np.testing.assert_allclose(results[2].markers, _seen_at(1.0).poses3d[0], rtol=0, atol=1e-9)


# Held views (ADR-0007): views whose detection box was held from an earlier frame.

def _two_poses(held=()):
    """Two cameras, 0.1 m apart along every axis; ``held`` lists the held ones."""
    pose = np.random.default_rng(0).normal(size=(J, 3)).astype(np.float32)
    return Views([None] * C, [pose, pose + np.float32(0.1)], None, list(range(C)), tuple(held))


def test_a_held_view_next_to_a_fresh_one_is_flagged_and_fused(stub_solver):
    pipeline = _pipeline([_two_poses(), _two_poses(held=(1,))])

    results = [pipeline.process(None) for _ in range(2)]

    assert [r.status for r in results] == [FrameStatus.CALIBRATING, FrameStatus.DEGRADED]
    assert [r.held_views for r in results] == [(), (1,)]
    assert (results[1].valid_views, results[1].fused_views) == (C, (0, 1))
    np.testing.assert_array_equal(results[1].fused, Fusion(_calibration(), J)(_two_poses()).points)


def test_a_frame_whose_every_view_is_held_is_lost(stub_solver):
    # The subject may have left every view, and NLF would then estimate from the background.
    pipeline = _pipeline([_two_poses(), _two_poses(held=(0, 1)), _two_poses()])

    results = [pipeline.process(None) for _ in range(3)]

    assert results[1].status is FrameStatus.LOST
    assert (results[1].held_views, results[1].valid_views, results[1].fused_views,
            results[1].consecutive_lost) == ((0, 1), 0, (), 1)
    # The next fresh frame ends a gap: the IK steps on and its fit is checked.
    assert stub_solver[0].calls == ["calibrate", "step"]


class ImageFrontEnd(RecordedFrontEnd):
    """A recorded front end that also keeps the images it was given."""

    def __init__(self, views):
        super().__init__(views)
        self.images = []

    def __call__(self, frames):
        self.images.append(frames)
        return super().__call__(frames)


def _image():
    return np.full((4, 6, 3), 7, np.uint8)


def test_a_camera_without_a_frame_is_left_out_and_the_frame_degraded(stub_solver):
    from rtcosmik.config_loader import settings
    # A black image stands in for the camera's: the detector engines take one
    # image per camera. Whatever comes out for it, even a held box, is dropped.
    front_end = ImageFrontEnd([_two_poses(), _two_poses(held=(1,))])
    pipeline = FramePipeline(settings, _calibration(), front_end=front_end)

    results = [pipeline.process([_image(), _image()]), pipeline.process([_image(), None])]

    given = front_end.images[1]
    assert given[0] is not None and given[1].shape == _image().shape and not given[1].any()
    degraded = results[1]
    assert degraded.status is FrameStatus.DEGRADED
    assert (degraded.offline_views, degraded.fused_views, degraded.valid_views,
            degraded.held_views) == ((1,), (0,), 1, ())
    alone = _two_poses()._replace(poses3d=[_two_poses().poses3d[0], None], valid_cam_ids=[0])
    np.testing.assert_array_equal(degraded.fused, Fusion(_calibration(), J)(alone).points)
    assert results[0].offline_views == ()


def test_a_frame_with_no_camera_frame_is_lost_without_the_front_end(stub_solver):
    from rtcosmik.config_loader import settings
    front_end = ImageFrontEnd([_two_poses()])
    pipeline = FramePipeline(settings, _calibration(), front_end=front_end)

    result = pipeline.process([None, None])

    assert front_end.images == []
    assert (result.status, result.offline_views, result.consecutive_lost) == (
        FrameStatus.LOST, (0, 1), 1)


def test_views_for_another_camera_count_are_refused(stub_solver):
    three_views = Views([None] * 3, [None] * 3, None, [])
    pipeline = _pipeline([three_views])
    with pytest.raises(ValueError, match="3 views but the calibration has 2 cameras"):
        pipeline.process(None)


def _settings_with(**values):
    import copy
    from rtcosmik.config_loader import settings
    configured = copy.copy(settings)
    for name, value in values.items():
        setattr(configured, name, value)
    return configured


def test_an_unknown_fusion_setting_is_refused_before_the_front_end_loads(stub_solver,
                                                                         monkeypatch):
    import rtcosmik.front_end.estimator as module
    monkeypatch.setattr(module, "EstimatorFrontEnd",
                        lambda *a, **k: pytest.fail("front end built despite a bad setting"))
    with pytest.raises(ValueError, match="settings.fusion is 'mode'"):
        FramePipeline(_settings_with(fusion="mode"), _calibration())


def test_a_broken_filter_setting_is_refused_before_the_front_end_loads(stub_solver,
                                                                       monkeypatch):
    import rtcosmik.front_end.estimator as module
    monkeypatch.setattr(module, "EstimatorFrontEnd",
                        lambda *a, **k: pytest.fail("front end built despite a bad setting"))
    broken = _settings_with(filter_type="one_euro", one_euro_min_cutoff=0.0)
    with pytest.raises(ValueError, match="One-Euro min_cutoff"):
        FramePipeline(broken, _calibration())


def test_the_configured_fusion_rule_is_used(stub_solver):
    # Three views of one body, the third 0.3 m off: median and mean disagree.
    projections = np.stack([np.hstack([np.eye(3), np.zeros((3, 1))])] * 3)
    calibration = Calibration(intrinsics=None, projections=projections,
                              world_R=np.eye(3), world_T=np.zeros(3))
    pose = np.random.default_rng(1).normal(size=(J, 3))
    views = Views([None] * 3, [pose, pose + 0.01, pose + 0.3], None, [0, 1, 2])

    fused = {}
    for rule in ("median", "mean"):
        pipeline = FramePipeline(_settings_with(fusion=rule), calibration,
                                 front_end=RecordedFrontEnd([views]))
        fused[rule] = pipeline.process(None).fused
        np.testing.assert_array_equal(fused[rule], Fusion(calibration, J, rule)(views).points)
    assert np.abs(fused["median"] - fused["mean"]).min() > 0.05


def test_default_front_end_uses_the_given_image_size(monkeypatch):
    """A caller's images may be of another size than the settings'."""
    import rtcosmik.front_end.nlf.estimator as nlf
    from rtcosmik.config_loader import settings
    from rtcosmik.front_end.estimator import EstimatorFrontEnd
    built = {}
    monkeypatch.setattr(nlf, "NLFEstimator", lambda **kwargs: built.update(kwargs))
    monkeypatch.setattr("rtcosmik.model_weights.detector_engine", lambda settings, cameras: "detector.engine")

    def intrinsics(width, height):
        return [np.array([[width, 0, width / 2], [0, width, height / 2], [0, 0, 1]])] * C

    EstimatorFrontEnd(settings, intrinsics(640, 480), image_size=(640, 480))
    assert built["image_size"] == (640, 480)
    EstimatorFrontEnd(settings, intrinsics(settings.width, settings.height))
    assert built["image_size"] == (settings.width, settings.height)


def test_the_default_front_end_passes_the_held_views_on(monkeypatch):
    import rtcosmik.front_end.estimator as front_end
    import rtcosmik.front_end.nlf.estimator as nlf
    from rtcosmik.config_loader import settings

    class StubEstimator:
        held_views = (1,)

        def __init__(self, **kwargs):
            pass

        def estimate_from_frames(self, frames):
            return {}, {}, None, None

    passed = {}
    monkeypatch.setattr(nlf, "NLFEstimator", StubEstimator)
    monkeypatch.setattr("rtcosmik.model_weights.detector_engine", lambda settings, cameras: "detector.engine")
    monkeypatch.setattr(front_end, "extract_views",
                        lambda out, cameras, held=(): passed.update(held=held))
    matrix = np.array([[900, 0, settings.width / 2], [0, 900, settings.height / 2], [0, 0, 1]])
    front_end.EstimatorFrontEnd(settings, [matrix] * C)(None)
    assert passed["held"] == (1,)



# ---- A change of person: a warning, and recalibrating on request ----

FS = 40                                       # settings.fs
CHANGED = "the tracked person may have changed"


def _person(scale=1.0, noise=0.0, rng=None):
    """Views of one person: _seen()'s landmarks scaled about the origin (another
    build), each moved at random by ``noise`` metres (NLF's jitter)."""
    pose = _seen().poses3d[0] * scale
    if noise:
        pose = pose + rng.normal(scale=noise, size=pose.shape).astype(np.float32)
    return Views([np.zeros((J, 2), np.float32)] * C, [pose] * C, None, list(range(C)))


def _run(pipeline, frames, caplog):
    """Process ``frames`` frames; returns the frame index of each warning of a change."""
    warned = []
    with caplog.at_level(logging.WARNING, logger="rtcosmik.pipeline.frame_pipeline"):
        for frame in range(frames):
            before = len(caplog.records)
            pipeline.process(None)
            warned += [frame for record in caplog.records[before:]
                       if CHANGED in record.getMessage()]
    return warned


def test_one_person_is_not_taken_for_another(stub_solver, caplog):
    rng = np.random.default_rng(1)
    pipeline = _pipeline([_person(noise=0.01, rng=rng) for _ in range(60 * FS)])

    assert _run(pipeline, 60 * FS, caplog) == []


@pytest.mark.parametrize("scale, word", [(1.1, "larger"), (0.9, "smaller")])
def test_a_person_of_another_build_is_warned_about_every_30_s(stub_solver, caplog, scale, word):
    first = 1 + 7 * FS              # calibration, then the 2 s reference and a full 5 s window
    pipeline = _pipeline([_person()] * first + [_person(scale=scale)] * (60 * FS))

    warned = _run(pipeline, first + 60 * FS, caplog)

    # Once more than half of the 5 s window is the new person, then 30 s later.
    assert len(warned) == 2
    assert 2.5 * FS <= warned[0] - first <= 3 * FS
    assert warned[1] - warned[0] == 30 * FS
    # The first as the median passes 6%, the window still holding the
    # filter's transition; the second once it holds only the new person.
    first, second = (r.getMessage() for r in caplog.records if CHANGED in r.getMessage())
    assert f"% {word} than calibrated" in first
    assert f"body proportions 10% {word} than calibrated" in second
    assert "'c' in a live session" in second


def _with_feet(person, *seen):
    """``person``'s views with NLF's uncertainties: 0.03, and 0.2 on the feet in
    the cameras whose ``seen`` is False, where something hides them."""
    from rtcosmik.config_loader import settings
    sigma = np.full((C, J), 0.03, np.float32)
    feet = [i for i, name in enumerate(settings.marker_names) if name[1:] in ("HEE", "TOE")]
    for camera, visible in enumerate(seen):
        if not visible:
            sigma[camera, feet] = 0.2
    return person._replace(uncertainties=sigma)


def test_proportions_are_not_compared_while_the_feet_are_hidden(stub_solver, caplog):
    """The estimator makes a person whose legs a table hides smaller than they are."""
    start = [_with_feet(_person(), True, True)] * (10 * FS)
    behind = [_with_feet(_person(scale=0.9), False, False)] * (60 * FS)

    assert _run(_pipeline(start + behind), 70 * FS, caplog) == []


def test_feet_one_camera_sees_are_enough_to_compare(stub_solver, caplog):
    start = [_with_feet(_person(), True, False)] * (10 * FS)
    other = [_with_feet(_person(scale=0.9), False, True)] * (10 * FS)

    assert len(_run(_pipeline(start + other), 20 * FS, caplog)) == 1


def test_the_calibrated_proportions_wait_for_the_feet(stub_solver, caplog):
    """Calibrated behind a table: the reference is taken once the feet show."""
    behind = [_with_feet(_person(scale=0.9), False, False)] * (10 * FS)
    clear = [_with_feet(_person(), True, True)] * (20 * FS)

    assert _run(_pipeline(behind + clear), 30 * FS, caplog) == []


@pytest.mark.parametrize("lost, warned", [(3 * FS - 1, False), (3 * FS, True)])
def test_a_person_seen_again_after_3_s_with_nobody_tracked_is_warned_about(
        stub_solver, caplog, lost, warned):
    pipeline = _pipeline([_person()] * FS + [_unseen()] * lost + [_person()] * 2)

    assert bool(_run(pipeline, FS + lost + 2, caplog)) == warned
    if warned:
        assert any("nobody tracked for 3.0 s" in r.getMessage() for r in caplog.records)



def test_the_warning_of_a_change_holds_until_the_next_calibration(stub_solver):
    """For a consumer without the log, such as the recordings' person_changed
    column and the ROS 2 bridge's status: from the frame that warned, LOST
    frames included, until a recalibration calibrates the new person."""
    pipeline = _pipeline([_person()] * FS + [_unseen()] * (3 * FS) + [_person()] * 3
                         + [_unseen()] * 2 + [_person()] * 3)

    changed = [pipeline.process(None).person_changed for _ in range(4 * FS + 3)]
    assert changed[:4 * FS] == [None] * (4 * FS)
    assert changed[4 * FS:] == ["nobody tracked for 3.0 s"] * 3
    later = [pipeline.process(None) for _ in range(2)]
    assert [r.status for r in later] == [FrameStatus.LOST] * 2
    assert [r.person_changed for r in later] == ["nobody tracked for 3.0 s"] * 2

    pipeline.recalibrate()
    after = [pipeline.process(None) for _ in range(3)]
    assert after[0].status is FrameStatus.CALIBRATING
    assert [r.person_changed for r in after] == [None] * 3

def test_nobody_in_view_before_the_first_calibration_is_no_change(stub_solver, caplog):
    pipeline = _pipeline([_unseen()] * (5 * FS) + [_person()] * 2)

    assert _run(pipeline, 5 * FS + 2, caplog) == []


def test_recalibrate_calibrates_the_next_fused_frame_anew(stub_solver, caplog):
    new = [_unseen()] + [_person(scale=1.1)] * (40 * FS)
    pipeline = _pipeline([_person()] * 3 + new)
    statuses = [pipeline.process(None).status for _ in range(3)]

    pipeline.recalibrate()
    statuses.append(pipeline.process(None).status)
    statuses.append(pipeline.process(None).status)
    warned = _run(pipeline, len(new) - 2, caplog)

    assert statuses == [FrameStatus.CALIBRATING, FrameStatus.TRACKING, FrameStatus.TRACKING,
                        FrameStatus.LOST, FrameStatus.CALIBRATING]
    assert stub_solver[0].calls.count("calibrate") == 2
    # The new person is the reference now: not taken for another.
    assert warned == []


def test_recalibrating_does_not_filter_the_previous_person_in(stub_solver):
    pipeline = _pipeline([_person()] * FS + [_unseen()] + [_person(scale=1.1)])
    for _ in range(FS + 1):
        pipeline.process(None)

    pipeline.recalibrate()
    calibrated = pipeline.process(None)

    np.testing.assert_allclose(calibrated.markers, _person(scale=1.1).poses3d[0], atol=1e-6)


# ---- A bad calibration: the model goes on missing the landmarks ----

MISFIT = "the model misses the landmarks"


def _misfits(caplog):
    return [r.getMessage() for r in caplog.records if MISFIT in r.getMessage()]


def test_a_model_that_misses_the_landmarks_is_warned_about(stub_solver, monkeypatch, caplog):
    """Calibrated on a frame with a wrist 27 cm off, a model missed its landmarks
    by 66 mm for a whole recording, an arm stuck, and nothing said so."""
    monkeypatch.setattr(StubSolver, "residual", 0.066)
    pipeline = _pipeline([_person()] * (40 * FS))
    with caplog.at_level(logging.WARNING, logger="rtcosmik.pipeline.frame_pipeline"):
        why = [pipeline.process(None).person_changed for _ in range(40 * FS)]

    # After a second of tracked frames, then 30 s later.
    assert why[:FS] == [None] * FS
    assert set(why[FS:]) == {"the model misses the landmarks by 66 mm"}
    assert len(_misfits(caplog)) == 2
    assert "66 mm" in _misfits(caplog)[0] and "'c' in a live session" in _misfits(caplog)[0]


def test_a_model_that_fits_or_misses_for_a_moment_is_not(stub_solver, monkeypatch, caplog):
    pipeline = _pipeline([_person()] * (10 * FS))
    with caplog.at_level(logging.WARNING, logger="rtcosmik.pipeline.frame_pipeline"):
        for frame in range(10 * FS):                # 34 mm: the worst of the good calibrations
            monkeypatch.setattr(StubSolver, "residual", 0.2 if frame % (2 * FS) < FS // 3 else 0.034)
            assert pipeline.process(None).person_changed is None

    assert _misfits(caplog) == []


def test_recalibrating_clears_the_misfit(stub_solver, monkeypatch, caplog):
    monkeypatch.setattr(StubSolver, "residual", 0.066)
    pipeline = _pipeline([_person()] * (6 * FS))
    assert [pipeline.process(None).person_changed for _ in range(2 * FS)][-1]

    pipeline.recalibrate()
    monkeypatch.setattr(StubSolver, "residual", 0.015)

    assert [pipeline.process(None).person_changed for _ in range(4 * FS)] == [None] * (4 * FS)


# ---- The person's collision body: their surface sampled after
# ---- calibration, then the body fitted to it ----

class SurfaceFrontEnd(RecordedFrontEnd):
    """Recorded views, and the collision body's surface points in every view on
    demand, as many as the fit has owners for (surface_points)."""

    def __init__(self, views):
        super().__init__(views)
        self.surface_calls = 0

    def surface(self):
        from rtcosmik.human_model.collision_body import surface_points
        self.surface_calls += 1
        count = len(surface_points()[0])
        pose = np.random.default_rng(1).normal(size=(count, 3)).astype(np.float32)
        return Views([np.zeros((count, 2), np.float32)] * C, [pose] * C, None, list(range(C)))


@pytest.fixture
def fake_fit(monkeypatch):
    """Replace the fit; yields how many samples each fit was given."""
    import rtcosmik.pipeline.frame_pipeline as module
    fits = []

    def fit(model, samples, owner):
        assert all(points.shape == (len(owner), 3) for _, points in samples)
        fits.append(len(samples))
        return types.SimpleNamespace(capsules=(), fit=len(fits))

    monkeypatch.setattr(module, "fit_collision_body", fit)
    return fits


def _body_pipeline(views):
    from rtcosmik.config_loader import settings
    front_end = SurfaceFrontEnd(views)
    return FramePipeline(settings, _calibration(), front_end=front_end, collision_body=True), front_end


def test_the_collision_body_is_fitted_on_20_samples_after_calibration(stub_solver, fake_fit):
    pipeline, front_end = _body_pipeline([_seen()] * 100)

    bodies = [pipeline.process(None).collision_body for _ in range(100)]

    # Calibrated on frame 0; sampled on frames 0, 4, ..., 76; fitted on the
    # 20th, and the body is on every frame from there.
    assert [i for i, body in enumerate(bodies) if body is not None] == list(range(76, 100))
    assert all(body is bodies[76] for body in bodies[76:])
    assert fake_fit == [20] and front_end.surface_calls == 20
    assert pipeline.collision_body is bodies[76]


def test_lost_frames_are_not_sampled(stub_solver, fake_fit):
    pipeline, front_end = _body_pipeline([_seen()] * 10 + [_unseen()] * 8 + [_seen()] * 100)

    bodies = [pipeline.process(None).collision_body for _ in range(118)]

    # Frames 12 and 16 were lost: two more samples, on 80 and 84.
    assert [i for i, body in enumerate(bodies) if body is not None][0] == 84
    assert front_end.surface_calls == 20


def test_a_recalibration_fits_the_body_again(stub_solver, fake_fit):
    pipeline, _ = _body_pipeline([_seen()] * 200)
    for _ in range(80):
        pipeline.process(None)
    assert pipeline.collision_body.fit == 1

    pipeline.recalibrate()
    assert pipeline.collision_body is None
    bodies = [pipeline.process(None).collision_body for _ in range(80)]

    # Calibrated anew on frame 80, from which the previous person's body is
    # gone; the new one fitted on frame 156.
    assert [80 + i for i, body in enumerate(bodies) if body is not None] == list(range(156, 160))
    assert bodies[-1].fit == 2 and fake_fit == [20, 20]


def test_a_calibration_frame_carries_the_calibrated_model(stub_solver):
    pipeline = _pipeline([_seen()] * 3)
    solver = StubSolver.instances[-1]
    solver.model, solver.data, solver.visual_model, solver.collision_model = (
        object(), object(), object(), object())
    solver.hand_model, solver.hand_visual_model = object(), object()     # with hands
    results = [pipeline.process(None) for _ in range(2)]
    pipeline.recalibrate()
    again = pipeline.process(None)

    for calibrated in (results[0], again):
        assert calibrated.status is FrameStatus.CALIBRATING
        assert calibrated.calibrated_model == CalibratedModel(
            solver.model, solver.data, solver.visual_model, solver.collision_model,
            solver.hand_model, solver.hand_visual_model)
    assert results[1].calibrated_model is None


def test_a_front_end_that_does_not_locate_the_surface_is_refused(stub_solver):
    from rtcosmik.config_loader import settings
    with pytest.raises(ValueError, match="surface"):
        FramePipeline(settings, _calibration(), front_end=RecordedFrontEnd([]), collision_body=True)


# ---- The posture REBA ----

def test_a_posture_reba_follows_each_neutral_posture(stub_solver):
    """No REBA on the neutral frames from each calibration, nor on LOST ones."""
    from rtcosmik.ergonomics.reba import NEUTRAL_SECONDS
    neutral = round(NEUTRAL_SECONDS * FS)
    pipeline = _pipeline([_seen()] * (neutral + 2) + [_unseen()] + [_seen()] * (neutral + 1))
    first = [pipeline.process(None) for _ in range(neutral + 3)]
    pipeline.recalibrate()
    again = [pipeline.process(None) for _ in range(neutral + 1)]

    assert [r.reba is None for r in first] == [True] * neutral + [False, False, True]
    assert set(first[neutral].reba) == {"neck", "trunk", "legs", "upper_arm", "lower_arm",
                                        "wrist", "score_a", "score_b", "reba", "risk"}
    assert again[0].status is FrameStatus.CALIBRATING
    assert [r.reba is None for r in again] == [True] * neutral + [False]


# The hands (rtcosmik.hands): estimated after the fusion, from the views it used.

class StubHands:
    """Stands in for the hand stream: records what it is given; the hands of
    its n-th call, unseen, say n in ``views``."""

    def __init__(self):
        self.calls = []

    def __call__(self, frames, views, fused_points, offline=(), advance=1, worn=None, locate=None):
        self.calls.append({"frames": frames, "views": views, "fused": fused_points,
                           "offline": offline, "worn": worn, "locate": locate})
        return Hands(np.full((42, 3), np.nan), np.array([len(self.calls), 0]), np.full(2, np.nan))


def test_the_hands_are_estimated_in_the_views_the_person_was_fused_from(stub_solver):
    from rtcosmik.config_loader import settings
    hands = StubHands()
    views = [_seen(), _unseen(), _seen_by_one(), _seen_without(5)]
    pipeline = FramePipeline(settings, _calibration(), front_end=RecordedFrontEnd(views),
                             hands=hands)
    images = [_image(), _image()]

    worn, locate = object(), object()
    results = [pipeline.process(images, worn=worn, locate=locate) for _ in views]

    # Not when nobody was seen; on a LOST frame that saw the person, yes.
    assert [None if r.hands is None else r.hands.views[0] for r in results] == [1, None, 2, 3]
    assert [c["offline"] for c in hands.calls] == [(), (1,), ()]
    assert all(c["worn"] is worn and c["locate"] is locate for c in hands.calls)
    assert hands.calls[0]["frames"] == images and hands.calls[1]["views"] is views[2]
    np.testing.assert_array_equal(hands.calls[2]["fused"], results[3].fused)
    assert ["hands" in r.timings_ms for r in results] == [True, False, True, True]


class HandsOnTheWrist:
    """A right hand on the body's fused wrist, its joints a fixed shape around
    it; unseen on the calls in ``unseen`` (counted from 1). No left hand."""
    SHAPE = np.arange(21 * 3, dtype=float).reshape(21, 3) * 1e-3

    def __init__(self, marker_names, unseen=()):
        self._wrist = [list(marker_names).index(name) for name in ("RWRI", "RMWRI")]
        self._unseen, self._calls = set(unseen), 0

    def __call__(self, frames, views, fused_points, offline=(), advance=1, worn=None,
                 locate=None):
        self._calls += 1
        points = np.full((42, 3), np.nan)
        if self._calls not in self._unseen:
            points[:21] = fused_points[self._wrist].mean(axis=0) + self.SHAPE
        return Hands(points, np.array([2, 0]), np.array([0.5, np.nan]),
                     touches=(Touch(0, 0.1 * self._calls), NO_TOUCH))


def test_the_hands_move_in_step_with_the_body(stub_solver):
    # The body's landmarks are low-passed: hands that were not would lead it.
    from rtcosmik.config_loader import settings
    offsets = [0.0, 0.05, 0.2, 0.45, 0.8, 1.2, 1.6, 2.0]           # speeding up
    hands = HandsOnTheWrist(settings.marker_names, unseen={4})     # back on frame 5
    pipeline = FramePipeline(settings, _calibration(), hands=hands,
                             front_end=RecordedFrontEnd([_seen_at(o) for o in offsets]))
    wrist = [settings.marker_names.index(name) for name in ("RWRI", "RMWRI")]

    results = [pipeline.process(None) for _ in offsets]

    for frame, result in enumerate(results, start=1):
        right, left = result.hands.points[:21], result.hands.points[21:]
        assert np.isnan(left).all()
        if frame == 4:
            assert np.isnan(right).all()
        else:
            np.testing.assert_allclose(right, result.markers[wrist].mean(axis=0) + HandsOnTheWrist.SHAPE,
                                       rtol=0, atol=1e-9, err_msg=f"frame {frame}")
    # The body's filter lags the moving person: on it is not on the fused wrist
    # (5 cm here with the default One-Euro filter, 10 cm and more with the Butterworth).
    assert np.abs(results[-1].markers - results[-1].fused).max() > 0.02


def test_a_loop_that_processes_one_camera_frame_in_three_lags_no_more(stub_solver):
    # Live, the loop falls behind the cameras: stepping once per processed
    # frame, the landmark filter lagged 2.4x longer at 16.4 Hz.
    from rtcosmik.config_loader import settings
    offsets = np.arange(30) / FS                                    # 1 m/s
    every = FramePipeline(settings, _calibration(), hands=HandsOnTheWrist(settings.marker_names),
                          front_end=RecordedFrontEnd([_seen_at(o) for o in offsets]))
    thirds = FramePipeline(settings, _calibration(), hands=HandsOnTheWrist(settings.marker_names),
                           front_end=RecordedFrontEnd([_seen_at(o) for o in offsets[::3]]))
    wrist = [settings.marker_names.index(name) for name in ("RWRI", "RMWRI")]

    expected = [every.process(None) for _ in offsets][::3]
    results = [thirds.process(None, advance=1 if k == 0 else 3) for k in range(len(expected))]

    for frame, (result, reference) in enumerate(zip(results, expected)):
        np.testing.assert_allclose(result.markers, reference.markers, rtol=0, atol=1e-6,
                                   err_msg=f"frame {frame}")
        np.testing.assert_allclose(result.hands.points[:21],
                                   result.markers[wrist].mean(axis=0) + HandsOnTheWrist.SHAPE,
                                   rtol=0, atol=1e-9, err_msg=f"frame {frame}")


class HandsBesideTheBody(HandsOnTheWrist):
    """Hands that ask the body to move by SHIFT, itself moved there."""
    SHIFT = np.array([0.05, -0.02, 0.1])

    def __init__(self, marker_names):
        super().__init__(marker_names)
        self.advances = []

    def __call__(self, frames, views, fused_points, offline=(), advance=1, worn=None,
                 locate=None):
        self.advances.append(advance)
        shift = np.tile(self.SHIFT, (len(fused_points), 1))
        return super().__call__(frames, views, fused_points + shift)._replace(shift=shift)


def test_the_body_is_moved_onto_the_hands_before_anything_reads_it(stub_solver):
    from rtcosmik.config_loader import settings
    offsets = [0.0, 0.05, 0.2]
    hands = HandsBesideTheBody(settings.marker_names)
    moved = FramePipeline(settings, _calibration(), hands=hands,
                          front_end=RecordedFrontEnd([_seen_at(o) for o in offsets]))
    apart = FramePipeline(settings, _calibration(), hands=HandsOnTheWrist(settings.marker_names),
                          front_end=RecordedFrontEnd([_seen_at(o) for o in offsets]))

    for advance in (1, 2, 1):
        result, reference = moved.process(None, advance), apart.process(None, advance)
        for name in ("fused", "markers"):
            np.testing.assert_allclose(getattr(result, name), getattr(reference, name) + hands.SHIFT,
                                       rtol=0, atol=1e-6)
        np.testing.assert_allclose(result.hands.points[:21], reference.hands.points[:21] + hands.SHIFT,
                                   rtol=0, atol=1e-6)
    assert hands.advances == [1, 2, 1]
    assert stub_solver[0].advances == [2, 1]             # after the calibration


def test_the_hands_are_told_how_long_nobody_was_seen(stub_solver):
    # What they remember fades with time (the body's shift, a hand's shape): the
    # frames nobody was seen in, or no camera gave an image for, count too.
    from rtcosmik.config_loader import settings
    hands = HandsBesideTheBody(settings.marker_names)
    pipeline = FramePipeline(settings, _calibration(), hands=hands, front_end=RecordedFrontEnd(
        [_seen(), _unseen(), _unseen(), _seen(), _seen()]))

    for frames, advance in ((None, 1), (None, 1), (None, 3), ([None] * C, 2), (None, 1), (None, 1)):
        pipeline.process(frames, advance)
    assert hands.advances == [1, 7, 1]


def test_the_surface_sampled_moves_with_the_body(stub_solver, monkeypatch):
    from rtcosmik.config_loader import settings
    import rtcosmik.pipeline.frame_pipeline as module
    given = []
    monkeypatch.setattr(module, "fit_collision_body", lambda model, samples, owner: (
        given.append(samples), types.SimpleNamespace(capsules=()))[1])
    for hands in (HandsOnTheWrist, HandsBesideTheBody):
        pipeline = FramePipeline(settings, _calibration(), front_end=SurfaceFrontEnd([_seen()] * 80),
                                 collision_body=True, hands=hands(settings.marker_names))
        for _ in range(80):
            pipeline.process(None)

    (reference, moved) = given
    for (_, still), (_, points) in zip(reference, moved):
        np.testing.assert_allclose(points, still + HandsBesideTheBody.SHIFT, rtol=0, atol=1e-6)


def test_without_a_hand_stream_there_are_no_hands(stub_solver):
    pipeline = _pipeline([_seen()], _settings_with(hand_estimator=None))
    result = pipeline.process(None)
    assert result.hands is None and "hands" not in result.timings_ms


def test_fah_hands_without_fah_are_refused_before_the_front_end_loads(stub_solver, monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "fah", None)       # not installed
    import rtcosmik.front_end.estimator as estimator
    monkeypatch.setattr(estimator, "EstimatorFrontEnd", lambda *a, **k: pytest.fail("loaded"))
    with pytest.raises(RuntimeError, match="hand_estimator = 'fah' needs FAH"):
        FramePipeline(_settings_with(hand_estimator="fah"), _calibration())


@pytest.mark.parametrize("subject, person", [((1.60, 55.0, "f"), (1.60, "f")), (None, None),
                                             ((None, None, None), None)])
def test_fahs_small_hands_are_given_the_size_of_the_persons_model(stub_solver, monkeypatch, subject, person):
    from rtcosmik.config_loader import settings
    from rtcosmik.human_model.hand_chain import hand_length
    import rtcosmik.hands.fah as fah
    K = np.array([[700.0, 0.0, 640.0], [0.0, 700.0, 360.0], [0.0, 0.0, 1.0]])
    joints = np.array([0.0, 0.0, 3.0]) + np.random.default_rng(1).normal(scale=0.01, size=(21, 3))
    pixels = joints[:, :2] / joints[:, 2:] * 700.0 + [640.0, 360.0]
    hand = {"is_right": True, "score": 0.9, "joints2d": pixels, "joints3d": joints,
            "bbox": np.concatenate([pixels.min(axis=0), pixels.max(axis=0)])}
    monkeypatch.setattr(fah, "FAHEstimator", lambda *a, **k: lambda image, K, arms: [hand])
    body = _seen()
    body = body._replace(keypoints=[np.tile(pixels[0], (J, 1))] * C,
                         poses3d=[pose + [0.0, 0.0, 3.0] for pose in body.poses3d])
    pipeline = FramePipeline(_settings_with(hand_estimator="fah"),
                             dataclasses.replace(_calibration(), intrinsics=[K] * C), subject=subject,
                             front_end=RecordedFrontEnd([body]))

    # _calibration's cameras are all at one place: only one sees the hand.
    points = pipeline.process([np.full((2, 2, 3), 9, np.uint8)] + [None] * (C - 1)).hands.points
    drawn = points[:21] if np.isfinite(points[:21]).all() else points[21:]

    height, gender = person or (settings.human_height, settings.human_gender)
    assert np.linalg.norm(np.diff(drawn[[0, 9, 10, 11, 12]], axis=0), axis=1).sum() == pytest.approx(
        hand_length(height, gender))


def test_the_ik_fits_the_hands_it_is_given(stub_solver):
    # With the body's landmarks, by name, NaN for a hand not seen; the angles
    # of its fingers come back NaN.
    import copy
    from rtcosmik.config_loader import settings
    from rtcosmik.hands.stream import HAND_MARKERS
    pipeline = FramePipeline(settings, _calibration(),
                             hands=HandsOnTheWrist(settings.marker_names, unseen={3}),
                             front_end=RecordedFrontEnd([_seen()] * 3))

    results = [pipeline.process(None) for _ in range(3)]

    solver = stub_solver[0]
    assert solver.hands is True and solver.calls == ["calibrate", "step", "step"]
    for given, result in zip(solver.frames, results):
        np.testing.assert_array_equal([given[name] for name in HAND_MARKERS], result.hands.points)
        np.testing.assert_array_equal([given[name] for name in settings.marker_names], result.markers)
    assert solver.touches == [(Touch(0, 0.1 * call), NO_TOUCH) for call in (2, 3)]
    for result in results[:2]:                           # the right hand seen, never the left
        np.testing.assert_array_equal(result.fingers[:20], np.arange(20.0))
        assert np.isnan(result.fingers[20:]).all()
    assert np.isnan(results[2].fingers).all()

    without = copy.copy(settings)
    without.hand_estimator = None
    result = _pipeline([_seen()], without).process(None)
    assert stub_solver[1].hands is False and result.fingers is None
