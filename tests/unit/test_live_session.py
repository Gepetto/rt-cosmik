"""A live session: what its pipeline, its recorder and its caller get of the cameras' frames."""
from types import SimpleNamespace

import numpy as np
import pytest

from rtcosmik.calibration import Calibration
from rtcosmik.camera.camera import FrameSet
from rtcosmik.pipeline import live_session as live
from rtcosmik.pipeline.frame_pipeline import FrameResult, FrameStatus

K = np.array([[60.0, 0.0, 32.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]])
MARKERS = np.ones((2, 3))
VIEW = SimpleNamespace(by="scene")


@pytest.fixture
def make_session(monkeypatch):
    """A session whose rig reads ``frame_sets`` (None: no new one yet), then stops;
    ``got``: what its parts were given."""
    def make(frame_sets, worn_camera=None, results=None, given=None, **settings):
        got = SimpleNamespace(process=[], watched=[], recorded=[], enabled=[], recalibrated=[],
                              released=0, closed=[])
        settings = SimpleNamespace(fs=40, height=48, width=64, worn_camera=worn_camera,
                                   SAVE_VID=False, SAVE_DIR="output/test", **settings)

        class Rig:
            frame_shape = (48, 64, 3)

            def __init__(self, settings, cameras, cam_params, **given):
                got.cameras, got.rig = list(cameras), given
                self.left = list(frame_sets)

            def stopping(self):
                return not self.left

            def read(self):
                return self.left.pop(0)

            def release(self):
                got.released += 1

            def replay_ended(self):
                return not self.left

            def run(self, work, keys):
                got.keys = keys
                work()
                return 0

        class Pipeline:
            solver = SimpleNamespace(fingers=np.zeros(3))

            def __init__(self, settings, calibration, **given):
                got.pipeline = given

            def process(self, frames, advance):
                got.process.append((frames, advance))
                return results.pop(0) if results else FrameResult(FrameStatus.LOST)

            def recalibrate(self):
                got.recalibrated.append(len(got.process))

        class Worn:
            marker = "marker"

            def __init__(self, calibration, camera_matrix, dist_coeffs, fs, shape, logger):
                got.tracker = (calibration, camera_matrix, dist_coeffs, fs, shape)

            def process(self, pipeline, images, worn_image, advance):
                got.watched.append(worn_image)
                return pipeline.process(images, advance), VIEW

            def close(self):
                got.closed.append("worn")

        class Recorder:
            def __init__(self, settings, num_cameras, logger):
                got.columns = num_cameras

            def start(self):
                return self

            def set_enabled(self, on):
                got.enabled.append(on)

            def record(self, counters, stamps, result):
                got.recorded.append((list(counters), list(stamps)))

            def close(self):
                got.closed.append("recorder")

        def load(cam_params, cameras):
            n = len(cameras)
            return Calibration([K] * n, np.zeros((n, 3, 4)), np.eye(3), np.zeros(3),
                               cameras=tuple(cameras))

        monkeypatch.setattr(live, "CameraRig", Rig)
        monkeypatch.setattr(live, "FramePipeline", Pipeline)
        monkeypatch.setattr(live, "WornProcess", Worn)
        monkeypatch.setattr(live, "Recorder", Recorder)
        monkeypatch.setattr(live, "worn_calibration", lambda cam_params, camera: (K, None))
        monkeypatch.setattr(live.Calibration, "load", load)
        return live.LiveSession(settings, "calibration", [0, 2], **given or {}), got
    return make


def frame_set(first=1, advance=1, cameras=2):
    return FrameSet([f"image {i}" for i in range(cameras)], [100.0 + i for i in range(cameras)],
                    [first + i for i in range(cameras)], advance)


def test_every_frame_is_processed_recorded_and_shown(make_session):
    results = [FrameResult(FrameStatus.CALIBRATING, markers=MARKERS), FrameResult(FrameStatus.LOST),
               FrameResult(FrameStatus.TRACKING, markers=MARKERS, timings_ms=dict(
                   pose=1.0, reconstruct=1.0, ik=1.0))]
    session, got = make_session([frame_set(1, None), None, frame_set(5, 4), frame_set(6)],
                                results=list(results))
    shown = []

    assert session.run(shown.append, keys={"q": "stop"}) == 0

    assert got.cameras == [0, 2] and got.keys == {"q": "stop"}
    assert got.process == [(["image 0", "image 1"], 1), (["image 0", "image 1"], 4),
                           (["image 0", "image 1"], 1)]
    assert got.columns == 2
    assert got.recorded == [([1, 2], [100.0, 101.0]), ([5, 6], [100.0, 101.0]),
                            ([6, 7], [100.0, 101.0])]
    assert [frame.result.status for frame in shown] == [result.status for result in results]
    assert shown[0].images == ["image 0", "image 1"] and shown[0].captured == 100.0
    assert shown[0].worn is None and shown[0].marker is None and not got.watched
    assert shown[0].stamps == [100.0, 101.0]
    # The pipeline goes on writing into its own arrays: the caller keeps the frame's.
    assert shown[0].result.markers is not MARKERS
    assert shown[0].fingers.tolist() == [0.0] * 3 and shown[0].fingers is not shown[1].fingers
    assert session.replay_ended()
    assert got.released == 1                        # a replay goes on once calibrated
    assert got.closed == ["recorder"]


def test_waiting_for_an_image_leaves_the_processor_to_the_page(make_session, monkeypatch):
    session, got = make_session([None, None, frame_set(1)])
    naps = []
    monkeypatch.setattr(live.time, "sleep", naps.append)
    session.run(lambda frame: None)
    assert len(naps) == 2 and 0 < max(naps) <= 1e-3 and len(got.process) == 1


def test_the_worn_camera_comes_last_and_the_rest_see_the_fixed_ones_only(make_session):
    session, got = make_session([frame_set(7, cameras=3)], worn_camera=4)
    shown = []

    session.run(shown.append)

    assert got.cameras == [0, 2, 4]
    assert got.process == [(["image 0", "image 1"], 1)] and got.watched == ["image 2"]
    assert got.tracker == (session.calibration, K, None, 40, (48, 64, 3))
    assert got.columns == 2 and got.recorded == [([7, 8], [100.0, 101.0])]
    assert shown[0].images == ["image 0", "image 1"] and shown[0].stamps == [100.0, 101.0]
    assert (shown[0].worn, shown[0].marker) == (VIEW, "marker")
    assert session.worn_matrix is K and "worn" in got.closed


def test_the_collision_body_is_fitted_when_asked_for(make_session):
    assert make_session([])[1].pipeline["collision_body"] is False
    assert make_session([], given={"collision_body": True})[1].pipeline["collision_body"] is True


def test_a_camera_is_not_both_worn_and_fixed(make_session):
    with pytest.raises(ValueError, match="camera 2 is both worn"):
        make_session([], worn_camera=2)


def test_recalibrating_and_recording_are_asked_while_it_runs(make_session):
    session, got = make_session([frame_set(1), frame_set(2), frame_set(3)])

    def show(frame):
        if len(got.process) == 1:
            session.recalibrate()
            session.record(True)

    session.run(show)
    assert got.recalibrated == [1]                  # before the next frame, once
    assert got.enabled == [True]


def test_the_frames_with_joint_angles_are_timed_seen_by_every_camera_or_not(make_session, caplog):
    caplog.set_level("INFO")
    timings = dict(pose=1.0, reconstruct=1.0, ik=1.0)
    statuses = (FrameStatus.CALIBRATING, FrameStatus.TRACKING, FrameStatus.DEGRADED, FrameStatus.LOST)
    session, _ = make_session([frame_set(i + 1) for i in range(4)],
                              results=[FrameResult(status, timings_ms=timings) for status in statuses])
    session.run(lambda frame: None)
    assert "[TIME] over 2 turns" in caplog.text


def test_the_log_says_what_a_frame_costs_and_what_is_kept(caplog):
    caplog.set_level("INFO")
    now = iter([0.0, 1.0, 2.0, 2.1]).__next__
    speed = live.SpeedReport(40, live.LOGGER, worn=True, clock=now)
    ms = dict(wait=1, pose=4, reconstruct=1, ik=3, record=0, display=0, loop=20)
    speed.add(None)                                 # the first: no frame before it
    speed.add(1, ms)
    speed.add(3, ms, worn_by="scene")
    speed.add(1, dict(ms, loop=30), worn_by="marker")
    speed.close()

    live_line, *summary = [record.getMessage() for record in caplog.records]
    assert live_line == ("[TIME]  50.0 turns/s | loop  20.0 ms (pose  4.0, ik  3.0) | kept  50% of "
                         "camera frames | 2 turns in 2.0s | worn camera located in 50% (by the "
                         "marker 0%)")
    assert summary[0] == "[TIME] over 3 turns (median / p95 / max, ms):"
    assert "[TIME]   -> 50.0 turns/s (cameras run at 40 fps)" in summary
    assert summary[-1].endswith("-> 60% of frames processed")
