"""An offline run: every frame processed, written and shown, and what describes the run."""
import csv
import json
import os
import signal
from types import SimpleNamespace

import numpy as np
import pytest

from rtcosmik.calibration import Calibration
from rtcosmik.config_loader import load_settings
from rtcosmik.pipeline import offline_run as offline
from rtcosmik.pipeline.frame_pipeline import FrameResult, FrameStatus

SUBJECT = (1.8, 70.0, "m")
ANGLES = 36 + 7
TIMINGS = dict(pose=1.0, reconstruct=1.0, ik=1.0)
CALIBRATING, TRACKING, LOST = FrameStatus.CALIBRATING, FrameStatus.TRACKING, FrameStatus.LOST


def calibrated_model():
    placement = SimpleNamespace(rotation=np.eye(3), translation=np.array([0.0, 0.1, 0.0]))
    return SimpleNamespace(model=SimpleNamespace(njoints=2, names=["universe", "root_joint"],
                                                 jointPlacements=[placement, placement]))


@pytest.fixture
def make_run(monkeypatch, tmp_path):
    """A run over one frame per status; ``got``: whether its videos were closed."""
    def make(statuses, during=None, hands=None, **given):
        settings = load_settings()
        settings.hand_estimator = hands
        got = SimpleNamespace(released=0, out=tmp_path / "out")
        markers = np.ones((len(settings.marker_names), 3))

        class Videos:
            def __init__(self, paths, size_wh):
                self.left = list(range(len(statuses)))

            def read(self):
                return [self.left.pop(0)] * 2 if self.left else None

            def release(self):
                got.released += 1

        class Pipeline:
            def __init__(self, *args, **kwargs):
                pass

            def process(self, frames):
                index = frames[0]
                if during is not None:
                    during(index)
                status = statuses[index]
                if status is LOST:
                    return FrameResult(LOST, consecutive_lost=1)
                markers[:] = index                      # the pipeline's own arrays, reused
                return FrameResult(status, markers=markers, q=np.zeros(ANGLES), timings_ms=TIMINGS,
                                   missing=np.zeros(len(markers), bool),
                                   calibrated_model=calibrated_model() if status is CALIBRATING else None)

        monkeypatch.setattr(offline, "OfflineVideoSource", Videos)
        monkeypatch.setattr(offline, "FramePipeline", Pipeline)
        calibration = Calibration([np.eye(3)] * 2, np.zeros((2, 3, 4)), np.eye(3), np.zeros(3),
                                  cameras=(0, 2))
        return offline.OfflineRun(settings, calibration, ["0.mp4", "2.mp4"], SUBJECT,
                                  **{"out_dir": got.out, **given}), got
    return make


def rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def nothing(index, result, images):
    pass


def test_every_frame_is_written_and_shown_lost_ones_too(make_run):
    run, got = make_run([CALIBRATING, LOST, TRACKING])
    shown = []
    assert run.run(lambda *frame: shown.append(frame)) == 0
    for name in ("markers.csv", "joint_angles.csv", "reba.csv"):
        written = rows(got.out / name)
        assert [row["status"] for row in written] == ["calibrating", "lost", "tracking"], name
    markers = rows(got.out / "markers.csv")
    assert list(markers[0])[0] == "Frame" and [row["Frame"] for row in markers] == ["1", "2", "3"]
    assert "Frame" in rows(got.out / "reba.csv")[0]
    assert "Frame" not in rows(got.out / "joint_angles.csv")[0]     # as the reference mocap's
    assert not any(column.startswith("time_") for column in markers[0])
    assert [index for index, _, _ in shown] == [0, 1, 2] and shown[2][2] == [2, 2]
    # Each frame is the caller's to keep: the next one is not written over it.
    assert (shown[0][1].markers == 0).all() and (shown[2][1].markers == 2).all()
    assert got.released == 1


def test_run_info_describes_the_run(make_run):
    run, got = make_run([LOST, CALIBRATING, TRACKING],
                        about={"participant": "2112", "task": "a task", "variant": "cam0_2"})
    run.run(nothing)
    info = json.loads((got.out / "run_info.json").read_text())
    assert (info["participant"], info["task"], info["variant"]) == ("2112", "a task", "cam0_2")
    assert (info["cameras"], info["videos"]) == ([0, 2], ["0.mp4", "2.mp4"])
    assert info["subject"] == {"height": 1.8, "weight": 70.0, "gender": "m"}
    assert (info["frames_read"], info["frames_written"], info["interrupted"]) == (3, 3, False)
    assert info["joint_names"] == ["universe", "root_joint"]


@pytest.mark.parametrize("hands, boxes", [(None, None), ("fah", "detector")])
def test_run_info_says_where_the_hands_were_looked_for(make_run, hands, boxes):
    run, got = make_run([CALIBRATING, TRACKING], hands=hands)
    run.run(nothing)
    info = json.loads((got.out / "run_info.json").read_text())
    assert (info["hand_boxes"], info["ik"]["hands"]) == (boxes, hands is not None)


def test_without_an_output_folder_nothing_is_written(make_run):
    run, got = make_run([CALIBRATING, TRACKING], out_dir=None)
    assert run.run(nothing) == 0
    assert not got.out.exists()


def test_ctrl_c_ends_the_run_once_the_frame_is_written(make_run):
    def interrupt(index):
        if index == 1:
            os.kill(os.getpid(), signal.SIGINT)
    before = signal.getsignal(signal.SIGINT)
    try:
        run, got = make_run([CALIBRATING, TRACKING, TRACKING], during=interrupt)
        assert run.run(nothing) == 130
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN    # a second one is ignored
    finally:
        signal.signal(signal.SIGINT, before)
    info = json.loads((got.out / "run_info.json").read_text())
    assert (info["frames_read"], info["frames_written"], info["interrupted"]) == (2, 2, True)
    assert len(rows(got.out / "markers.csv")) == 2


def test_the_frames_with_joint_angles_are_timed(make_run, caplog):
    caplog.set_level("INFO")
    run, _ = make_run([CALIBRATING, TRACKING, LOST, TRACKING])
    run.run(nothing)
    assert "[TIME] over 2 turns" in caplog.text
    assert "of frames processed" not in caplog.text         # offline, all of them are


def test_videos_no_image_can_be_read_from_are_a_failure(make_run, caplog):
    run, _ = make_run([])
    assert run.run(nothing) == 1
    assert "no image could be read" in caplog.text
