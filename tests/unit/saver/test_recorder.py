"""Recording control, now that it lives with the data rather than the viewer."""
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")))

from rtcosmik.pipeline.frame_pipeline import FrameResult, FrameStatus  # noqa: E402
from rtcosmik.saver.recorder import Recorder      # noqa: E402


def make_settings(directory, **over):
    base = dict(SAVE_CSV=True, SAVE_VID=False, SAVE_DIR=directory,
                record_hotkeys=False, record_on_start=False,
                marker_names=["RASI", "LASI"],
                joint_angles_names=["j0", "j1", "j2"])
    base.update(over)
    return SimpleNamespace(**base)


#: A frame's posture REBA, once the neutral posture is known.
REBA = {"neck": 1, "trunk": 2, "legs": 1, "upper_arm": 2, "lower_arm": 1, "wrist": 1,
        "score_a": 2, "score_b": 1, "reba": 2, "risk": "low"}


def frame(status=FrameStatus.TRACKING, reba=None):
    """One processed frame: RASI at (1, 2, 3), LASI at (4, 5, 6), or LOST."""
    if status is FrameStatus.LOST:
        return FrameResult(status, consecutive_lost=1)
    return FrameResult(status, markers=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
                       q=np.array([0.1, 0.2, 0.3]), valid_views=1, fused_views=(0,),
                       missing=np.zeros(2, bool), reba=reba)


def rows(path):
    """The CSV at ``path`` as dicts, one per row."""
    import csv
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


STAMPS = [1.0, 1.0]   # each camera's capture time, s


def test_records_nothing_until_enabled():
    with tempfile.TemporaryDirectory() as d:
        with Recorder(make_settings(d), num_cameras=2) as rec:
            assert rec.record([0, 0], STAMPS, frame()) is False
            assert rec.rows == 0


def test_toggling_starts_and_stops_recording():
    with tempfile.TemporaryDirectory() as d:
        with Recorder(make_settings(d), num_cameras=2) as rec:
            rec.set_enabled(True)
            assert rec.record([1, 1], STAMPS, frame()) is True
            rec.set_enabled(False)
            assert rec.record([2, 2], STAMPS, frame()) is False
            assert rec.rows == 1


def test_record_on_start_needs_no_toggle():
    """What a headless or scripted run wants: no keyboard involved."""
    with tempfile.TemporaryDirectory() as d:
        with Recorder(make_settings(d, record_on_start=True), num_cameras=2) as rec:
            assert rec.enabled
            assert rec.record([3, 3], STAMPS, frame()) is True


def test_shared_flag_follows_the_toggle():
    """The video writers are separate processes reading this flag."""
    flag = SimpleNamespace(value=False)
    with tempfile.TemporaryDirectory() as d:
        with Recorder(make_settings(d), num_cameras=1, saving_flag=flag) as rec:
            assert flag.value is False
            rec.set_enabled(True)
            assert flag.value is True
            rec.set_enabled(False)
            assert flag.value is False


def test_csv_carries_a_frame_counter_per_camera():
    with tempfile.TemporaryDirectory() as d:
        with Recorder(make_settings(d, record_on_start=True), num_cameras=3) as rec:
            rec.record([7, 8, 9], [1.5, 1.25, 1.75], frame())
        header = open(os.path.join(d, "markers.csv")).readline().strip()
        assert header.startswith("Frame_0,Frame_1,Frame_2,")
        row = open(os.path.join(d, "markers.csv")).readlines()[1].strip()
        assert row.startswith("7,8,9,")


def test_every_processed_frame_is_recorded_with_its_status_and_time():
    """Calibration and LOST frames too: a LOST row is NaN, but still placed in time."""
    with tempfile.TemporaryDirectory() as d:
        with Recorder(make_settings(d, record_on_start=True), num_cameras=2) as rec:
            for counter, status in enumerate((FrameStatus.CALIBRATING, FrameStatus.LOST,
                                              FrameStatus.TRACKING)):
                reba = REBA if status is FrameStatus.TRACKING else None
                rec.record([counter, counter], [10.0 + counter, 10.5 + counter],
                           frame(status, reba))
        for name in ("markers.csv", "joint_angles.csv", "reba.csv"):
            written = rows(os.path.join(d, name))
            assert [r["status"] for r in written] == ["calibrating", "lost", "tracking"]
            assert [(r["Frame_0"], r["time_0"], r["time_1"]) for r in written] == [
                ("0", "10.0", "10.5"), ("1", "11.0", "11.5"), ("2", "12.0", "12.5")]
            assert [r["view_0"] for r in written] == ["fresh", "none", "fresh"]
        markers, angles = (rows(os.path.join(d, n)) for n in ("markers.csv", "joint_angles.csv"))
        assert [r["RASI_x"] for r in markers] == ["1.0", "nan", "1.0"]
        assert [r["j2"] for r in angles] == ["0.3", "nan", "0.3"]
        assert markers[1]["missing"] == "RASI LASI"
        reba = rows(os.path.join(d, "reba.csv"))
        assert [(r["reba"], r["trunk"], r["risk"]) for r in reba] == [
            ("nan", "nan", ""), ("nan", "nan", ""), ("2", "2", "low")]


def test_with_hands_on_their_joints_and_status_are_recorded():
    from rtcosmik.hands.stream import Hands
    with tempfile.TemporaryDirectory() as d:
        settings = make_settings(d, record_on_start=True, hand_estimator="fah")
        with Recorder(settings, num_cameras=2) as rec:
            tracked = frame()
            tracked.hands = Hands(np.full((42, 3), 0.5), np.array([2, 1]),
                                  np.array([0.75, np.nan]))
            tracked.fingers = np.arange(40) * 0.25
            rec.record([3, 3], STAMPS, tracked)
            rec.record([4, 4], STAMPS, frame(FrameStatus.LOST))
        markers = rows(os.path.join(d, "markers.csv"))
        assert [(r["RASI_x"], r["RHAND_WRIST_x"], r["LPINKY4_z"]) for r in markers] == [
            ("1.0", "0.5", "0.5"), ("nan", "nan", "nan")]
        assert [(r["RHAND_views"], r["RHAND_err_px"], r["LHAND_views"]) for r in markers] == [
            ("2", "0.75", "1"), ("0", "nan", "0")]
        angles = rows(os.path.join(d, "joint_angles.csv"))
        assert angles[0]["LHAND_err_px"] == "nan"
        assert [(r["Right_Thumb_CMC_Flexion_Extension[rad]"], r["Left_Pinky_DIP_Flexion_Extension[rad]"])
                for r in angles] == [("0.0", "9.75"), ("nan", "nan")]


def test_no_csv_when_saving_is_off():
    with tempfile.TemporaryDirectory() as d:
        with Recorder(make_settings(d, SAVE_CSV=False, record_on_start=True),
                      num_cameras=1) as rec:
            assert rec.record([0], STAMPS, frame()) is False
        assert not os.path.exists(os.path.join(d, "markers.csv"))
