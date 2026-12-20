# From project root (rt-cosmik)
# PYTHONPATH=src:. python -m unittest discover tests/unit -v

import os
import sys 
# Add the src folder to sys.path so that viewer modules can be found.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))
import unittest
import os
import tempfile
from collections import OrderedDict
from rtcosmik.saver.csv_saver import CSVSaver

class TestCSVSaver(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.save_dir = self.temp_dir.name
        self.markers_header = ["Frame", "RPSI_study", "LASI_study", "RASI_study"]
        self.joint_angles_header = ["Frame", "FF_x", "FF_y", "FF_z"]

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_csv_headers(self):
        with CSVSaver(self.save_dir, self.markers_header, self.joint_angles_header) as saver:
            # Ensure files are created
            self.assertTrue(os.path.exists(saver.markers_path))
            self.assertTrue(os.path.exists(saver.joint_angles_path))

            # Expected headers based on the CSVSaver logic
            expected_markers_header = "Frame,RPSI_study_x,RPSI_study_y,RPSI_study_z,LASI_study_x,LASI_study_y,LASI_study_z,RASI_study_x,RASI_study_y,RASI_study_z"
            expected_joint_angles_header = "Frame,FF_x,FF_y,FF_z"

            with open(saver.markers_path, 'r') as f:
                header = f.readline().strip()
                self.assertEqual(header, expected_markers_header)

            with open(saver.joint_angles_path, 'r') as f:
                header = f.readline().strip()
                self.assertEqual(header, expected_joint_angles_header)

    def test_ordered_dict_requirement(self):
        saver = CSVSaver(self.save_dir, self.markers_header, self.joint_angles_header)
        with self.assertRaises(ValueError):
            saver.save_markers({"x": 1, "y": 2})  # Regular dict, not OrderedDict
        saver.close()

    def test_save_markers(self):
        saver = CSVSaver(self.save_dir, self.markers_header, self.joint_angles_header)
        markers_data = OrderedDict([("Frame", 1), ("RPSI_study_x", 0.1), ("RPSI_study_y", 0.2), ("RPSI_study_z", 0.3),
                                    ("LASI_study_x", 0.4), ("LASI_study_y", 0.5), ("LASI_study_z", 0.6),
                                    ("RASI_study_x", 0.7), ("RASI_study_y", 0.8), ("RASI_study_z", 0.9)])
        saver.save_markers(markers_data)
        saver.close()

        with open(saver.markers_path, 'r') as f:
            lines = f.readlines()
            self.assertEqual(len(lines), 2)  # Header + 1 data row
            self.assertEqual(lines[1].strip(), "1,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")

    def test_save_joint_angles(self):
        saver = CSVSaver(self.save_dir, self.markers_header, self.joint_angles_header)
        joint_angles_data = OrderedDict([("Frame", 1), ("FF_x", 0.1), ("FF_y", 0.2), ("FF_z", 0.3)])
        saver.save_joint_angles(joint_angles_data)
        saver.close()

        with open(saver.joint_angles_path, 'r') as f:
            lines = f.readlines()
            self.assertEqual(len(lines), 2)  # Header + 1 data row
            self.assertEqual(lines[1].strip(), "1,0.1,0.2,0.3")

    def test_file_closing(self):
        saver = CSVSaver(self.save_dir, self.markers_header, self.joint_angles_header)
        saver.close()

        self.assertTrue(saver.markers_file.closed)
        self.assertTrue(saver.joint_angles_file.closed)


# ---- The status columns that end every row of both files (docs/outputs.md) ----

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from rtcosmik.pipeline.frame_pipeline import FrameResult, FrameStatus  # noqa: E402
from rtcosmik.saver.csv_saver import REBA_COLUMNS, frame_rows, reba_row, status_header  # noqa: E402

MARKERS = ["RASI", "LASI", "LWRI"]
JOINTS = ["j0", "j1"]


def test_status_header_names_every_column():
    assert status_header(2) == [
        "status", "valid_views", "consecutive_lost", "restarted", "missing",
        "view_0", "view_1", "pose_ms", "yolo_ms", "nlf_ms", "reconstruct_ms", "ik_ms",
        "person_changed"]
    # Appended last, after the capture times too: existing columns keep their place.
    assert status_header(2, timestamps=True)[-3:] == ["time_0", "time_1", "person_changed"]


def test_person_changed_is_recorded_while_it_holds():
    nobody = FrameResult(FrameStatus.LOST)
    warned = FrameResult(FrameStatus.LOST, person_changed="nobody tracked for 3.0 s")
    assert frame_rows(nobody, MARKERS, JOINTS, 1)[2]["person_changed"] == ""
    assert frame_rows(warned, MARKERS, JOINTS, 1)[2]["person_changed"] == "nobody tracked for 3.0 s"


def test_a_tracked_frame_gives_its_values_and_status():
    result = FrameResult(
        FrameStatus.DEGRADED, markers=np.arange(9.0).reshape(3, 3), q=np.array([0.5, -0.5]),
        valid_views=2, fused_views=(0, 2), held_views=(2,), restarted=True,
        missing=np.zeros(3, bool),
        timings_ms={"pose": 20.0, "yolo_ms": 5.0, "nlf_ms": 14.0, "reconstruct": 0.3, "ik": 2.0})

    markers, angles, status = frame_rows(result, MARKERS, JOINTS, 3, timestamps=[1.5, 1.25, 1.75])

    assert list(markers.items())[:3] == [("RASI_x", 0.0), ("RASI_y", 1.0), ("RASI_z", 2.0)]
    assert list(angles.items()) == [("j0", 0.5), ("j1", -0.5)]
    assert list(status) == status_header(3, timestamps=True)
    assert [status[k] for k in ("status", "valid_views", "consecutive_lost", "restarted", "missing")] == [
        "degraded", 2, 0, 1, ""]
    assert [status[f"view_{i}"] for i in range(3)] == ["fresh", "none", "held"]
    assert [status[k] for k in ("pose_ms", "yolo_ms", "nlf_ms", "reconstruct_ms", "ik_ms")] == [
        20.0, 5.0, 14.0, 0.3, 2.0]
    assert [status[f"time_{i}"] for i in range(3)] == [1.5, 1.25, 1.75]


def test_a_lost_frame_keeps_its_row_as_nan():
    result = FrameResult(FrameStatus.LOST, consecutive_lost=3, held_views=(1,),
                         timings_ms={"pose": 20.0, "reconstruct": 0.1})

    markers, angles, status = frame_rows(result, MARKERS, JOINTS, 2)

    assert len(markers) == 9 and np.isnan(list(markers.values())).all()
    assert len(angles) == 2 and np.isnan(list(angles.values())).all()
    assert (status["status"], status["valid_views"], status["consecutive_lost"]) == ("lost", 0, 3)
    assert status["missing"] == "RASI LASI LWRI"          # nothing was fused
    assert (status["view_0"], status["view_1"]) == ("none", "held")
    assert np.isnan(status["ik_ms"]) and np.isnan(status["yolo_ms"])


def test_missing_landmarks_are_named():
    fused = np.zeros((3, 3))
    result = FrameResult(FrameStatus.LOST, fused=fused, valid_views=1, fused_views=(0,),
                         consecutive_lost=1, missing=np.array([False, True, True]))

    assert frame_rows(result, MARKERS, JOINTS, 1)[2]["missing"] == "LASI LWRI"


def test_a_camera_without_a_frame_is_recorded_as_offline():
    result = FrameResult(FrameStatus.DEGRADED, markers=np.zeros((3, 3)), q=np.zeros(2),
                         valid_views=1, fused_views=(0,), offline_views=(1,),
                         missing=np.zeros(3, bool))

    status = frame_rows(result, MARKERS, JOINTS, 3, timestamps=[1.5, float("nan"), 1.75])[2]

    assert [status[f"view_{i}"] for i in range(3)] == ["fresh", "offline", "none"]
    assert status["time_0"] == 1.5 and np.isnan(status["time_1"])


def test_the_hands_follow_the_body_landmarks_and_their_status_ends_the_row():
    from rtcosmik.hands.stream import Hands
    points = np.arange(42 * 3.0).reshape(42, 3)
    points[21:] = np.nan                                 # no view saw the left hand
    result = FrameResult(FrameStatus.TRACKING, markers=np.zeros((3, 3)), q=np.zeros(2),
                         missing=np.zeros(3, bool), timings_ms={"hands": 6.5},
                         hands=Hands(points, np.array([2, 0]), np.array([1.25, np.nan])))

    markers, _, status = frame_rows(result, MARKERS, JOINTS, 2, hands=True)

    names, values = list(markers), list(markers.values())
    assert len(names) == 9 + 42 * 3
    assert names[9:12] == ["RHAND_WRIST_x", "RHAND_WRIST_y", "RHAND_WRIST_z"]
    assert names[-3:] == ["LPINKY4_x", "LPINKY4_y", "LPINKY4_z"]
    assert values[9:12] == [0.0, 1.0, 2.0] and np.isnan(values[9 + 63:]).all()
    # After every column a run without hands has: those keep their place.
    assert status_header(2, hands=True) == status_header(2) + [
        "hands_ms", "RHAND_views", "RHAND_err_px", "LHAND_views", "LHAND_err_px"]
    assert list(status) == status_header(2, hands=True)
    assert [status[k] for k in ("hands_ms", "RHAND_views", "RHAND_err_px", "LHAND_views")] == [
        6.5, 2, 1.25, 0]
    assert np.isnan(status["LHAND_err_px"])


def test_a_frame_without_hands_gives_nan_hands():
    result = FrameResult(FrameStatus.LOST, consecutive_lost=1)

    markers, _, status = frame_rows(result, MARKERS, JOINTS, 1, hands=True)

    assert len(markers) == 9 + 42 * 3 and np.isnan(list(markers.values())).all()
    assert (status["RHAND_views"], status["LHAND_views"]) == (0, 0)
    assert np.isnan(status["hands_ms"]) and np.isnan(status["RHAND_err_px"])


def test_a_configuration_that_does_not_match_the_joint_names_is_refused():
    result = FrameResult(FrameStatus.TRACKING, markers=np.zeros((3, 3)), q=np.zeros(3),
                         missing=np.zeros(3, bool))
    with pytest.raises(ValueError, match="3 configuration variables but 2 joint angle names"):
        frame_rows(result, MARKERS, JOINTS, 1)


def test_the_status_header_ends_every_file_unexpanded(tmp_path):
    with CSVSaver(str(tmp_path), ["Frame", "RASI"], ["j0"],
                  status_header=["status", "view_0"], reba_header=["Frame", "reba"]) as saver:
        pass
    assert open(saver.markers_path).readline().strip() == "Frame,RASI_x,RASI_y,RASI_z,status,view_0"
    assert open(saver.joint_angles_path).readline().strip() == "j0,status,view_0"
    assert open(saver.reba_path).readline().strip() == "Frame,reba,status,view_0"


def test_no_reba_file_without_its_header(tmp_path):
    with CSVSaver(str(tmp_path), ["Frame", "RASI"], ["j0"]) as saver:
        with pytest.raises(RuntimeError, match="REBA header"):
            saver.save_reba(OrderedDict([("reba", 1)]))
    assert not os.path.exists(saver.reba_path)


def test_a_frame_without_a_posture_reba_gives_nan_and_no_risk_level():
    row = reba_row(FrameResult(FrameStatus.LOST))
    assert list(row) == list(REBA_COLUMNS)
    assert row["risk"] == "" and all(np.isnan(v) for k, v in row.items() if k != "risk")
    scored = {column: 1 for column in REBA_COLUMNS}
    scored["risk"] = "negligible"
    assert reba_row(FrameResult(FrameStatus.TRACKING, reba=scored)) == OrderedDict(scored)


if __name__ == "__main__":
    unittest.main()


def test_the_fingers_angles_follow_the_bodys_nan_for_a_hand_not_seen():
    fingers = np.arange(40.0)
    fingers[20:] = np.nan                                # the left hand not seen
    result = FrameResult(FrameStatus.TRACKING, markers=np.zeros((3, 3)), q=np.array([0.5, 0.25]),
                         missing=np.zeros(3, bool), fingers=fingers)

    _, angles, _ = frame_rows(result, MARKERS, JOINTS, 1, hands=True)

    names, values = list(angles), list(angles.values())
    assert len(names) == len(JOINTS) + 40
    assert names[:len(JOINTS)] == list(JOINTS)
    assert names[len(JOINTS):len(JOINTS) + 4] == [
        "Right_Thumb_CMC_Flexion_Extension[rad]", "Right_Thumb_CMC_Abduction_Adduction[rad]",
        "Right_Thumb_MCP_Flexion_Extension[rad]", "Right_Thumb_IP_Flexion_Extension[rad]"]
    assert names[len(JOINTS) + 4:len(JOINTS) + 8] == [
        "Right_Index_MCP_Flexion_Extension[rad]", "Right_Index_MCP_Abduction_Adduction[rad]",
        "Right_Index_PIP_Flexion_Extension[rad]", "Right_Index_DIP_Flexion_Extension[rad]"]
    assert names[-1] == "Left_Pinky_DIP_Flexion_Extension[rad]"
    assert values[:len(JOINTS) + 20] == [0.5, 0.25] + list(range(20))
    assert np.isnan(values[len(JOINTS) + 20:]).all()
    assert list(frame_rows(result, MARKERS, JOINTS, 1)[1]) == list(JOINTS)   # hands off


def test_a_frame_without_fingers_gives_nan_finger_angles():
    for result in (FrameResult(FrameStatus.LOST, consecutive_lost=1),
                   FrameResult(FrameStatus.TRACKING, markers=np.zeros((3, 3)), q=np.zeros(2),
                               missing=np.zeros(3, bool))):
        _, angles, _ = frame_rows(result, MARKERS, JOINTS, 1, hands=True)
        assert len(angles) == len(JOINTS) + 40
        assert np.isnan(list(angles.values())[len(JOINTS):]).all()
