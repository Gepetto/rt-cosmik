"""The bridge publishes every processed frame's status on /rtcosmik/status.

Replaying every frame of the sample with recording on, and ten frames made lost,
the topic carries one status per recorded row, with the recording's status
columns as its values; a lost frame is published as lost, at level ERROR, and
publishes no markers.

Opt-in, RTCOSMIK_ROS_TESTS=1: it needs ROS 2 sourced, the GPU, the models and the
sample (scripts/bash/fetch_sample.sh).
"""

import pytest
from conftest import rows, stamp_of

pytest.importorskip("rclpy", reason="ROS 2 is not sourced")

from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus  # noqa: E402
from visualization_msgs.msg import MarkerArray  # noqa: E402

# The settings file runs in the bridge's process: frames 31 to 40 are lost.
SETTINGS = """from runpy import run_path
import rtcosmik.pipeline.frame_pipeline as _frame_pipeline
Base = run_path({settings!r})["Settings"]
_process = _frame_pipeline.FramePipeline.process


def _ten_lost(self, frames, advance=1, _calls=[0]):
    _calls[0] += 1
    if 30 < _calls[0] <= 40:
        return _frame_pipeline.FrameResult(_frame_pipeline.FrameStatus.LOST,
                                           consecutive_lost=_calls[0] - 30)
    return _process(self, frames, advance)


_frame_pipeline.FramePipeline.process = _ten_lost


class Settings(Base):
    def __post_init__(self):
        super().__post_init__()
        self.human_height, self.human_weight, self.human_gender = 1.77, 62.0, "f"
        self.SAVE_CSV = True
        self.SAVE_VID = False
        self.record_on_start = True
        self.SAVE_DIR = {save_dir!r}
"""


def test_every_processed_frame_has_its_status_published(bridge, tmp_path):
    statuses, marker_stamps = [], set()
    with bridge(tmp_path, SETTINGS) as run:
        run.listen(DiagnosticArray, "/rtcosmik/status", statuses.append)
        run.listen(MarkerArray, "/rtcosmik/markers",
                   lambda msg: msg.markers and marker_stamps.add(stamp_of(msg.markers[0].header)))
        run.replay_every_frame()
        run.finish()
    assert "runtime loop crashed" not in run.log.read_text()

    recorded = rows(run.recording / "joint_angles.csv")
    assert len(statuses) == len(recorded) > 700
    for row, msg in zip(recorded, statuses):
        (status,) = msg.status
        values = {value.key: value.value for value in status.values}
        # The recording's status columns, and since when the person may have changed.
        assert values.pop("person_changed") == ""
        assert values == {key: row[key] for key in values}
        assert status.message == values["status"]
    stamps = [stamp_of(msg.header) for msg in statuses]
    assert stamps == sorted(stamps) and len(set(stamps)) == len(stamps)

    words = [msg.status[0].message for msg in statuses]
    assert words[0] == "calibrating" and words[30:40] == ["lost"] * 10
    assert set(words[1:30] + words[40:]) == {"tracking"}
    lost = statuses[30:40]
    assert [msg.status[0].values[2].value for msg in lost] == [str(k) for k in range(1, 11)]
    assert {msg.status[0].level for msg in lost} == {DiagnosticStatus.ERROR}
    assert {msg.status[0].level for msg in statuses[40:]} == {DiagnosticStatus.OK}
    # Markers for the tracked frames, none for the lost ones.
    assert not marker_stamps & set(stamps[30:40])
    assert set(stamps[40:]) <= marker_stamps
