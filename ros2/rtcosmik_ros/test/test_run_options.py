"""The launch takes the cameras and the person as run_pipeline.py does, and the
recording starts and stops on /rtcosmik/record, as with the keys s and q there.

The sample replayed live through ``ros2 launch``, on two of its four cameras, with
its participant's file and the CSV files off at the start.

Opt-in, RTCOSMIK_ROS_TESTS=1: it needs ROS 2 sourced, the GPU, the models and the
sample (scripts/bash/fetch_sample.sh).
"""

import pytest
from conftest import SAMPLE, rows

pytest.importorskip("rclpy", reason="ROS 2 is not sourced")

from diagnostic_msgs.msg import DiagnosticArray  # noqa: E402
from std_srvs.srv import SetBool  # noqa: E402

# Another person and other cameras than the launch gives: the launch's are used.
SETTINGS = """from runpy import run_path
Base = run_path({settings!r})["Settings"]


class Settings(Base):
    def __post_init__(self):
        super().__post_init__()
        self.cameras = (0, 2, 4, 6)
        self.human_height, self.human_weight, self.human_gender = 1.60, 50.0, "m"
        self.SAVE_CSV = {save_csv}
        self.SAVE_VID = False
        self.record_on_start = False
        self.SAVE_DIR = {save_dir!r}
"""


@pytest.mark.parametrize("save_csv", [True, False])
def test_the_cameras_the_person_and_the_recording(bridge, tmp_path, save_csv):
    statuses, answers = [], []
    with bridge(tmp_path, SETTINGS, save_csv=save_csv) as run:
        run.listen(DiagnosticArray, "/rtcosmik/status",
                   lambda msg: statuses.append({v.key: v.value for v in msg.status[0].values}))
        client = run.node.create_client(SetBool, "/rtcosmik/record")

        def record(on):
            asked = client.call_async(SetBool.Request(data=on))
            run.until(asked.done, 5)
            answers.append(asked.result())
            return len(statuses)

        run.launch(f"cameras:='0 2' subject:={SAMPLE}/metadata/2112.yaml")
        run.until(lambda: len(statuses) > 40, 240)
        started = record(True)
        run.until(lambda: len(statuses) > started + 40, 60)
        stopped = record(False)
        run.until(lambda: len(statuses) > stopped + 40, 60)

    text = run.log.read_text()
    assert "Traceback" not in text, text[-3000:]
    assert "Using calibrated cameras [0, 2]" in text and "height=1.77 m, weight=62.0 kg, gender=f" in text
    assert "view_1" in statuses[-1] and "view_2" not in statuses[-1]
    on, off = answers
    assert off.success and on.success == save_csv
    if not save_csv:
        assert "SAVE_CSV" in on.message
        return
    assert str(run.recording) in on.message
    recorded = rows(run.recording / "joint_angles.csv")
    # From the one request to the other, to within the frames under way.
    assert abs(len(recorded) - (stopped - started)) <= 5
    assert "Frame_1" in recorded[0] and "Frame_2" not in recorded[0]
