"""The bridge runs the per-frame chain run_pipeline.py runs (FramePipeline).

Replaying every frame of the sample (the node's ``replay_every_frame``), it records
the same joint angles, markers and statuses as ``run_pipeline.py`` offline, row
for row. Replaying live with recording on, as the settings default, it records
every processed frame with its status.

Opt-in, RTCOSMIK_ROS_TESTS=1: it needs ROS 2 sourced, the GPU, the models
(scripts/bash/fetch_models.sh) and the sample (scripts/bash/fetch_sample.sh). A few
minutes.
"""
import math
import subprocess
import sys

import pytest
from conftest import REPO, SAMPLE, rows

pytest.importorskip("rclpy", reason="ROS 2 is not sourced")

SETTINGS = """from runpy import run_path
Base = run_path({settings!r})["Settings"]


class Settings(Base):
    def __post_init__(self):
        super().__post_init__()
        # The sample's subject; CSV recording only, into the test's folder.
        self.human_height, self.human_weight, self.human_gender = 1.77, 62.0, "f"
        self.SAVE_CSV = True
        self.SAVE_VID = False
        self.record_on_start = True
        self.SAVE_DIR = {save_dir!r}
"""
# Times change from run to run; the camera counters differ by construction.
NOT_COMPARED = ("_ms", "time_", "Frame")


def _same(a, b):
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    return math.isnan(x) and math.isnan(y)


def test_replaying_every_frame_records_what_run_pipeline_records(bridge, tmp_path):
    offline = tmp_path / "offline"
    with bridge(tmp_path, SETTINGS) as run:
        subprocess.run([sys.executable, "scripts/python/core/run_pipeline.py", "--dataset", str(SAMPLE),
                        "--participant", "2112", "--task", "RobotWelding", "--out", str(offline)],
                       cwd=REPO, env={**run.env, "BROWSER": "true"}, check=True,
                       capture_output=True, timeout=900)
        run.replay_every_frame()
        run.finish()
    assert "runtime loop crashed" not in run.log.read_text()

    for name in ("joint_angles.csv", "markers.csv"):
        ours, theirs = rows(run.recording / name), rows(offline / name)
        assert len(ours) == len(theirs) == 800, name
        columns = [c for c in theirs[0] if c in ours[0] and not any(k in c for k in NOT_COMPARED)]
        assert len(columns) > 40, (name, columns)
        differing = [(i, c, ours[i][c], theirs[i][c]) for i in range(len(ours)) for c in columns
                     if not _same(ours[i][c], theirs[i][c])]
        assert not differing, f"{name}: {len(differing)} values differ, first {differing[:5]}"


def test_a_live_replay_records_every_processed_frame_with_its_status(bridge, tmp_path):
    with bridge(tmp_path, SETTINGS) as run:
        run.launch()
        run.until("RTCOSMIK_INIT_DONE", 240)
        run.listen_for(10)
    assert "runtime loop crashed" not in run.log.read_text()
    recorded = rows(run.recording / "joint_angles.csv")
    assert len(recorded) > 50
    assert recorded[0]["status"] == "calibrating"
    assert {r["status"] for r in recorded} <= {"calibrating", "tracking", "degraded", "lost"}
