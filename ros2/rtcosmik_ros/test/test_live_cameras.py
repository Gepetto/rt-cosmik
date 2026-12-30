"""A camera that stops leaves the bridge running on the others (user story 41).

The sample replayed live, as cameras: one camera's recording is cut to 6 s, so
it stops sending while the others go on. The bridge goes on without it, its
view offline and the frames degraded, as the standalone live pipeline does.
Its processing is slowed, so that it falls behind the cameras: each frame's
landmarks are filtered over the camera frames that went by since the last one.

Opt-in, RTCOSMIK_ROS_TESTS=1: it needs ROS 2 sourced, the GPU, the models, the
sample (scripts/bash/fetch_sample.sh) and ffmpeg.
"""
import subprocess

import pytest
from conftest import VIDEOS, rows

pytest.importorskip("rclpy", reason="ROS 2 is not sourced")

from diagnostic_msgs.msg import DiagnosticArray  # noqa: E402

# The settings file runs in the bridge's process: each frame takes 60 ms more,
# and the advance it is processed with is written down.
SETTINGS = """import time
from runpy import run_path
import rtcosmik.pipeline.frame_pipeline as _frame_pipeline
Base = run_path({settings!r})["Settings"]
_process = _frame_pipeline.FramePipeline.process


def _slowed(self, frames, advance=1):
    with open({advances!r}, "a") as out:
        print(advance, file=out)
    time.sleep(0.06)
    return _process(self, frames, advance)


_frame_pipeline.FramePipeline.process = _slowed


class Settings(Base):
    def __post_init__(self):
        super().__post_init__()
        self.human_height, self.human_weight, self.human_gender = 1.77, 62.0, "f"
        self.SAVE_CSV = True
        self.SAVE_VID = False
        self.record_on_start = True
        self.SAVE_DIR = {save_dir!r}
"""
OFFLINE_SETS = 40


def test_a_camera_whose_recording_ends_leaves_the_bridge_running(bridge, tmp_path):
    # The sample's four recordings, the last (view_3) cut to 240 frames, 6 s.
    videos = tmp_path / "videos"
    videos.mkdir()
    for path in VIDEOS.iterdir():
        if path.name != "camera_6.mp4":
            (videos / path.name).symlink_to(path)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(VIDEOS / "camera_6.mp4"), "-frames:v", "240",
                    "-c", "copy", str(videos / "camera_6.mp4")], check=True)

    views = []
    with bridge(tmp_path, SETTINGS, advances=str(tmp_path / "advances.txt")) as run:
        run.listen(DiagnosticArray, "/rtcosmik/status",
                   lambda msg: views.append((msg.status[0].message,
                                             {v.key: v.value for v in msg.status[0].values})))
        run.replay_live(videos)
        run.until(lambda: sum(v["view_3"] == "offline" for _, v in views) >= OFFLINE_SETS, 300)

    text = run.log.read_text()
    assert "runtime loop crashed" not in text
    assert "view_3: no new frame for 0.5 s" in text
    before = [v for _, v in views if v["view_3"] != "offline"]
    after = [(word, v) for word, v in views if v["view_3"] == "offline"]
    assert before and all(v["view_3"] == "fresh" for v in before[1:])
    # The others go on: fused, the frames degraded for the missing view.
    assert {word for word, _ in after} == {"degraded"}
    assert all(v["valid_views"] == "3" and v["view_0"] == "fresh" for _, v in after)

    # Behind the cameras, each frame is processed with the first one's step since the last.
    counters = [int(float(row["Frame_0"])) for row in rows(run.recording / "joint_angles.csv")]
    advances = [int(line) for line in (tmp_path / "advances.txt").read_text().split()]
    steps = [new - old for old, new in zip(counters, counters[1:])]
    assert max(steps) > 1
    assert advances == [1, *steps]
