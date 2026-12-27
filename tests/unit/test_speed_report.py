"""What the log says of a run's speed."""
import logging

from rtcosmik.pipeline.speed_report import SpeedReport


def test_the_log_says_what_a_frame_costs_and_what_is_kept(caplog):
    caplog.set_level("INFO")
    now = iter([0.0, 1.0, 2.0, 2.1]).__next__
    speed = SpeedReport(40, logging.getLogger(__name__), worn=True, clock=now)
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
