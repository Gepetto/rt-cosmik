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
    assert "hands" not in caplog.text               # a run without them
    assert summary[-1].endswith("-> 60% of frames processed")


def test_with_hands_their_time_is_said_too(caplog):
    caplog.set_level("INFO")
    speed = SpeedReport(40, logging.getLogger(__name__), clock=iter([0.0, 2.0]).__next__)
    speed.add(1, dict(wait=1, pose=4, reconstruct=1, hands=12, ik=3, record=0, display=0, loop=20))
    speed.close()
    assert "(pose  4.0, hands 12.0, ik  3.0)" in caplog.records[0].getMessage()
    assert "[TIME]   hands          12.0 /    12.0 /    12.0" in caplog.text


def test_cameras_slower_than_the_run_is_set_for_are_said_once(caplog):
    # In a dark room the lab's webcams gave 21 images/s of 40, and nothing said it.
    speed = SpeedReport(40, logging.getLogger(__name__))
    for i in range(700):
        speed.add(1 if i else None, captured=100 + i / 21)
    warnings = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert len(warnings) == 1 and "21 images/s, not the 40" in warnings[0]


def test_cameras_at_their_rate_are_not_whatever_the_run_misses(caplog):
    speed, at = SpeedReport(40, logging.getLogger(__name__)), 100.0
    for i in range(700):
        steps = 1 + i % 3                           # up to two images missed in between
        at += steps / 40 + (5.0 if i == 300 else 0)  # and a camera unplugged for 5 s
        speed.add(steps, captured=at)
    assert not [record for record in caplog.records if record.levelname == "WARNING"]
