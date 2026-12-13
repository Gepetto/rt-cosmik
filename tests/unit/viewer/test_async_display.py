"""The display worker must never slow the pipeline down.

That is its whole reason to exist, so these check the drop behaviour rather than
the drawing: a viewer that falls behind has to lose frames, not block.
"""
import logging
import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")))

from rtcosmik.viewer.async_display import AsyncDisplay      # noqa: E402


def test_work_runs_on_another_thread():
    where = {}
    with AsyncDisplay() as display:
        display.submit(lambda: where.setdefault("thread", threading.current_thread().name))
        for _ in range(100):
            if "thread" in where:
                break
            time.sleep(0.01)
    assert where.get("thread") != threading.current_thread().name


def test_drops_instead_of_blocking_when_behind():
    """A flood must not stall the caller; the queue is depth 1 by design."""
    started = time.perf_counter()
    with AsyncDisplay() as display:
        for _ in range(200):
            display.submit(lambda: time.sleep(0.01))
        elapsed = time.perf_counter() - started
        assert display.submitted == 200
        assert display.dropped > 0, "a flood should drop"
    # 200 submissions of 10 ms of work is 2 s if it blocked; it must not.
    assert elapsed < 0.5, f"submitting blocked for {elapsed:.2f}s"


def test_keeps_up_at_pipeline_rate():
    """At the measured rates (34 fps, ~4.7 ms of display) nothing should drop."""
    done = []
    with AsyncDisplay() as display:
        for i in range(30):
            display.submit(lambda i=i: (time.sleep(0.0047), done.append(i)))
            time.sleep(0.029)
        time.sleep(0.2)
    assert display.dropped == 0
    assert len(done) == 30


def test_a_failing_viewer_is_turned_off_and_the_run_goes_on(caplog):
    """An offline sweep is about the CSV output, not the preview (ticket 69):
    one warning, and no more calls to a viewer that failed."""
    after = []
    with caplog.at_level(logging.WARNING):
        with AsyncDisplay() as display:
            display.submit(lambda: 1 / 0)
            for _ in range(100):
                if not display.enabled:
                    break
                time.sleep(0.01)
            assert display.submit(lambda: after.append(True)) is False
    assert after == [] and not display.enabled
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1 and "ZeroDivisionError" in warnings[0] and "goes on" in warnings[0]


def test_a_viewer_that_stops_answering_holds_neither_submit_nor_close(caplog):
    """A viewer whose every call waits forever, as meshcat's did once its server
    had died (ticket 69)."""
    never = threading.Event()
    started = time.perf_counter()
    with caplog.at_level(logging.WARNING):
        with AsyncDisplay() as display:
            display.submit(never.wait)
            for _ in range(50):
                display.submit(lambda: None)
    assert time.perf_counter() - started < 3.0      # close waits 2 s at most
    assert any("stopped answering" in r.getMessage() for r in caplog.records)
    never.set()


def test_a_setup_replaces_a_pending_update_instead_of_being_dropped():
    ran, busy = [], threading.Event()
    with AsyncDisplay() as display:
        display.submit(busy.wait)                       # holds the thread
        time.sleep(0.05)
        display.submit(lambda: ran.append("update"))    # pending
        assert display.submit(lambda: ran.append("setup"), keep=True) is True
        assert display.submit(lambda: ran.append("later")) is False   # the setup stays
        busy.set()
        for _ in range(100):
            if ran:
                break
            time.sleep(0.01)
    assert ran == ["setup"]


def test_disabled_is_a_noop():
    ran = []
    with AsyncDisplay(enabled=False) as display:
        assert display.submit(lambda: ran.append(1)) is False
        time.sleep(0.05)
    assert ran == []
