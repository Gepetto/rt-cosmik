"""Which cameras the live pipeline goes on without: those the others left behind.

A camera is offline once the others have published for ``timeout`` seconds
without it, counted from when its frame counter was last seen to move
(ticket 24). Times are given explicitly, so nothing here waits.
"""
from rtcosmik.camera.camera import NO_FRAME_TIMEOUT, CameraWatch


def test_a_camera_is_never_offline_before_its_first_frame():
    watch = CameraWatch(2, timeout=0.5)

    assert watch.update([0, 0], now=0.0) == ()
    assert watch.update([3, 0], now=10.0) == ()


def test_a_camera_whose_counter_stops_is_offline_after_the_timeout():
    watch = CameraWatch(2, timeout=0.5)
    watch.update([1, 1], now=0.0)

    assert watch.update([5, 1], now=0.4) == ()
    assert watch.update([9, 1], now=0.6) == (1,)


def test_a_camera_that_publishes_again_is_back_at_once():
    watch = CameraWatch(2, timeout=0.5)
    watch.update([1, 1], now=0.0)
    assert watch.update([9, 1], now=2.0) == (1,)

    assert watch.update([10, 2], now=2.1) == ()


def test_silence_counts_from_when_the_counter_was_seen_to_move():
    # A long turn (calibration, a restart) does not make a camera that kept
    # publishing meanwhile look silent.
    watch = CameraWatch(2, timeout=0.5)
    watch.update([1, 1], now=0.0)

    assert watch.update([40, 40], now=1.0) == ()


def test_cameras_that_all_stop_together_are_not_offline():
    # A frozen camera holds every camera at the barrier for the camera timeout:
    # none is left behind, and there is nothing to process without them.
    watch = CameraWatch(3, timeout=0.5)
    watch.update([1, 1, 1], now=0.0)

    assert watch.update([1, 1, 1], now=1.0) == ()
    # The others go on: the frozen one is left behind at once.
    assert watch.update([2, 1, 2], now=1.01) == (1,)


def test_the_default_timeout_is_the_cameras_own():
    assert CameraWatch(1).timeout == NO_FRAME_TIMEOUT
