"""The marker filter takes complete frames: a missing landmark is refused.
It steps once per camera frame, the frames the loop missed included.

It keeps state: one NaN fed to it stayed in that landmark's channel for the
rest of the run (measured: still NaN 200 frames later).
"""
import copy
from types import SimpleNamespace

import numpy as np
import pytest

from rtcosmik.config_loader import settings
from rtcosmik.filtering.iir import MarkerFilter


@pytest.mark.parametrize("filter_type", ["lowpass", "one_euro"])
def test_a_frame_with_a_missing_landmark_is_refused_naming_it(filter_type):
    chosen = copy.copy(settings)
    chosen.filter_type = filter_type
    marker_filter = MarkerFilter(len(chosen.marker_names), chosen)
    frame = np.ones((len(chosen.marker_names), 3))
    marker_filter(frame)
    frame[2] = np.nan
    with pytest.raises(ValueError, match=chosen.marker_names[2]):
        marker_filter(frame)
    # The refused frame left nothing behind.
    out = marker_filter(np.ones_like(frame))
    assert np.isfinite(out).all()


@pytest.mark.parametrize("filter_type", ["lowpass", "one_euro"])
def test_frames_the_loop_missed_do_not_slow_the_filter(filter_type):
    # Live, the loop processes one camera frame in two or three when it falls
    # behind: stepping once per processed frame, the 40 Hz filter lagged 2.4x
    # longer (80 ms instead of 33 at 16.4 Hz).
    chosen = SimpleNamespace(fs=40, order=4, cutoff_freq=10, filter_type=filter_type,
                             one_euro_min_cutoff=2.0, one_euro_beta=15.0)
    t = np.arange(400) / 40
    frames = 0.1 * np.sin(2 * np.pi * 1.0 * t[:, None, None] + [[0.0, 1.0, 2.0]])
    every = MarkerFilter(1, chosen)
    expected = np.stack([every(frame) for frame in frames])
    processed = np.cumsum([0] + [2, 3, 2, 3, 3] * 30)
    some = MarkerFilter(1, chosen)
    out = np.stack([some(frames[k], advance=k - previous)
                    for previous, k in zip(np.r_[processed[0] - 1, processed[:-1]], processed)])

    np.testing.assert_allclose(out, expected[processed], atol=0.004)
