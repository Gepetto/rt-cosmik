"""The marker filter takes complete frames: a missing landmark is refused.

It keeps state: one NaN fed to it stayed in that landmark's channel for the
rest of the run (measured: still NaN 200 frames later).
"""
import copy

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
