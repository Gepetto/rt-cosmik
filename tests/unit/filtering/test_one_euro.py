"""The 1-euro filter on marker frames, through MarkerFilter."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from rtcosmik.filtering.iir import MarkerFilter
from rtcosmik.filtering.one_euro import OneEuro


def one_euro(min_cutoff=1.0, beta=0.0, markers=2):
    settings = SimpleNamespace(fs=40, order=4, cutoff_freq=5, filter_type="one_euro",
                               one_euro_min_cutoff=min_cutoff, one_euro_beta=beta)
    return MarkerFilter(markers, settings)


def run(filt, frames):
    return np.stack([filt(f) for f in frames])


def test_first_frame_and_a_still_signal_pass_unchanged():
    frames = np.tile(np.array([[0.1, 0.2, 0.3], [1.0, 2.0, 3.0]]), (10, 1, 1))
    np.testing.assert_allclose(run(one_euro(), frames), frames)


def test_without_speed_term_it_is_a_first_order_low_pass():
    # 1 Hz at 40 Hz: alpha = dt / (dt + 1 / (2 pi fc)) = 0.1357
    frames = np.zeros((3, 2, 3))
    frames[1:] = 1.0
    out = run(one_euro(min_cutoff=1.0, beta=0.0), frames)
    np.testing.assert_allclose(out[1], 0.1357, atol=1e-4)
    np.testing.assert_allclose(out[2], 0.1357 + 0.1357 * (1 - 0.1357), atol=1e-4)


def test_output_does_not_depend_on_later_frames():
    rng = np.random.default_rng(0)
    frames = rng.normal(size=(30, 2, 3))
    np.testing.assert_array_equal(run(one_euro(beta=5.0), frames)[:20],
                                  run(one_euro(beta=5.0), frames[:20]))


def test_speed_term_cuts_the_lag_on_a_fast_ramp():
    frames = np.tile(np.arange(40.0)[:, None, None] * 0.05, (1, 2, 3))   # 2 m/s
    slow = run(one_euro(min_cutoff=1.0, beta=0.0), frames)[-1, 0, 0]
    fast = run(one_euro(min_cutoff=1.0, beta=10.0), frames)[-1, 0, 0]
    target = frames[-1, 0, 0]
    assert target - fast < 0.2 * (target - slow)


def test_each_coordinate_adapts_on_its_own():
    frames = np.zeros((40, 1, 3))
    frames[:, 0, 0] = np.arange(40.0) * 0.05
    frames[1:, 0, 1] = 1.0
    out = run(one_euro(min_cutoff=1.0, beta=10.0, markers=1), frames)
    np.testing.assert_allclose(out[2, 0, 2], 0.0)
    assert out[1, 0, 1] > 0.1357 + 1e-3      # the step itself raises that coordinate's cutoff


# Not from tii-resubmission: parameters that would silently break the filter.
@pytest.mark.parametrize("min_cutoff, beta", [(0.0, 0.0), (-1.0, 0.0), (1.0, -5.0)],
                         ids=["zero-cutoff", "negative-cutoff", "negative-beta"])
def test_parameters_that_break_the_filter_are_refused(min_cutoff, beta):
    # A zero cutoff freezes the output on the first frame; a negative beta
    # overshoots (-0.46 on the second frame of a 0 -> 1 ramp).
    with pytest.raises(ValueError, match="One-Euro"):
        one_euro(min_cutoff=min_cutoff, beta=beta)


def test_the_trembling_of_elements_filtered_together_is_not_taken_for_speed():
    # A hand far from the cameras: its 21 joints are estimated 5 mm off, anew in each frame.
    # The fastest of them looked fast, and the cutoff rose to let the trembling through.
    noise = np.random.default_rng(0).normal(0, 0.005, (400, 21, 3))
    smooth = OneEuro(fs=40, min_cutoff=1.0, beta=10.0, together=True)
    out = np.array([smooth(frame) for frame in noise])[40:]
    trembling = np.diff(out, 2, axis=0).std() / np.diff(noise, 2, axis=0).std()
    assert trembling < 0.2                       # 0.27 without the noise taken out


def test_elements_filtered_together_that_do_move_fast_are_followed_in_spite_of_noise():
    t = np.arange(400) / 40
    truth = np.zeros((400, 21, 3))
    truth[:, 8, 0] = 0.03 * np.sin(2 * np.pi * 2 * t)
    seen = truth + np.random.default_rng(0).normal(0, 0.001, truth.shape)
    smooth = OneEuro(fs=40, min_cutoff=1.0, beta=10.0, together=True)
    out = np.array([smooth(frame) for frame in seen])
    assert np.ptp(out[200:, 8, 0]) > 0.85 * np.ptp(truth[200:, 8, 0])
