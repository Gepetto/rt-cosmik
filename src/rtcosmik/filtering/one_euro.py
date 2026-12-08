"""The 1-euro filter (Casiez et al., CHI 2012): a low-pass whose cutoff rises with speed."""
import numpy as np

DERIVATIVE_CUTOFF_HZ = 1.0


def _alpha(cutoff, dt):
    return dt / (dt + 1.0 / (2.0 * np.pi * cutoff))


class OneEuro:
    """Filters any array, one sample per call, each element on its own.

    Args:
        fs: sampling frequency (Hz).
        min_cutoff: cutoff at rest (Hz).
        beta: how fast the cutoff rises with speed (Hz per unit of the signal
            per second).

    Raises:
        ValueError: ``min_cutoff`` is not positive, which would freeze the output
            on the first sample, or ``beta`` is negative, which would overshoot.
    """

    def __init__(self, fs, min_cutoff, beta):
        if not min_cutoff > 0:
            raise ValueError(f"One-Euro min_cutoff must be positive (Hz), got {min_cutoff}")
        if not beta >= 0:
            raise ValueError(f"One-Euro beta must be zero or positive, got {beta}")
        self.dt, self.min_cutoff, self.beta = 1.0 / fs, min_cutoff, beta
        self.x = self.dx = None

    def __call__(self, sample):
        sample = np.asarray(sample, dtype=float)
        if self.x is None:
            self.x, self.dx = sample.copy(), np.zeros_like(sample)
            return sample
        a = _alpha(DERIVATIVE_CUTOFF_HZ, self.dt)
        self.dx = a * (sample - self.x) / self.dt + (1 - a) * self.dx
        a = _alpha(self.min_cutoff + self.beta * np.abs(self.dx), self.dt)
        self.x = a * sample + (1 - a) * self.x
        return self.x.copy()
