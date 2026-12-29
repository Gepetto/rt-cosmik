"""The 1-euro filter (Casiez et al., CHI 2012): a low-pass whose cutoff rises with speed."""
import numpy as np

DERIVATIVE_CUTOFF_HZ = 1.0
#: The same for elements filtered together. At 1 Hz, the speed of fingers that bend to
#: and fro averages out: they were 50 ms late and lost 13 % of a fast bend (a lab
#: recording), against 25 ms and 4 % here, with the same trembling.
TOGETHER_DERIVATIVE_CUTOFF_HZ = 5.0


def _alpha(cutoff, dt):
    return dt / (dt + 1.0 / (2.0 * np.pi * cutoff))


class OneEuro:
    """Filters any array, one sample per call, each element on its own.

    Args:
        fs: sampling frequency (Hz).
        min_cutoff: cutoff at rest (Hz).
        beta: how fast the cutoff rises with speed (Hz per unit of the signal
            per second).
        together: the elements (rows of the array) get one cutoff, the fastest
            one's, and keep their shape: each on its own, the fast ones run ahead
            of the slow. Their speed is then smoothed at
            :data:`TOGETHER_DERIVATIVE_CUTOFF_HZ`.

    Raises:
        ValueError: ``min_cutoff`` is not positive, which would freeze the output
            on the first sample, or ``beta`` is negative, which would overshoot.
    """

    def __init__(self, fs, min_cutoff, beta, together=False):
        if not min_cutoff > 0:
            raise ValueError(f"One-Euro min_cutoff must be positive (Hz), got {min_cutoff}")
        if not beta >= 0:
            raise ValueError(f"One-Euro beta must be zero or positive, got {beta}")
        self.dt, self.min_cutoff, self.beta = 1.0 / fs, min_cutoff, beta
        self.together = together
        self.x = self.dx = None

    def __call__(self, sample):
        sample = np.asarray(sample, dtype=float)
        if self.x is None:
            self.x, self.dx = sample.copy(), np.zeros_like(sample)
            return sample
        a = _alpha(TOGETHER_DERIVATIVE_CUTOFF_HZ if self.together else DERIVATIVE_CUTOFF_HZ, self.dt)
        self.dx = a * (sample - self.x) / self.dt + (1 - a) * self.dx
        speed = np.linalg.norm(self.dx, axis=1).max() if self.together else np.abs(self.dx)
        a = _alpha(self.min_cutoff + self.beta * speed, self.dt)
        self.x = a * sample + (1 - a) * self.x
        return self.x.copy()
