"""The 1-euro filter (Casiez et al., CHI 2012): a low-pass whose cutoff rises with speed."""
import numpy as np

DERIVATIVE_CUTOFF_HZ = 1.0
#: The same for elements filtered together. At 1 Hz, the speed of fingers that bend to
#: and fro averages out: they were 50 ms late and lost 13 % of a fast bend (a lab
#: recording), against 25 ms and 4 % here, with the same trembling.
TOGETHER_DERIVATIVE_CUTOFF_HZ = 5.0
#: What the elements filtered together tremble by is measured over this time constant (Hz),
#: and the speed counts for less as it nears this many times (its square) what the
#: trembling alone gives. Hands 3 m from the cameras flip to and fro between frames, which
#: passed for speed: over 36 COMFI trials the joint angles had 0.74 deg of jitter, and
#: have 0.50, as near to motion capture. Close to them,
#: fingers still keep up: 8-10 mm from their path on fast motions of three lab
#: recordings, against 7 without and 18-21 each joint on its own.
TREMBLE_CUTOFF_HZ, TREMBLE_WEIGHT = 1.0, 40.0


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
            :data:`TOGETHER_DERIVATIVE_CUTOFF_HZ`, less what they tremble by
            (:data:`TREMBLE_WEIGHT`).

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
        self._recent, self._tremble, self._measured = [], 0.0, 0

    def _speed_together(self, sample):
        """The fastest element's speed, less what the elements tremble by.

        A third difference leaves the trembling alone: a motion, even fast, hardly
        shows in it, and white noise 20 times (its variance)."""
        self._recent = self._recent[-3:] + [sample.copy()]
        if len(self._recent) == 4:
            a0, a1, a2, a3 = self._recent
            noise = np.mean(np.sum((a3 - 3 * a2 + 3 * a1 - a0) ** 2, axis=1)) / 20
            self._measured += 1
            self._tremble += max(_alpha(TREMBLE_CUTOFF_HZ, self.dt), 1 / self._measured) * (
                noise - self._tremble)
        a = _alpha(TOGETHER_DERIVATIVE_CUTOFF_HZ, self.dt)
        trembling = 2 * a ** 2 / (2 - a) / self.dt ** 2 * self._tremble     # in dx, squared
        fastest = np.sum(self.dx ** 2, axis=1).max()
        return fastest ** 1.5 / (fastest + TREMBLE_WEIGHT * trembling + 1e-12)

    def __call__(self, sample):
        sample = np.asarray(sample, dtype=float)
        if self.x is None:
            self.x, self.dx = sample.copy(), np.zeros_like(sample)
            return sample
        a = _alpha(TOGETHER_DERIVATIVE_CUTOFF_HZ if self.together else DERIVATIVE_CUTOFF_HZ, self.dt)
        self.dx = a * (sample - self.x) / self.dt + (1 - a) * self.dx
        speed = self._speed_together(sample) if self.together else np.abs(self.dx)
        a = _alpha(self.min_cutoff + self.beta * speed, self.dt)
        self.x = a * sample + (1 - a) * self.x
        return self.x.copy()
