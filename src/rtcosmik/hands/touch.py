"""Whether a hand's thumb touches one of its fingers, from a worn camera's image.

The hand estimator leaves tips that touch 1.5 to 2.5 cm apart, so its joints
alone do not close them: :class:`TouchDetector` tells which finger the thumb
touches and how surely, and the moving-horizon IK brings the two tips together
(:class:`~rtcosmik.pipeline.hand_fit.HandFit`).
"""
from typing import NamedTuple, Optional

import numpy as np

#: The estimator's joints at the thumb's tip, and at the fingers' (index to little).
THUMB_TIP, TIPS = 4, np.array([8, 12, 16, 20])
#: Between these, a finger's evidence goes from all to nothing: the tips' distance
#: (m), and that in the image, in the hand's own size there; and from nothing to all:
#: how straight the finger is (1: its tip as far as its bones are long), since the
#: thumb on a fist is no touch of the tips.
GAP, GAP_IN_IMAGE, STRAIGHT = (0.040, 0.065), (0.18, 0.36), (0.80, 0.85)
#: A touch starts over the first and ends under the second.
STARTS, ENDS = 0.5, 0.2
#: Another finger is taken for the one touched once nearer by this.
NEARER = 0.10
#: The evidence that weighs a touch fully.
SURE = 0.7
#: The evidence is smoothed with this time constant (s), and a touch weighed in and
#: out over that time (s). Slower, on the lab's recordings of fast fingers, the touch
#: came 0.1 to 0.3 s late, when the thumb had already left.
SMOOTHING, RISE = 0.04, 0.06
#: With an object in the hand the thumb and finger hold it, not each other: a touch
#: weighs less from the first of these contact scores (the estimator's, smoothed with
#: the time constant below, s) and nothing from the second. On the lab's recordings
#: tools gave a touch in 40 % of the images without it, none with it.
HOLDS, HOLDS_SMOOTHING = (0.5, 0.7), 0.2


class Touch(NamedTuple):
    """The ``finger`` a thumb touches (0 index to 3 little, None: none) and how much
    it weighs, 0 to 1."""
    finger: Optional[int]
    weight: float


NO_TOUCH = Touch(None, 0.0)


def _down(x, limits):
    """1 under ``limits``' first, 0 over its second."""
    return np.clip((limits[1] - x) / (limits[1] - limits[0]), 0.0, 1.0)


def _evidence(hand):
    """How much each finger's tip is at the thumb's (4,), 0 to 1, and how far, to compare them."""
    joints, pixels = (np.asarray(hand[key], dtype=float) for key in ("joints3d", "joints2d"))
    gap = np.linalg.norm(joints[TIPS] - joints[THUMB_TIP], axis=1)
    size = max(np.linalg.norm(pixels[9] - pixels[0]), np.ptp(pixels, axis=0).max() / 2)
    in_image = np.linalg.norm(pixels[TIPS] - pixels[THUMB_TIP], axis=1) / size
    bones = sum(np.linalg.norm(joints[TIPS - k] - joints[TIPS - k - 1], axis=1) for k in range(3))
    straight = np.linalg.norm(joints[TIPS] - joints[TIPS - 3], axis=1) / bones
    return (_down(gap, GAP) * _down(in_image, GAP_IN_IMAGE) * (1 - _down(straight, STRAIGHT)),
            gap / GAP[1] + in_image / GAP_IN_IMAGE[1])


class TouchDetector:
    """One hand's :class:`Touch`, image after image."""

    #: How far a finger not seen is taken to be, as :func:`_evidence` measures it.
    _FAR = 9.0

    def __init__(self):
        self._sure, self._apart = np.zeros(4), np.full(4, self._FAR)
        self._contact, self._holds = 0.0, 0.0       # the last score, and smoothed
        self._touched = None        # the finger the evidence has the thumb touch
        self._drawn = NO_TOUCH      # that weighed in, or the one before while weighed out

    def __call__(self, hand, seconds):
        """The touch of ``hand``, the worn camera's (``joints3d``, ``joints2d``, and
        ``contact_score``, how surely it is on an object, in some images: it holds until
        the next), ``seconds`` after the last call; None when that camera did not see it."""
        evidence, apart = (np.zeros(4), np.full(4, self._FAR)) if hand is None else _evidence(hand)
        share = 1 - np.exp(-seconds / SMOOTHING)
        self._sure += share * (evidence - self._sure)
        self._apart += share * (np.minimum(apart, self._FAR) - self._apart)
        if hand is not None:
            self._contact = float(hand.get("contact_score", self._contact))
            self._holds += (1 - np.exp(-seconds / HOLDS_SMOOTHING)) * (self._contact - self._holds)
        self._touched = self._nearest()
        finger, weight = self._drawn
        if weight == 0:
            finger = self._touched
        # Another finger weighs in once the last one is weighed out.
        wanted = (min(1.0, self._sure[finger] / SURE)
                  if finger is not None and finger == self._touched else 0.0)
        weight = max(weight + np.clip(wanted - weight, -seconds / RISE, seconds / RISE), 0.0)
        self._drawn = Touch(finger, float(weight)) if weight > 0 else NO_TOUCH
        free = float(_down(self._holds, HOLDS))
        return Touch(finger, float(weight * free)) if weight * free > 0 else NO_TOUCH

    def _nearest(self):
        """The finger touched now: the last one until it ends or another is clearly nearer."""
        last = self._touched
        if last is not None and self._sure[last] < ENDS:
            return None
        there = self._sure > (STARTS if last is None else ENDS)
        if not there.any():
            return None
        nearest = int(np.where(there, self._apart, np.inf).argmin())
        return last if last is not None and self._apart[nearest] >= self._apart[last] - NEARER else nearest
