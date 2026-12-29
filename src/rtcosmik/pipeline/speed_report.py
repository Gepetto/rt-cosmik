"""How fast a run goes, live or offline, in its log."""
import time

import numpy as np

#: Seconds between two lines of :class:`SpeedReport`.
REPORT_EVERY = 2.0
#: How many frames the cameras' rate is measured over, and the share of the one the run is
#: set for (settings.fs) below which the log says so.
RATE_FRAMES, RATE_SHARE = 200, 0.8


class SpeedReport:
    """What a frame costs and whether the run keeps up with the cameras, in the
    log: a line every :data:`REPORT_EVERY` seconds, and a summary at the end."""

    #: The parts of a frame, in ms; ``loop`` is all of it. A run without hands has no ``hands``.
    PARTS = ("wait", "pose", "reconstruct", "hands", "ik", "record", "display", "loop")

    def __init__(self, fs, logger, worn=False, clock=time.perf_counter):
        self._fs, self._logger, self._worn, self._clock = fs, logger, worn, clock
        self._ms = {part: [] for part in self.PARTS}
        self._steps = []            # camera frames from a processed frame to the next
        self._window = []           # (step, worn_by) of the tracked frames not reported yet
        self._since = clock()
        self._captured = None       # when the last frame was
        self._periods = []          # between two images of the cameras (s)

    def add(self, advance, ms=None, worn_by=None, captured=None):
        """One processed frame.

        Args:
            advance: the camera frames since the last one; None for the first, and
                offline, where every frame is processed.
            ms: how long each of :data:`PARTS` took; None for a frame without joint
                angles, or one that calibrated the model: it is not timed.
            worn_by: what located the worn camera; None when nothing did.
            captured: when the frame was (s), or None.
        """
        self._check_rate(advance, captured)
        if advance is not None:
            self._steps.append(advance)
        if ms is None:
            return
        for part, values in self._ms.items():
            if part in ms:
                values.append(ms[part])
        self._window.append((advance or 1, worn_by))
        now = self._clock()
        if now - self._since >= REPORT_EVERY:
            self._line(now - self._since)
            self._window, self._since = [], now

    def _check_rate(self, advance, captured):
        """Say, once, that the cameras are slower than the run is set for."""
        if self._periods is None:                   # said already
            return
        if None not in (advance, captured, self._captured):
            self._periods.append((captured - self._captured) / advance)
        self._captured = captured
        if len(self._periods) < RATE_FRAMES:
            return
        rate, self._periods = 1.0 / max(np.median(self._periods), 1e-6), []
        if rate < RATE_SHARE * self._fs:
            self._periods = None
            self._logger.warning(
                f"[CAP] the cameras give {rate:.0f} images/s, not the {self._fs} the run is set for "
                f"(settings.fs): the smoothing lags more. In a dim room a webcam exposes each image "
                f"longer: add light. Some give fewer images at this size or format (settings.width, "
                f"height, fourcc)")

    def _line(self, seconds):
        turns = len(self._window)
        steps, worn_by = zip(*self._window)
        loop = np.median(self._ms["loop"][-turns:])
        parts = ", ".join(f"{part} {np.median(self._ms[part][-turns:]):4.1f}"
                          for part in ("pose", "hands", "ik") if self._ms[part])
        worn = " | worn camera located in {:.0f}% (by the marker {:.0f}%)".format(*(
            100 * np.mean([by in ways for by in worn_by])
            for ways in (("marker", "scene"), ("marker",)))) if self._worn else ""
        kept = f" | kept {100.0 / np.mean(steps):3.0f}% of camera frames" if self._steps else ""
        self._logger.info(
            f"[TIME] {1000.0 / loop:5.1f} turns/s | loop {loop:5.1f} ms ({parts}){kept} | "
            f"{turns} turns in {seconds:.1f}s{worn}")

    def close(self):
        """Log the summary."""
        if not self._ms["loop"]:
            return
        self._logger.info(f"[TIME] over {len(self._ms['loop'])} turns (median / p95 / max, ms):")
        for part, values in self._ms.items():
            if not values:
                continue
            self._logger.info(f"[TIME]   {part:<11} {np.median(values):7.1f} / "
                              f"{np.percentile(values, 95):7.1f} / {max(values):7.1f}")
        self._logger.info(f"[TIME]   -> {1000.0 / np.median(self._ms['loop']):.1f} turns/s "
                          f"(cameras run at {self._fs} fps)")
        if self._steps:
            self._logger.info(
                f"[TIME]   camera frames per processed frame: median {np.median(self._steps):.0f}, "
                f"p95 {np.percentile(self._steps, 95):.0f}, max {max(self._steps):.0f} -> "
                f"{100.0 / np.mean(self._steps):.0f}% of frames processed")
