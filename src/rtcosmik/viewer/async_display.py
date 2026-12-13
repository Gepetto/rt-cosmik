"""Viewer updates off the pipeline's critical path.

Visualisation cost is real: measured at 4.7 ms of a 29.4 ms offline frame, 16%
of the budget, which alone was the difference between 34 and 40 fps on a 40 fps
dataset. It is also pure overhead for a batch run -- nobody is watching a
2819-frame offline sweep.

This replaced a separate viewer *process* fed by a queue. That process rebuilt
the human model from ``settings`` defaults, so it drew a differently sized person
than the one being estimated, and it also owned recording and the keyboard
toggle -- three unrelated jobs coupled to the display.

A thread is enough, and cheaper: it keeps the *calibrated* model in reach
without pickling a pinocchio model or repeating the calibration elsewhere.

Most of the work releases the GIL -- pinocchio's forward kinematics, OpenCV's
image encoding and Rerun's logging are compiled code -- so the display genuinely
overlaps the next frame's inference rather than merely being deferred.

The queue holds one item and *drops* rather than blocks. A viewer that cannot
keep up must never slow the pipeline: dropped frames cost a stutter in a preview
nobody is grading, whereas blocking would put the cost straight back where it
was.

Nor may a broken viewer stop the run. Every viewer call, the setup on a
calibration frame included, runs on this thread: one that raises turns the
display off for the rest of the run, with a warning; one that never returns, as
every call of meshcat's did once its server had died, only holds this thread,
and the run goes on without a viewer.
"""

import logging
import queue
import threading

LOGGER = logging.getLogger(__name__)


class AsyncDisplay:
    """Run display callables on a background thread, dropping when behind.

    Use as a context manager so the thread is always joined::

        with AsyncDisplay() as display:
            for frame in stream:
                display.submit(lambda q=q: viz.display(q))

    Args:
        enabled: when False every call is a no-op, so a caller can disable
            visualisation without branching at each use site. Also False once
            a callable raised: the viewer is then off.
        logger: optional logger.
    """

    def __init__(self, enabled=True, logger=None):
        self.enabled = enabled
        self.logger = logger or LOGGER
        self.submitted = 0
        self.dropped = 0
        self._queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread = None

    def __enter__(self):
        if self.enabled:
            self._thread = threading.Thread(target=self._run, daemon=True,
                                            name="rtcosmik-display")
            self._thread.start()
        return self

    def __exit__(self, *exc_info):
        self.close()
        return False

    def _run(self):
        while not self._stop.is_set():
            try:
                work = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if work is None:
                break
            try:
                work()
            except Exception as exc:
                # A broken viewer must not take the run down: an offline sweep
                # is about the CSV output, not the preview. Its next calls
                # would fail the same way, so it is turned off.
                self.enabled = False
                self.logger.warning(
                    "[VIZ] the viewer failed (%s: %s): it is off for the rest of the "
                    "run, which goes on", type(exc).__name__, exc)
                self.logger.debug("[VIZ] the viewer's failure", exc_info=True)
                break

    def submit(self, work, keep=False):
        """Queue one display call, dropping it if the viewer is behind.

        Args:
            work: the callable.
            keep: replace the pending call instead of being dropped, for a
                setup that later calls depend on (a call submitted after it
                is then dropped until it has run).
        """
        if not self.enabled:
            return False
        self.submitted += 1
        try:
            self._queue.put_nowait(work)
            return True
        except queue.Full:
            self.dropped += 1
        if keep:
            try:
                self._queue.get_nowait()     # only the caller's thread adds to it
            except queue.Empty:
                pass
            self._queue.put_nowait(work)
            return True
        return False

    def close(self):
        """Stop the thread, waiting briefly for the last update to land."""
        if self._thread is None:
            return
        self._stop.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            self.logger.warning("[VIZ] the viewer stopped answering (has its server "
                                "stopped?); its last call was left waiting")
        self._thread = None
        if self.submitted:
            self.logger.info(
                "[VIZ] %d display updates, %d dropped (%.0f%%) -- dropping keeps "
                "the viewer off the critical path",
                self.submitted, self.dropped,
                100.0 * self.dropped / max(self.submitted, 1))
