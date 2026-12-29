"""A page's timeline: a slider over the frames of a run, and a play button."""
from bisect import bisect_right
import threading
import time


class Timeline:
    """Frames to look back through on a page.

    Each frame added is drawn as it comes, until someone moves the slider or
    plays: the page then shows what they chose, and follows again once they
    reach the last frame.

    Args:
        page: the :class:`~rtcosmik.viewer.page.Page`.
        fps: the frames' rate, for the time shown and the playing speed.
        draw: called as ``draw(frame, state)`` to show a frame, one call at a time.
        follow: False leaves the page as it is when a frame is added.
    """

    def __init__(self, page, fps, draw, follow=True):
        self.fps, self.draw, self.following = fps, draw, follow
        self._frames, self._states = [], []
        self._lock = threading.RLock()
        self._stop, self._player = threading.Event(), None
        gui = page.server.gui
        self.slider = gui.add_slider("frame", min=0, max=1, step=1, initial_value=0)
        self._time = gui.add_text("time (s)", "0.00", disabled=True)
        self._button = gui.add_button("Play")
        self.slider.on_update(self._on_slider)
        self._button.on_click(lambda _: self.pause() if self.playing else self.play())

    def add(self, frame, state):
        """Add frame number ``frame`` (increasing; some may be missing) and what
        ``draw`` needs to show it."""
        with self._lock:
            self._frames.append(frame)
            self._states.append(state)
            self.slider.max = max(frame, 1)
            if self.following:
                self.go(frame)

    def go(self, frame):
        """Show ``frame``, or the last one before it that was added."""
        with self._lock:
            index = bisect_right(self._frames, frame) - 1
            if index < 0:
                return
            self.slider.value = int(frame)
            self._time.value = f"{frame / self.fps:.2f}"
            self.draw(self._frames[index], self._states[index])

    def _on_slider(self, event):
        if event.client is None:        # moved by go(), not by someone
            return
        self.pause()
        with self._lock:
            self.following = bool(self._frames) and self.slider.value >= self._frames[-1]
            self.go(self.slider.value)

    @property
    def playing(self):
        """Whether :meth:`play` is moving the slider."""
        return self._player is not None and self._player.is_alive()

    def play(self):
        """Play at the run's own speed from the frame shown (from the start when
        it is the last), up to the last one."""
        with self._lock:
            if self.playing or not self._frames:
                return
            start = self.slider.value if self.slider.value < self._frames[-1] else 0
            self.following = False
            self._stop.clear()
            self._player = threading.Thread(target=self._play, args=(start,), daemon=True,
                                            name="rtcosmik-play")
            self._player.start()

    def _play(self, start):
        self._button.label = "Pause"
        began = time.monotonic()
        while not self._stop.wait(1.0 / self.fps):
            with self._lock:
                frame = min(start + int((time.monotonic() - began) * self.fps), self._frames[-1])
                self.go(frame)
                if frame == self._frames[-1]:
                    self.following = True
                    break
        self._button.label = "Play"

    def pause(self):
        """Stop playing."""
        self._stop.set()
        if self.playing:
            self._player.join(timeout=2.0)
