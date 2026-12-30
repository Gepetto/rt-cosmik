"""What the viewer shows of an offline run: the person in the trial's room, the
cameras with their images, and plots of the REBA score, the frames' status and
the joint angles, with a slider to look back through the run.
"""
from dataclasses import dataclass
import time

import cv2
import numpy as np
from viser import uplot

from rtcosmik.viewer.comfi_scene import Room
from rtcosmik.viewer.live_view import HANDS_RGB, HANDS_SIZE, LANDMARKS_RGB, body_points, hand_points
from rtcosmik.viewer.page import JPEG_QUALITY, Page, calibrated_body, finite_points, held_fingers
from rtcosmik.viewer.timeline import Timeline

#: Each frame's status, as plotted.
STATUS_CODES = {"CALIBRATING": 0, "TRACKING": 1, "DEGRADED": 2, "LOST": 3}
#: The images kept a second: every one would take about 300 MB a minute with four cameras.
IMAGES_PER_S = 10
#: The plots are drawn anew this often (s), with at most this many points a line.
PLOT_PERIOD, PLOT_POINTS = 1.0, 1000
LINES = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
         "#bcbd22", "#17becf")


def add_plot(gui, title, names, colours=LINES, height=170):
    """A line plot over time (s), empty: one line per name. Fill it with
    :func:`plot`."""
    return gui.add_uplot(
        (np.zeros(1), *[np.zeros(1) for _ in names]),
        (uplot.Series(label="time (s)"),
         *[uplot.Series(label=name, stroke=colours[i % len(colours)], width=1.5)
           for i, name in enumerate(names)]),
        title=title, scales={"x": uplot.Scale(time=False)}, height=height,
        legend=uplot.Legend(show=False))


def plot(handle, times, values):
    """Draw ``values`` ((n,) or (n, lines), NaN for none) at ``times``, thinned to
    PLOT_POINTS."""
    step = len(times) // PLOT_POINTS + 1
    times, values = np.asarray(times, float)[::step], np.asarray(values, float)[::step]
    handle.data = (times, *values.reshape(len(times), -1).T)
    finite = values[np.isfinite(values)]
    if len(finite):         # the page cannot find the range of a line with a NaN itself
        low, high = float(finite.min()), float(finite.max())
        margin = 0.05 * (high - low) or 1.0
        handle.scales = {"x": uplot.Scale(time=False),
                         "y": uplot.Scale(range=(low - margin, high + margin))}


@dataclass
class _State:
    """What a frame's drawing needs."""
    status: str
    q: np.ndarray
    markers: np.ndarray
    reba: float
    images: dict        # camera index -> JPEG, the newest at that frame
    hands: np.ndarray = None    # (42, 3), or None for a frame without hands
    fingers: np.ndarray = None  # the finger angles drawn, None for a body without hands


class RunView(Page):
    """The page of an offline run; :meth:`show` takes each processed frame, in order.

    Args:
        joint_names: the names of q's entries (``settings.joint_angles_names``):
            the free flyer's 7, then the joint angles, in radians.
        fs: the frame rate.
        calibration: the run's :class:`~rtcosmik.calibration.Calibration`.
        assets: the trial's :class:`~rtcosmik.viewer.comfi_scene.TrialAssets`,
            or None for a bare floor.
    """

    def __init__(self, joint_names, fs, calibration=None, assets=None):
        cameras = [] if calibration is None else (
            calibration.cameras or range(calibration.num_cameras))
        super().__init__(cameras, calibration)
        self.fs = fs
        self.person = None
        self._fingers = None        # those drawn, with hands (held_fingers)
        self.room = Room(self.server.scene, assets, calibration)
        self._newest, self._images_due = {}, 0.0      # images: camera index -> JPEG
        self._shown = None                            # the images on the page
        self._times, self._status_codes, self._scores, self._angles = [], [], [], []
        self._plotted = time.monotonic()
        gui = self.server.gui
        self.timeline = Timeline(self, fs, self._draw)
        self._status = gui.add_text("status", "", disabled=True)
        self._reba = gui.add_text("REBA", "", disabled=True)
        self._joints = len(joint_names) - 7
        panel = gui.add_panel()
        with panel.add_tab("Plots"):
            self.plots = {
                "reba": add_plot(gui, "REBA score", ["REBA"]),
                "status": add_plot(gui, "0 calibrating, 1 tracking, 2 degraded, 3 lost",
                                   ["status"]),
                "joint_angles": add_plot(gui, "joint angles (deg)",
                                         [name.split("[")[0] for name in joint_names[7:]],
                                         height=260)}
        panel.dock_left()
        panel.set_width(360)

    def show(self, frame, result, images=None):
        """Show one frame, counted from the run's first: its
        :class:`~rtcosmik.pipeline.frame_pipeline.FrameResult`, and the camera
        images it was computed from (BGR, in the calibration's order)."""
        if result.calibrated_model is not None:
            if self.person is not None:
                self.person.remove()
            self.person = calibrated_body(self.server.scene, result.calibrated_model)
            self._fingers = None if result.calibrated_model.hand_model is None else held_fingers(None, None)
        if self._fingers is not None:
            self._fingers = held_fingers(result.fingers, self._fingers)
        seconds, landmarks = frame / self.fs, body_points(result.markers, result.hands)
        if images is not None and seconds >= self._images_due:
            self._images_due = seconds + 1.0 / IMAGES_PER_S - 0.5 / self.fs
            points = [finite_points(landmarks, LANDMARKS_RGB),
                      finite_points(hand_points(result.hands), HANDS_RGB)]
            self._newest = {index: _jpeg(self.with_points(index, image, points))
                            for index, image in enumerate(images) if image is not None}
        reba = np.nan if result.reba is None else float(result.reba["reba"])
        self._times.append(seconds)
        self._status_codes.append(STATUS_CODES[result.status.name])
        self._scores.append(reba)
        self._angles.append(np.full(self._joints, np.nan) if result.q is None
                            else np.degrees(np.asarray(result.q[7:], dtype=float)))
        self.timeline.add(frame, _State(result.status.name.lower(), result.q, landmarks,
                                        reba, self._newest, hand_points(result.hands),
                                        self._fingers))
        if time.monotonic() - self._plotted > PLOT_PERIOD:
            self.draw_plots()

    def _draw(self, frame, state):
        # Landmarks, body and robot move together on the page.
        with self.server.atomic():
            self._status.value = state.status
            self._reba.value = "" if np.isnan(state.reba) else f"{state.reba:.0f}"
            # A lost frame: the last person is not left on the page as if measured.
            if self.person is not None:
                self.person.pose(state.q, state.fingers)
            self.set_points("landmarks", state.markers, LANDMARKS_RGB)
            # Once a frame had hands; a run without them shows what it did before.
            if state.hands is not None or "hands" in self._points:
                self.set_points("hands", state.hands, HANDS_RGB, HANDS_SIZE)
            self.room.show(frame)
        if state.images is not self._shown:
            self._shown = state.images
            for index, jpeg in state.images.items():
                self.show_image(index, cv2.cvtColor(cv2.imdecode(jpeg, cv2.IMREAD_COLOR),
                                                    cv2.COLOR_BGR2RGB))

    def draw_plots(self):
        """Draw the plots up to the last frame shown; at the end of a run, the whole of it."""
        if not self._times:
            return
        plot(self.plots["reba"], self._times, self._scores)
        plot(self.plots["status"], self._times, self._status_codes)
        plot(self.plots["joint_angles"], self._times, self._angles)
        self._plotted = time.monotonic()

    def close(self):
        """Stop the server."""
        self.timeline.pause()
        super().close()


def _jpeg(rgb):
    return cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1]
