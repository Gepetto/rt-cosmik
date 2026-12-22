"""The live viewer: where the person is now. The page always shows the present."""
import time as clock

import numpy as np

from rtcosmik.viewer.page import Page, calibrated_body, held_fingers

LANDMARKS_RGB = (230, 38, 38)
#: The hands' joints (FrameResult.hands): smaller than the landmarks, being a
#: few centimetres apart.
HANDS_RGB, HANDS_SIZE = (38, 120, 230), 0.01


def hand_points(hands):
    """A frame's hand joints, (42, 3) in the world frame, or None without hands."""
    return None if hands is None else hands.points


class LivePage(Page):
    """A page showing the cameras, their images and points, always the newest.

    Args:
        camera_ids, calibration: as :class:`~rtcosmik.viewer.page.Page` takes them.
        images_per_s: the most camera images shown a second, with the points
            drawn on them; the rest is sent for every frame.
    """

    def __init__(self, camera_ids, calibration=None, images_per_s=10):
        super().__init__(camera_ids, calibration)
        self._image_period, self._images_due = 1.0 / images_per_s, -np.inf
        self._captured = self.server.gui.add_text("captured (UTC)", "", disabled=True)

    def show_images(self, images, captured):
        """Show the camera images (BGR, in the cameras' order; None for a camera
        without one, whose last image stays), captured at ``captured`` (seconds
        since the epoch), with the points on them; unless it is too soon after
        the last ones shown."""
        if captured < self._images_due:
            return
        self._images_due = captured + self._image_period - 0.0125     # half a frame at 40 fps
        self._captured.value = clock.strftime("%H:%M:%S", clock.gmtime(captured)) + (
            f".{int(captured % 1 * 10)}")
        points = [(handle.points, colours) for handle, colours in self._points.values()]
        for index, image in enumerate(images):
            if image is not None:
                self.show_image(index, self.with_points(index, image, points))


class LiveView(LivePage):
    """The page of a live session: the person too, their status and REBA score.

    Args:
        calibration, images_per_s: as :class:`LivePage` takes them.
    """

    def __init__(self, calibration, images_per_s=10):
        cameras = calibration.cameras
        super().__init__(range(calibration.num_cameras) if cameras is None else cameras,
                         calibration, images_per_s)
        self.person = None      # the calibrated model's Body
        self._fingers = None    # its finger angles drawn, with hands (held_fingers)
        self._status = self.server.gui.add_text("status", "waiting for a person", disabled=True)
        self._reba = self.server.gui.add_text("REBA", "", disabled=True)

    def show(self, result, images, captured):
        """Show one frame: its :class:`~rtcosmik.pipeline.frame_pipeline.FrameResult`,
        the camera images it was computed from (BGR, in the calibration's
        order), and when it was captured, in seconds since the epoch."""
        # Landmarks and body move together on the page.
        with self.server.atomic():
            self._status.value = result.status.name.lower()
            self._reba.value = "" if result.reba is None else str(result.reba["reba"])
            if result.calibrated_model is not None:
                if self.person is not None:
                    self.person.remove()
                self.person = calibrated_body(self.server.scene, result.calibrated_model)
                self._fingers = (None if result.calibrated_model.hand_model is None
                                 else held_fingers(None, None))
            if self._fingers is not None:
                self._fingers = held_fingers(result.fingers, self._fingers)
            # A lost frame: the last person is not left on the page as if measured.
            if self.person is not None:
                self.person.pose(result.q, self._fingers)
            self.set_points("landmarks", result.markers, LANDMARKS_RGB)
            # Once a frame had hands; a run without them shows what it did before.
            if result.hands is not None or "hands" in self._points:
                self.set_points("hands", hand_points(result.hands), HANDS_RGB, HANDS_SIZE)
        self.show_images(images, captured)
