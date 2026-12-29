"""The live viewer: where the person is now. The page always shows the present."""
import time as clock

import numpy as np

from rtcosmik.config_loader import settings
from rtcosmik.viewer.page import Page, calibrated_body, held_fingers, wxyz

LANDMARKS_RGB = (230, 38, 38)
#: The hands' joints (FrameResult.hands): smaller than the landmarks, being a
#: few centimetres apart.
HANDS_RGB, HANDS_SIZE = (38, 120, 230), 0.01
#: The close-up of the hands: from how far (m), and how long it takes to follow them (s).
CLOSE_UP, FOLLOWS = 0.4, 0.3
#: A worn camera and the marker that locates it.
WORN_RGB = (255, 130, 0)
#: Shown until the marker is placed: often it is in a fixed camera's image, but cut.
PLACE_MARKER = ("**The worn camera is not used yet.** Lay the marker where a fixed camera sees it "
                "whole, its white border too, and leave it still.")


def hand_points(hands):
    """A frame's hand joints, (42, 3) in the world frame, or None without hands."""
    return None if hands is None else hands.points


def body_points(markers, hands):
    """The landmarks to draw, (J, 3) in the world frame, or None: without the body's
    three of a hand whose own joints are seen (``hands``), which they would cover."""
    points = hand_points(hands)
    if markers is None or points is None:
        return markers
    shown = np.array(markers, dtype=float)
    for side, joints in (("R", points[:21]), ("L", points[21:])):
        if np.isfinite(joints).all():
            shown[[settings.marker_names.index(side + name) for name in ("THU", "MID", "PIN")]] = np.nan
    return shown


#: What makes a browser's point of view, in the order it is set: moving it moves ``look_at``.
_VIEW = ("fov", "up_direction", "position", "look_at")


def _look(camera, **view):
    """Give a browser's ``camera`` the point of view ``view`` (:data:`_VIEW`)."""
    for name in _VIEW:
        if name in view:
            setattr(camera, name, view[name])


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

    def show_images(self, images, captured, worn=None):
        """Show the camera images (BGR, in the cameras' order; None for a camera
        without one, whose last image stays), captured at ``captured`` (seconds
        since the epoch), with the points on them; unless it is too soon after
        the last ones shown. ``worn``: a worn camera's
        :class:`~rtcosmik.calibration.worn_camera.WornView`, shown last."""
        if captured < self._images_due:
            return
        self._images_due = captured + self._image_period - 0.0125     # half a frame at 40 fps
        self._captured.value = clock.strftime("%H:%M:%S", clock.gmtime(captured)) + (
            f".{int(captured % 1 * 10)}")
        points = [(handle.points, colours) for handle, colours in self._points.values()]
        for index, image in enumerate(images):
            if image is not None:
                self.show_image(index, self.with_points(index, image, points))
        if worn is not None:
            index = self.calibration.num_cameras
            located = None if worn.pose is None else self.calibration.with_camera(
                worn.camera_matrix, worn.dist_coeffs, worn.pose)
            self.show_image(index, self.with_points(
                index, worn.image, [] if located is None else points, located))


class LiveView(LivePage):
    """The page of a live session: the person too, their status and REBA score.

    Args:
        calibration, images_per_s: as :class:`LivePage` takes them.
        worn_matrix: the camera matrix of the camera the person wears, None
            without one.
    """

    def __init__(self, calibration, images_per_s=10, worn_matrix=None):
        cameras = calibration.cameras
        super().__init__(range(calibration.num_cameras) if cameras is None else cameras,
                         calibration, images_per_s)
        self.person = None      # the calibrated model's Body
        self._fingers = None    # its finger angles drawn, with hands (held_fingers)
        self._status = self.server.gui.add_text("status", "waiting for a person", disabled=True)
        self._reba = self.server.gui.add_text("REBA", "", disabled=True)
        self._close_up = None   # the box that asks for it: from the worn camera, or once a frame had hands
        self._looked_at = None  # what it looks at, and when that was
        self._before = {}       # client id -> its point of view before (_VIEW)
        self._worn = None       # the worn camera, with one
        if worn_matrix is not None:
            self.camera_ids.append("worn")       # its image's label; it is no fixed camera
            self._worn_status = self.server.gui.add_text("worn camera", "", disabled=True)
            self._worn_help = self.server.gui.add_markdown(PLACE_MARKER)
            self._worn = self.server.scene.add_camera_frustum(
                "/cameras/worn", fov=2 * np.arctan2(worn_matrix[1, 2], worn_matrix[1, 1]),
                aspect=worn_matrix[0, 2] / worn_matrix[1, 2], scale=0.10, thickness=0.004,
                color=WORN_RGB, visible=False)
            self._worn_matrix = worn_matrix
            self._close_up = self.server.gui.add_checkbox("seen from the worn camera", False)
            self._show_scene = self.server.gui.add_checkbox("worn camera's scene", True)
            self._scene = self.server.scene.add_point_cloud(
                "/scene", np.zeros((0, 3), np.float32), WORN_RGB, point_size=0.004,
                precision="float32", visible=False)
            side = settings.wand_marker_size
            self._marker = self.server.scene.add_box(
                "/marker", color=WORN_RGB, dimensions=(side, side, 0.004), visible=False)

    def show(self, result, images, captured, worn=None, marker=None):
        """Show one frame: its :class:`~rtcosmik.pipeline.frame_pipeline.FrameResult`,
        the camera images it was computed from (BGR, in the calibration's
        order), and when it was captured, in seconds since the epoch. With a worn
        camera, its :class:`~rtcosmik.calibration.worn_camera.WornView`, None
        when it gave no image, and the marker where it lies, None until placed."""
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
            self.set_points("landmarks", body_points(result.markers, result.hands), LANDMARKS_RGB)
            # Once a frame had hands; a run without them shows what it did before.
            if result.hands is not None or "hands" in self._points:
                self.set_points("hands", hand_points(result.hands), HANDS_RGB, HANDS_SIZE)
            if self._worn is not None:
                self._place_worn(worn, marker)
        self._look_closer(hand_points(result.hands), None if worn is None else worn.pose, captured)
        self.show_images(images, captured, worn)

    def _look_closer(self, points, worn_pose, captured):
        """With its box ticked, every browser's point of view is the worn camera's, or
        without one a close-up that follows the hands (``points``, :func:`hand_points`)
        and turns and zooms with the mouse. Unticked, it goes back to where it was."""
        if self._close_up is None:
            if points is None:
                return
            self._close_up = self.server.gui.add_checkbox("close-up of the hands", False,
                                                          order=self._reba.order + 0.5)
        clients = self.server.get_clients()
        if not self._close_up.value:
            for client, before in self._before.items():
                if client in clients:
                    _look(clients[client].camera, **before)
            self._before, self._looked_at = {}, None
            return
        new = [client for client in clients if client not in self._before]
        self._before.update({client: {name: np.copy(getattr(clients[client].camera, name)) for name in _VIEW}
                             for client in new})
        if self._worn is not None:
            if worn_pose is not None:
                R, centre, K = worn_pose[:, :3], -worn_pose[:, :3].T @ worn_pose[:, 3], self._worn_matrix
                for handle in clients.values():
                    _look(handle.camera, fov=2 * np.arctan2(K[1, 2], K[1, 1]), up_direction=-R[1],
                          position=centre, look_at=centre + CLOSE_UP * R[2])
            return
        seen = [] if points is None else [hand.mean(axis=0) for hand in (points[:21], points[21:])
                                          if np.isfinite(hand).all()]
        if seen:
            middle = np.mean(seen, axis=0)
            if self._looked_at is not None:
                last, then = self._looked_at
                middle = last + (middle - last) * (1 - np.exp(-max(captured - then, 0.0) / FOLLOWS))
            self._looked_at = middle, captured
        if self._looked_at is None:
            return
        for client, handle in clients.items():
            away = np.subtract(handle.camera.position, handle.camera.look_at)    # as the mouse left it
            if client in new:
                away *= CLOSE_UP / np.linalg.norm(away)
            _look(handle.camera, position=self._looked_at[0] + away, look_at=self._looked_at[0])

    def _place_worn(self, worn, marker):
        """The worn camera, the scene it is followed by and the marker where they are;
        hidden when not known."""
        pose = None if worn is None else worn.pose
        self._worn_status.value = (
            "no image" if worn is None
            else {"marker": "located by the marker", "scene": "followed by the scene"}[worn.by]
            if pose is not None
            else "marker not placed yet" if marker is None else "lost: show it the marker")
        self._worn.visible = pose is not None and not self._close_up.value     # not from inside it
        self._marker.visible = marker is not None
        self._worn_help.visible = marker is None
        if pose is not None:
            self._worn.wxyz, self._worn.position = wxyz(pose[:, :3].T), -pose[:, :3].T @ pose[:, 3]
        scene = None if worn is None else worn.scene
        self._scene.visible = self._show_scene.value and scene is not None and len(scene) > 0
        if self._scene.visible and not np.array_equal(self._scene.points, scene.astype(np.float32)):
            self._scene.points = scene.astype(np.float32)
        if marker is not None:
            self._marker.wxyz, self._marker.position = wxyz(marker.R), marker.t
