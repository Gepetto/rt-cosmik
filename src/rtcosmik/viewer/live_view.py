"""The live viewer: where the person is now, in a browser, through viser.

The page always shows the present: viser keeps the latest state of each element
only, so a browser or a link that cannot keep up skips updates instead of
falling behind, and one opened in the middle of a session starts at the current
frame. One port serves everything; it is open on this computer only, so nobody
else on the network can see the camera images: from another computer, forward
it over SSH.
"""
import time as clock

import cv2
import numpy as np
import pinocchio as pin
import viser

from rtcosmik.viewer.comfi_scene import IMAGE_WIDTH, JPEG_QUALITY, camera_in_world

#: The port tried first; the next free one is taken when it is in use.
PORT = 8080
LANDMARKS_RGB = (230, 38, 38)


class LivePage:
    """A page showing the cameras, their images and points, always the newest.

    Args:
        camera_ids: the cameras' ids, in the order of their images.
        calibration: the run's :class:`~rtcosmik.calibration.Calibration`: the
            cameras are placed in the 3D view, with their images in the side
            panel; None shows the images alone, side by side in the window.
        images_per_s: the most camera images shown a second, with the points
            drawn on them; the rest is sent for every frame.

    Attributes:
        web_url: what to open in a browser.
    """

    def __init__(self, camera_ids, calibration=None, images_per_s=10):
        self.camera_ids, self.calibration = list(camera_ids), calibration
        self._image_period, self._images_due = 1.0 / images_per_s, -np.inf
        self.server = viser.ViserServer(host="127.0.0.1", port=PORT, label="RT-COSMIK",
                                        verbose=False)
        self.port = self.server.get_port()
        self.web_url = f"http://127.0.0.1:{self.port}"
        self._points = {}       # name -> (its points in the 3D view, or None, and their colours)
        self._images = {}       # camera index -> its image on the page
        self._captured = self.server.gui.add_text("captured (UTC)", "", disabled=True)
        scene = self.server.scene
        if calibration is None:     # the images lie in the plane z = 0, faced from z < 0
            scene.set_up_direction("-y")
            return
        scene.set_up_direction("+z")
        scene.add_grid("/grid", width=10.0, height=10.0)
        scene.add_frame("/world", axes_length=0.3, axes_radius=0.01)
        for index in range(len(self.camera_ids)):
            self._draw_camera(index)

    def _draw_camera(self, index):
        axes, centre = camera_in_world(self.calibration, index)
        K = np.asarray(self.calibration.intrinsics[index], dtype=float)
        # The principal point is close to the image's centre: half the size.
        self.server.scene.add_camera_frustum(
            f"/cameras/camera_{self.camera_ids[index]}", fov=2 * np.arctan2(K[1, 2], K[1, 1]),
            aspect=K[0, 2] / K[1, 2], scale=0.15, thickness=0.004,
            wxyz=_wxyz(axes), position=centre)
        if index == 0:      # the page opens on what the first camera sees, from behind it
            self.server.initial_camera.position = tuple(centre - 1.0 * axes[:, 2])
            self.server.initial_camera.look_at = tuple(centre + 3.0 * axes[:, 2])

    def set_points(self, name, positions, rgb, size=0.025):
        """Draw points: (n, 3) world positions, non-finite ones left out, in 3D
        and on the next images shown; None removes them. ``rgb``: one colour
        (0-255), or one per point; ``size``: theirs, in metres."""
        positions = np.empty((0, 3)) if positions is None else np.asarray(positions, dtype=float)
        seen = np.isfinite(positions).all(axis=1)
        rgb = np.asarray(rgb, dtype=np.uint8)
        colours = rgb[seen] if rgb.ndim == 2 and len(rgb) == len(seen) else np.tile(
            rgb.reshape(-1, 3)[:1], (int(seen.sum()), 1))
        points = positions[seen].astype(np.float32)
        handle = self._points[name][0] if name in self._points else None
        if handle is None:
            handle = self.server.scene.add_point_cloud(
                f"/points/{name}", points, colours, point_size=size, point_shape="circle",
                precision="float32")
        else:
            handle.points, handle.colors = points, colours
        self._points[name] = (handle, colours)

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
        for index, image in enumerate(images):
            if image is not None:
                self._show_image(index, self._with_points(index, image))

    def _with_points(self, index, image):
        """The image as shown: shrunk, RGB, with the points the camera sees."""
        height, width = image.shape[:2]
        scale = IMAGE_WIDTH / width
        small = cv2.cvtColor(cv2.resize(image, (IMAGE_WIDTH, int(round(height * scale))),
                                        interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        if self.calibration is not None:
            for handle, colours in self._points.values():
                pixels, ahead = self._pixels(index, np.asarray(handle.points, dtype=float))
                for (u, v), colour in zip(pixels * scale, colours[ahead]):
                    if abs(u) < 1e4 and abs(v) < 1e4:
                        cv2.circle(small, (int(round(u)), int(round(v))), 3,
                                   tuple(int(c) for c in colour), -1)
        return small

    def _show_image(self, index, rgb):
        if index in self._images:
            self._images[index].image = rgb
        elif self.calibration is None:
            self._images[index] = self._add_side_by_side(index, rgb)
        else:
            self._images[index] = self.server.gui.add_image(
                rgb, label=f"camera {self.camera_ids[index]}", jpeg_quality=JPEG_QUALITY)

    def _add_side_by_side(self, index, rgb):
        """Place a camera's image beside the others, two in a row, each 1 wide."""
        gap, height = 0.02, rgb.shape[0] / rgb.shape[1]
        columns, rows = min(len(self.camera_ids), 2), (len(self.camera_ids) + 1) // 2
        x, y = index % 2 * (1 + gap), index // 2 * (height + 0.08)
        middle = ((columns - 1) * (1 + gap) / 2, (rows - 1) * (height + 0.08) / 2)
        if not self._images:
            # Far enough to see them all in a window twice as wide as high.
            distance = 0.75 * max(rows * (height + 0.08), columns / 2)
            self.server.initial_camera.position = (*middle, -distance)
            self.server.initial_camera.look_at = (*middle, 0.0)
        scene = self.server.scene
        scene.add_label(f"/names/{index}", f"camera {self.camera_ids[index]}",
                        position=(x, y - height / 2 - 0.02, 0.0))
        return scene.add_image(f"/images/{index}", rgb, render_width=1.0, render_height=height,
                               jpeg_quality=JPEG_QUALITY, position=(x, y, 0.0))

    def _pixels(self, index, points):
        """The points in front of camera ``index``, in its image (px), and which they are."""
        calibration = self.calibration
        reference = (points - calibration.world_T) @ calibration.world_R
        R, T = calibration.projections[index][:, :3], calibration.projections[index][:, 3]
        ahead = (reference @ R.T + T)[:, 2] > 0
        if not ahead.any():
            return np.empty((0, 2)), ahead
        distortion = None if calibration.distortions is None else calibration.distortions[index]
        pixels, _ = cv2.projectPoints(
            reference[ahead], cv2.Rodrigues(np.asarray(R, dtype=float))[0],
            np.asarray(T, dtype=float), np.asarray(calibration.intrinsics[index], dtype=float),
            None if distortion is None else np.asarray(distortion, dtype=float))
        return pixels.reshape(-1, 2), ahead

    def close(self):
        """Stop the server."""
        self.server.stop()


class LiveView(LivePage):
    """The page of a live session: the person too, their status and REBA score.

    Args:
        calibration, images_per_s: as :class:`LivePage` takes them.
    """

    def __init__(self, calibration, images_per_s=10):
        cameras = calibration.cameras
        super().__init__(range(calibration.num_cameras) if cameras is None else cameras,
                         calibration, images_per_s)
        self._person = None     # the calibrated model, and its meshes: [(index, handle)]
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
                self._draw_person(result.calibrated_model)
            # A lost frame: the last person is not left on the page as if measured.
            self._show_person(result.q)
            self.set_points("landmarks", result.markers, LANDMARKS_RGB)
        self.show_images(images, captured)

    def _draw_person(self, calibrated):
        for _, handle in (self._person or (None, None, None, []))[3]:
            handle.remove()
        model, visual_model = calibrated.model, calibrated.visual_model
        meshes = []
        for index, geometry in enumerate(visual_model.geometryObjects):
            shape = geometry.geometry
            if not hasattr(shape, "tri_indices"):
                continue
            triangles = np.array([[shape.tri_indices(i)[k] for k in range(3)]
                                  for i in range(shape.num_tris)], dtype=np.uint32)
            meshes.append((index, self.server.scene.add_mesh_simple(
                f"/person/{geometry.name}", np.asarray(shape.vertices(), dtype=np.float32),
                triangles, color=tuple(int(round(255 * c)) for c in geometry.meshColor[:3]))))
        self._person = (model, model.createData(), visual_model, meshes,
                        pin.GeometryData(visual_model))

    def _show_person(self, q):
        if self._person is None:
            return
        model, data, visual_model, meshes, placements = self._person
        if q is not None:
            pin.forwardKinematics(model, data, np.asarray(q, dtype=float))
            pin.updateGeometryPlacements(model, data, visual_model, placements)
        for index, handle in meshes:
            if handle.visible != (q is not None):
                handle.visible = q is not None
            if q is not None:
                handle.position = placements.oMg[index].translation
                handle.wxyz = _wxyz(placements.oMg[index].rotation)


def _wxyz(rotation):
    x, y, z, w = pin.Quaternion(np.asarray(rotation, dtype=float)).coeffs()
    return (w, x, y, z)


def start_page(make_page, logger):
    """The page ``make_page()`` starts, logging its URL; None when it cannot be
    started: the session goes on without a viewer, with a warning."""
    try:
        page = make_page()
    except Exception as exc:
        logger.warning("[VIZ] no viewer (%s: %s)", type(exc).__name__, exc)
        return None
    logger.info("[VIZ] viewer at %s (from another computer, forward port %d)",
                page.web_url, page.port)
    return page
