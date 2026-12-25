"""The viewer's page: the cameras with their images, points and bodies, in a
browser, through viser.

viser keeps the latest state of each element only, so a browser or a link that
cannot keep up skips updates instead of falling behind, and a page opened late
starts at the present. One port serves everything; it is open on this computer
only, so nobody else on the network can see the camera images: from another
computer, forward it over SSH. The server runs in the program that shows the
page, and ends with it.
"""
import signal
import sys

import cv2
import numpy as np
import pinocchio as pin
import viser

from rtcosmik.human_model.hand_chain import HAND_JOINTS, joint_indices

#: The port tried first; the next free one is taken when it is in use.
PORT = 8080
#: Camera images are shown this wide (px), as JPEG of this quality.
IMAGE_WIDTH, JPEG_QUALITY = 640, 80


def camera_in_world(calibration, index):
    """Camera ``index``'s axes (columns, OpenCV's: x right, y down, z ahead) and
    centre in the world, from a :class:`~rtcosmik.calibration.Calibration`."""
    R, T = calibration.projections[index][:, :3], calibration.projections[index][:, 3]
    return calibration.world_R @ R.T, calibration.world_R @ (-R.T @ T) + calibration.world_T


def wxyz(rotation):
    """A rotation matrix as viser's quaternion, w first."""
    x, y, z, w = pin.Quaternion(np.asarray(rotation, dtype=float)).coeffs()
    return (w, x, y, z)


def finite_points(positions, rgb):
    """``positions`` ((n, 3), or None for no point) without the non-finite rows,
    and each one's colour from ``rgb``: one colour (0-255), or one per position."""
    positions = np.empty((0, 3)) if positions is None else np.asarray(positions, dtype=float)
    finite = np.isfinite(positions).all(axis=1)
    rgb = np.asarray(rgb, dtype=np.uint8)
    colours = (rgb[finite] if rgb.ndim == 2 and len(rgb) == len(finite)
               else np.tile(rgb.reshape(-1, 3)[:1], (int(finite.sum()), 1)))
    return positions[finite], colours


def held_fingers(fingers, held):
    """The finger angles to draw (:data:`~rtcosmik.human_model.hand_chain.HAND_JOINTS`'
    order), a new array: ``fingers``, a frame's (``FrameResult.fingers``: NaN
    for a hand not seen, None for none), where they were seen, and elsewhere
    the ``held`` ones, the last drawn; None for none yet: straight."""
    held = np.zeros(len(HAND_JOINTS)) if held is None else np.array(held, dtype=float)
    if fingers is not None:
        seen = np.isfinite(fingers)
        held[seen] = np.asarray(fingers, dtype=float)[seen]
    return held


class Body:
    """A pinocchio model on a page under ``root``: each of its meshes once, then
    placed by :meth:`pose`. The meshes are those pinocchio loaded, already
    scaled, whatever their file format. ``rgba`` (0-1) colours it uniformly,
    translucent when alpha < 1; None keeps its own colours."""

    def __init__(self, scene, root, model, visual_model, rgba=None):
        self.model, self.data = model, model.createData()
        if model.existJointName(HAND_JOINTS[0]):     # a body with its hands' chains
            body = [name for name in list(model.names)[1:] if name not in HAND_JOINTS]
            self._body_iq = joint_indices(model, body)[0]
            self._finger_iq = joint_indices(model, HAND_JOINTS)[0]
        self.visual_model, self.placements = visual_model, pin.GeometryData(visual_model)
        self.meshes = []      # (index, handle) of the geometries that are meshes
        for index, geometry in enumerate(visual_model.geometryObjects):
            shape = geometry.geometry
            if not hasattr(shape, "tri_indices"):
                continue
            triangles = np.array([[shape.tri_indices(i)[k] for k in range(3)]
                                  for i in range(shape.num_tris)], dtype=np.uint32)
            colour = geometry.meshColor if rgba is None else rgba
            self.meshes.append((index, scene.add_mesh_simple(
                f"{root}/{geometry.name}", np.asarray(shape.vertices(), dtype=np.float32),
                triangles, color=tuple(int(round(255 * c)) for c in colour[:3]),
                opacity=None if rgba is None or rgba[3] >= 1 else float(rgba[3]))))

    def pose(self, q, fingers=None):
        """Place the body at the configuration ``q``; None hides it. On a model
        with hands (:func:`~rtcosmik.human_model.hand_chain.add_hand_chains`),
        with ``fingers``, the finger angles (``HAND_JOINTS``' order): ``q`` is
        then the body's, without the hands."""
        if q is not None and fingers is not None:
            full = pin.neutral(self.model)
            full[self._body_iq], full[self._finger_iq] = q, fingers
            q = full
        if q is not None:
            pin.forwardKinematics(self.model, self.data, np.asarray(q, dtype=float))
            pin.updateGeometryPlacements(self.model, self.data, self.visual_model,
                                         self.placements)
        for index, handle in self.meshes:
            if handle.visible != (q is not None):
                handle.visible = q is not None
            if q is not None:
                handle.position = self.placements.oMg[index].translation
                handle.wxyz = wxyz(self.placements.oMg[index].rotation)

    def remove(self):
        """Take the body off the page."""
        for _, handle in self.meshes:
            handle.remove()


def calibrated_body(scene, calibrated_model):
    """The person a :class:`~rtcosmik.pipeline.frame_pipeline.CalibratedModel`
    draws, under ``/person``: with their hands' chains when it has them."""
    if calibrated_model.hand_model is None:
        return Body(scene, "/person", calibrated_model.model, calibrated_model.visual_model)
    return Body(scene, "/person", calibrated_model.hand_model, calibrated_model.hand_visual_model)


class Page:
    """A page of its own, served until :meth:`close`.

    Args:
        camera_ids: the cameras' ids, in the order of their images.
        calibration: the run's :class:`~rtcosmik.calibration.Calibration`: the
            cameras are placed in the 3D view, with their images in the side
            panel; None shows the images alone, side by side in the window.

    Attributes:
        server: the ``viser.ViserServer``.
        web_url, port: what to open in a browser, and its port.
    """

    def __init__(self, camera_ids=(), calibration=None):
        self.camera_ids, self.calibration = list(camera_ids), calibration
        self.server = viser.ViserServer(host="127.0.0.1", port=PORT, label="RT-COSMIK",
                                        verbose=False)
        self.port = self.server.get_port()
        self.web_url = f"http://127.0.0.1:{self.port}"
        self._points = {}       # name -> (its points in the 3D view, their colours)
        self._images = {}       # camera index -> its image on the page
        scene = self.server.scene
        if self.camera_ids and calibration is None:
            scene.set_up_direction("-y")    # the images lie in the plane z = 0, faced from z < 0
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
            wxyz=wxyz(axes), position=centre)
        if index == 0:      # the page opens on what the first camera sees, from just above it
            self.server.initial_camera.position = tuple(centre - 0.3 * axes[:, 2] + [0, 0, 0.5])
            self.server.initial_camera.look_at = tuple(centre + 3.0 * axes[:, 2])

    def set_points(self, name, positions, rgb, size=0.025):
        """Draw points in 3D: (n, 3) world positions, non-finite ones left out;
        None removes them. ``rgb``: one colour (0-255), or one per point;
        ``size``: theirs, in metres."""
        points, colours = finite_points(positions, rgb)
        points = points.astype(np.float32)
        if name in self._points:
            handle = self._points[name][0]
            handle.points, handle.colors = points, colours
        else:
            handle = self.server.scene.add_point_cloud(
                f"/points/{name}", points, colours, point_size=size, point_shape="circle",
                precision="float32")
        self._points[name] = (handle, colours)

    def with_points(self, index, image, points, calibration=None):
        """Camera ``index``'s image (BGR) as shown: shrunk, in RGB, with the
        ``points`` it sees drawn on it: (positions, colours) pairs, as
        :func:`finite_points` gives them. ``calibration``: the page's by default."""
        calibration = calibration or self.calibration
        height, width = image.shape[:2]
        scale = IMAGE_WIDTH / width
        small = cv2.cvtColor(cv2.resize(image, (IMAGE_WIDTH, int(round(height * scale))),
                                        interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        if calibration is not None:
            for positions, colours in points:
                pixels, ahead = self._pixels(index, np.asarray(positions, dtype=float),
                                             calibration)
                for (u, v), colour in zip(pixels * scale, colours[ahead]):
                    if abs(u) < 1e4 and abs(v) < 1e4:
                        cv2.circle(small, (int(round(u)), int(round(v))), 3,
                                   tuple(int(c) for c in colour), -1)
        return small

    def _pixels(self, index, points, calibration=None):
        """The points in front of camera ``index``, in its image (px), and which they are."""
        calibration = calibration or self.calibration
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

    def show_image(self, index, rgb):
        """Show camera ``index``'s image, as :meth:`with_points` gives it."""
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

    def close(self):
        """Stop the server."""
        self.server.stop()


def start_page(make_page, logger):
    """The page ``make_page()`` starts, logging its URL; None when it cannot be
    started: the run goes on without a viewer, with a warning."""
    try:
        page = make_page()
    except Exception as exc:
        logger.warning("[VIZ] no viewer (%s: %s)", type(exc).__name__, exc)
        return None
    logger.info("[VIZ] viewer at %s (from another computer, forward port %d)",
                page.web_url, page.port)
    return page


def keep_open(page):
    """From a terminal, keep the page open until Enter (or Ctrl-C), to look
    back through the run; without one, return at once."""
    if not sys.stdin.isatty():
        return
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        input(f"\nThe viewer stays open at {page.web_url}\npress Enter to close it. ")
    except (EOFError, KeyboardInterrupt):
        pass
