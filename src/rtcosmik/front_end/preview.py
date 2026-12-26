"""Previews of a rig in the viewer, to check it before a session.

As a mode says (:data:`MODES`): ``"images"``, every camera's image
(``run_cameras.py``); ``"landmarks"``, each view with the pose estimator's
landmarks and tracked box drawn over it (``run_pose_estimation.py``);
``"fused"``, the views fused into 3D points, coloured by side and projected
into the images, beside the reference camera's own (``run_triangulation.py``).

:class:`Preview` draws one set of frames, the same way live and offline. Live,
:class:`PreviewProcess` reads the cameras as the pipeline does
(:class:`~rtcosmik.camera.camera.NewestFrames`): a camera that stops is left
out once it is offline, and the preview goes on with the others.
:func:`preview_live` and :func:`preview_offline` run a whole preview for the
scripts.
"""
import logging
import time
from multiprocessing import Process

import numpy as np

from rtcosmik.camera.camera import NewestFrames
from rtcosmik.utils.mp_utils import StopRequest
from rtcosmik.viewer.live_view import LivePage
from rtcosmik.viewer.page import keep_open, start_page

LOGGER = logging.getLogger(__name__)

MODES = ("images", "landmarks", "fused")
#: The fused points' colours by side; the arms' medial points stand out.
MIDLINE, RIGHT, LEFT, MEDIAL = (25, 102, 255), (0, 204, 0), (230, 25, 25), (0, 0, 0)
MEDIAL_NAMES = ("RMELB", "RMWRI", "LMELB", "LMWRI")
#: The reference camera's own landmarks, beside the fused ones.
REFERENCE_RGB = (255, 153, 0)


def side_colours(marker_names):
    """Each landmark's colour: right side, left side, midline, or medial arm point."""
    return np.array([MEDIAL if name in MEDIAL_NAMES
                     else RIGHT if name.startswith(("R", "right_"))
                     else LEFT if name.startswith(("L", "left_"))
                     else MIDLINE for name in marker_names])


class Preview:
    """Show sets of frames on a page of its own, as ``mode`` says; the same live and offline.

    Args:
        mode: one of :data:`MODES`.
        camera_ids: the cameras' ids, in the order of the frames.
        calibration: the rig's :class:`~rtcosmik.calibration.Calibration`, for
            ``"fused"``: the cameras are placed in 3D.
        front_end: the pose estimator, as
            :class:`~rtcosmik.front_end.estimator.EstimatorFrontEnd`, for
            ``"landmarks"`` and ``"fused"``.
        settings: the settings, for ``"fused"`` (the landmarks and the fusion rule).
    """

    def __init__(self, mode, camera_ids, calibration=None, front_end=None, settings=None):
        if mode not in MODES:
            raise ValueError(f"preview mode {mode!r}: one of {MODES}")
        self.mode, self.front_end = mode, front_end
        self.camera_ids = list(camera_ids)
        fused = mode == "fused"
        if fused:
            from rtcosmik.fusion import Fusion
            self.calibration = calibration
            self.fusion = Fusion(calibration, len(settings.marker_names), settings.fusion)
            self.colours = side_colours(settings.marker_names)
        self.page = LivePage(self.camera_ids, calibration if fused else None)
        self.web_url, self.port = self.page.web_url, self.page.port

    def show(self, frames, captured):
        """Show one set of frames (BGR, None for a camera without one), captured
        at ``captured`` (s since the epoch)."""
        if self.mode == "images":
            self.page.show_images(frames, captured)
            return
        # As FramePipeline does: a camera without an image is a black one.
        shape = next(image.shape for image in frames if image is not None)
        filled = [np.zeros(shape, np.uint8) if image is None else image for image in frames]
        views, _ = self.front_end(filled)
        if self.mode == "landmarks":
            drawn = self.front_end.draw(filled)
            self.page.show_images([None if image is None else shown
                                   for image, shown in zip(frames, drawn)], captured)
            return
        offline = tuple(i for i, image in enumerate(frames) if image is None)
        fused = self.fusion(views, offline=offline)
        # The reference camera's own landmarks, beside the fused ones.
        own = views.poses3d[0] if fused.views and 0 not in offline else None
        if own is not None:
            own = np.asarray(own) @ self.calibration.world_R.T + self.calibration.world_T
        with self.page.server.atomic():
            # Smaller, and under the fused ones in the images.
            self.page.set_points(f"camera_{self.camera_ids[0]}", own, REFERENCE_RGB, size=0.012)
            self.page.set_points("fused", fused.points if fused.views else None, self.colours,
                                 size=0.03)
        self.page.show_images(frames, captured)

    def close(self):
        """Stop the page's server."""
        self.page.close()


def show_newest(reader, preview):
    """Draw the newest set of a live rig's frames (a :class:`NewestFrames`), if
    there is one; whether one was drawn."""
    frame_set = reader.read()
    if frame_set is None:
        return False
    preview.show(frame_set.frames, frame_set.captured)
    return True


class PreviewProcess(Process):
    """A live preview of the rig, on a page it serves.

    Args:
        settings: the RT-COSMIK settings object.
        mode, camera_ids, calibration: as :class:`Preview` takes them.
        frame_counters, camera_buffers, camera_locks, timestamp_buffers: the
            camera processes' shared memory, one entry per camera (see
            :func:`~rtcosmik.utils.mp_utils.create_camera_shared_ressources`).
        stop_event: set to stop the process.
        frame_shape: ``(height, width, 3)`` of the images.
        logger: optional logger.
    """

    def __init__(self, settings, mode, camera_ids, frame_counters, camera_buffers, camera_locks,
                 timestamp_buffers, stop_event, frame_shape, calibration=None, logger=None):
        super().__init__(name="preview")
        self.settings, self.mode, self.camera_ids = settings, mode, list(camera_ids)
        self.shared = (frame_counters, camera_buffers, camera_locks, timestamp_buffers)
        self.stop_event, self.frame_shape = stop_event, frame_shape
        self.calibration = calibration
        self.logger = logger or LOGGER

    def run(self):
        """Draw the newest frames until the session stops
        (:class:`~rtcosmik.utils.mp_utils.StopRequest`)."""
        front_end = None
        if self.mode != "images":
            from rtcosmik.front_end.estimator import EstimatorFrontEnd
            front_end = EstimatorFrontEnd(self.settings, self.calibration.intrinsics,
                                          image_size=(self.frame_shape[1], self.frame_shape[0]))
        # Only now is there anything to finish before ending: until here a stop
        # ends the loading at once.
        should_stop = StopRequest(self.stop_event)
        preview = start_page(lambda: Preview(self.mode, self.camera_ids, self.calibration,
                                             front_end, self.settings), self.logger)
        if preview is None:
            raise SystemExit(1)
        reader = NewestFrames(*self.shared, self.frame_shape, logger=self.logger)
        try:
            while not should_stop():
                if not show_newest(reader, preview):
                    time.sleep(0.001)
        finally:
            preview.close()
            self.logger.info("[INFO] Preview process terminated")


def preview_live(settings, mode, camera_ids, devices, calibration=None, logger=LOGGER):
    """Run a live preview on the cameras ``camera_ids``, read from the v4l2
    ``devices`` (indices), until Ctrl-C. Returns the session's exit status (1
    without a viewer)."""
    from rtcosmik.camera.camera import Camera
    from rtcosmik.utils.mp_utils import create_camera_shared_ressources, run_session
    shape = (settings.height, settings.width, 3)
    buffers, stamps, locks, counters, barrier, stop_event = \
        create_camera_shared_ressources(len(camera_ids), shape)
    cameras = [Camera(camera_id, buffers[i], stamps[i], locks[i], counters[i], barrier,
                      stop_event, shape, settings.fs, settings.fourcc,
                      source=f"/dev/video{devices[i]}")
               for i, camera_id in enumerate(camera_ids)]
    preview = PreviewProcess(settings, mode, camera_ids, counters, buffers, locks, stamps,
                             stop_event, shape, calibration, logger=logger)
    return run_session(cameras + [preview], stop_event, barrier, logger=logger)


def preview_offline(settings, mode, camera_ids, video_paths, calibration=None, logger=LOGGER):
    """Run a preview over one recorded trial's videos (in ``camera_ids``' order);
    from a terminal, the viewer then stays open until Enter. Returns the exit
    status: 0, 130 when interrupted, 1 without a viewer."""
    from rtcosmik.utils.VideoReader import OfflineVideoSource
    status, source, preview = 0, None, None
    try:
        front_end = None
        if mode != "images":
            from rtcosmik.front_end.estimator import EstimatorFrontEnd
            front_end = EstimatorFrontEnd(settings, calibration.intrinsics,
                                          image_size=(settings.width, settings.height))
        preview = start_page(lambda: Preview(mode, camera_ids, calibration, front_end, settings),
                             logger)
        if preview is None:
            return 1
        source = OfflineVideoSource(paths=video_paths, size_wh=(settings.width, settings.height))
        while (frames := source.read()) is not None:
            preview.show(frames, time.time())
        keep_open(preview)
    except KeyboardInterrupt:
        status = 130
    finally:
        # An unreleased decoder never exits on its own: it blocks on a full
        # pipe holding GPU memory.
        if source is not None:
            source.release()
        if preview is not None:
            preview.close()
    return status
