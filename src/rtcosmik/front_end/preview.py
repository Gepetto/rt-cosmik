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
:func:`preview_live` and :func:`preview_offline` run a whole preview, with the
viewer's server, for the scripts.
"""
import logging
import time
from multiprocessing import Process

import numpy as np
import rerun.blueprint as rrb

from rtcosmik.camera.camera import NewestFrames
from rtcosmik.utils.mp_utils import StopRequest
from rtcosmik.viewer.comfi_scene import ComfiScene
from rtcosmik.viewer.server import connect_recording, flush_recording, keep_open, start_viewer

LOGGER = logging.getLogger(__name__)

MODES = ("images", "landmarks", "fused")
#: The fused points' colours by side; the arms' medial points stand out.
MIDLINE, RIGHT, LEFT, MEDIAL = ((0.1, 0.4, 1.0, 1.0), (0.0, 0.8, 0.0, 1.0),
                                (0.9, 0.1, 0.1, 1.0), (0.0, 0.0, 0.0, 1.0))
MEDIAL_NAMES = ("RMELB", "RMWRI", "LMELB", "LMWRI")
#: The reference camera's own landmarks, beside the fused ones.
REFERENCE_RGBA = (1.0, 0.6, 0.0, 1.0)


def side_colours(marker_names):
    """Each landmark's colour: right side, left side, midline, or medial arm point."""
    return np.array([MEDIAL if name in MEDIAL_NAMES
                     else RIGHT if name.startswith(("R", "right_"))
                     else LEFT if name.startswith(("L", "left_"))
                     else MIDLINE for name in marker_names])


def blueprint(camera_ids, mode):
    """The layout: the camera images, beside the 3D view for the fused points."""
    images = rrb.Grid(*[rrb.Spatial2DView(origin=f"world/cameras/camera_{camera_id}/image",
                                          name=f"camera {camera_id}")
                        for camera_id in camera_ids])
    if mode != "fused":
        return rrb.Blueprint(images, collapse_panels=True)
    return rrb.Blueprint(rrb.Horizontal(rrb.Spatial3DView(origin="world", name="3D"), images,
                                        column_shares=[3, 2]),
                         collapse_panels=True)


class Preview:
    """Draw sets of frames in a recording, as ``mode`` says; the same live and offline.

    Args:
        recording: a ``rerun.RecordingStream``.
        mode: one of :data:`MODES`.
        camera_ids: the cameras' ids, in the order of the frames.
        calibration: the rig's :class:`~rtcosmik.calibration.Calibration`, for
            ``"fused"``: the cameras are placed in 3D.
        front_end: the pose estimator, as
            :class:`~rtcosmik.front_end.estimator.EstimatorFrontEnd`, for
            ``"landmarks"`` and ``"fused"``.
        settings: the settings, for ``"fused"`` (the landmarks and the fusion rule).
    """

    def __init__(self, recording, mode, camera_ids, calibration=None, front_end=None,
                 settings=None):
        if mode not in MODES:
            raise ValueError(f"preview mode {mode!r}: one of {MODES}")
        self.recording, self.mode, self.front_end = recording, mode, front_end
        self.camera_ids = list(camera_ids)
        recording.send_blueprint(blueprint(self.camera_ids, mode))
        fused = mode == "fused"
        self.scene = ComfiScene(recording, calibration if fused else None, cameras=self.camera_ids)
        if fused:
            from rtcosmik.fusion import Fusion
            self.calibration = calibration
            self.fusion = Fusion(calibration, len(settings.marker_names), settings.fusion)
            self.colours = side_colours(settings.marker_names)

    def show(self, frame, frames, time=None):
        """Draw one set of frames (BGR, None for a camera without one); ``time``
        is when it was captured (s since the epoch), live."""
        self.recording.set_time("frame", sequence=frame)
        if time is not None:
            self.recording.set_time("time", timestamp=time)
        if self.mode == "images":
            self.scene.show_images(frames)
            return
        # As FramePipeline does: a camera without an image is a black one.
        shape = next(image.shape for image in frames if image is not None)
        filled = [np.zeros(shape, np.uint8) if image is None else image for image in frames]
        views, _ = self.front_end(filled)
        if self.mode == "landmarks":
            drawn = self.front_end.draw(filled)
            self.scene.show_images([None if image is None else shown
                                    for image, shown in zip(frames, drawn)])
            return
        self.scene.show_images(frames)
        offline = tuple(i for i, image in enumerate(frames) if image is None)
        fused = self.fusion(views, offline=offline)
        reference = f"camera_{self.camera_ids[0]}"
        if not fused.views:
            self.scene.clear_markers("fused")
            self.scene.clear_markers(reference)
            return
        self.scene.set_markers("fused", fused.points, self.colours)
        own = views.poses3d[0]
        if own is None or 0 in offline:
            self.scene.clear_markers(reference)
        else:
            calibration = self.calibration
            self.scene.set_markers(reference, np.asarray(own) @ calibration.world_R.T
                                   + calibration.world_T, REFERENCE_RGBA)


def show_newest(reader, preview, frame):
    """Draw the newest set of a live rig's frames (a :class:`NewestFrames`), if
    there is one; whether one was drawn."""
    frame_set = reader.read()
    if frame_set is None:
        return False
    preview.show(frame, frame_set.frames, time=frame_set.captured)
    return True


class PreviewProcess(Process):
    """A live preview of the rig, drawn in the viewer its session's parent serves.

    Args:
        settings: the RT-COSMIK settings object.
        mode, camera_ids, calibration: as :class:`Preview` takes them.
        frame_counters, camera_buffers, camera_locks, timestamp_buffers: the
            camera processes' shared memory, one entry per camera (see
            :func:`~rtcosmik.utils.mp_utils.create_camera_shared_ressources`).
        stop_event: set to stop the process.
        frame_shape: ``(height, width, 3)`` of the images.
        viewer_url: the viewer's server (``RerunServer.grpc_url``).
        logger: optional logger.
    """

    def __init__(self, settings, mode, camera_ids, frame_counters, camera_buffers, camera_locks,
                 timestamp_buffers, stop_event, frame_shape, viewer_url, calibration=None,
                 logger=None):
        super().__init__(name="preview")
        self.settings, self.mode, self.camera_ids = settings, mode, list(camera_ids)
        self.shared = (frame_counters, camera_buffers, camera_locks, timestamp_buffers)
        self.stop_event, self.frame_shape = stop_event, frame_shape
        self.viewer_url, self.calibration = viewer_url, calibration
        self.logger = logger or LOGGER

    def run(self):
        """Draw the newest frames until the session stops
        (:class:`~rtcosmik.utils.mp_utils.StopRequest`)."""
        front_end = None
        if self.mode != "images":
            from rtcosmik.front_end.estimator import EstimatorFrontEnd
            front_end = EstimatorFrontEnd(self.settings, self.calibration.intrinsics,
                                          image_size=(self.frame_shape[1], self.frame_shape[0]))
        # Only now is there anything to finish before ending (see PipelineProcess.run).
        should_stop = StopRequest(self.stop_event)
        recording = connect_recording(self.viewer_url, self.logger)
        if recording is None:
            return
        preview = Preview(recording, self.mode, self.camera_ids, self.calibration, front_end,
                          self.settings)
        reader = NewestFrames(*self.shared, self.frame_shape, logger=self.logger)
        frame = 0
        try:
            while not should_stop():
                if show_newest(reader, preview, frame):
                    frame += 1
                else:
                    time.sleep(0.001)
        finally:
            if flush_recording(recording, self.logger):
                recording.disconnect()
            self.logger.info("[INFO] Preview process terminated")


def preview_live(settings, mode, camera_ids, devices, calibration=None, logger=LOGGER):
    """Run a live preview on the cameras ``camera_ids``, read from the v4l2
    ``devices`` (indices), until Ctrl-C; from a terminal, the viewer then stays
    open until Enter. Returns the session's exit status (1 without a viewer)."""
    from rtcosmik.camera.camera import Camera
    from rtcosmik.utils.mp_utils import create_camera_shared_ressources, run_session
    server = start_viewer(logger)
    if server is None:
        return 1
    shape = (settings.height, settings.width, 3)
    buffers, stamps, locks, counters, barrier, stop_event = \
        create_camera_shared_ressources(len(camera_ids), shape)
    cameras = [Camera(camera_id, buffers[i], stamps[i], locks[i], counters[i], barrier,
                      stop_event, shape, settings.fs, settings.fourcc,
                      source=f"/dev/video{devices[i]}")
               for i, camera_id in enumerate(camera_ids)]
    preview = PreviewProcess(settings, mode, camera_ids, counters, buffers, locks, stamps,
                             stop_event, shape, server.grpc_url, calibration, logger=logger)
    try:
        status = run_session(cameras + [preview], stop_event, barrier, logger=logger)
        keep_open(server)
    finally:
        server.close()
    return status


def preview_offline(settings, mode, camera_ids, video_paths, calibration=None, logger=LOGGER):
    """Run a preview over one recorded trial's videos (in ``camera_ids``' order);
    from a terminal, the viewer then stays open until Enter. Returns the exit
    status: 0, 130 when interrupted, 1 without a viewer."""
    import rerun as rr
    from rtcosmik.utils.VideoReader import OfflineVideoSource
    server = start_viewer(logger)
    if server is None:
        return 1
    status = 0
    source = None
    try:
        recording = rr.RecordingStream("rtcosmik")
        recording.connect_grpc(server.grpc_url)
        front_end = None
        if mode != "images":
            from rtcosmik.front_end.estimator import EstimatorFrontEnd
            front_end = EstimatorFrontEnd(settings, calibration.intrinsics,
                                          image_size=(settings.width, settings.height))
        preview = Preview(recording, mode, camera_ids, calibration, front_end, settings)
        source = OfflineVideoSource(paths=video_paths, size_wh=(settings.width, settings.height))
        frame = 0
        while (frames := source.read()) is not None:
            preview.show(frame, frames)
            frame += 1
        sent = flush_recording(recording, logger)
        keep_open(server)
        if sent:
            recording.disconnect()
    except KeyboardInterrupt:
        status = 130
    finally:
        # An unreleased decoder never exits on its own: it blocks on a full
        # pipe holding GPU memory.
        if source is not None:
            source.release()
        server.close()
    return status
