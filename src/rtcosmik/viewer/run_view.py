"""What the viewer shows of a run, frame by frame, in Rerun.

The scene (:class:`~rtcosmik.viewer.comfi_scene.ComfiScene`: the room, the
cameras with their images, the person and the landmarks) and plots of the joint
angles, the REBA score and each frame's status, laid out in one window with a
timeline to scrub.
"""
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from rtcosmik.viewer.comfi_scene import ComfiScene

#: Each frame's status, as plotted.
STATUS_CODES = {"CALIBRATING": 0, "TRACKING": 1, "DEGRADED": 2, "LOST": 3}
LANDMARKS_RGBA = (0.9, 0.15, 0.15, 1.0)


def blueprint(camera_ids):
    """The layout: the 3D scene over the REBA score and the frame status, beside
    the camera images over the joint angles."""
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial3DView(origin="world", name="3D"),
                rrb.Horizontal(
                    rrb.TimeSeriesView(origin="plots/reba", name="REBA score"),
                    rrb.TimeSeriesView(origin="plots/status",
                                       name="status: 0 calibrating, 1 tracking, 2 degraded, 3 lost")),
                row_shares=[3, 1]),
            rrb.Vertical(
                rrb.Grid(*[rrb.Spatial2DView(origin=f"world/cameras/camera_{camera_id}/image",
                                             name=f"camera {camera_id}")
                           for camera_id in camera_ids]),
                rrb.TimeSeriesView(origin="plots/joint_angles", name="joint angles (deg)",
                                   plot_legend=rrb.PlotLegend(visible=False)),
                row_shares=[2, 1]),
            column_shares=[3, 2]),
        collapse_panels=True)


class RunView:
    """What the viewer shows of a run; :meth:`show` takes each processed frame, in order.

    Args:
        recording: a ``rerun.RecordingStream``.
        joint_names: the names of q's entries (``settings.joint_angles_names``):
            the free flyer's 7, then the joint angles, in radians.
        fs: the frame rate, for the timeline in seconds.
        calibration, assets: the run's calibration and the trial's room, as
            :class:`~rtcosmik.viewer.comfi_scene.ComfiScene` takes them.
        images_per_s: live, the most camera images sent a second (with the
            landmarks drawn on them), from their capture times; None sends
            every frame's.
    """

    def __init__(self, recording, joint_names, fs, calibration=None, assets=None,
                 images_per_s=None):
        self.recording, self.fs = recording, fs
        self.images_per_s, self._images_due = images_per_s, None
        cameras = [] if calibration is None else list(calibration.cameras or ())
        recording.send_blueprint(blueprint(cameras))
        self.scene = ComfiScene(recording, calibration, assets)
        recording.log("plots/joint_angles",
                      rr.SeriesLines(names=[name.split("[")[0] for name in joint_names[7:]]),
                      static=True)

    def show(self, frame, result, images=None, time=None):
        """Show one frame: its :class:`~rtcosmik.pipeline.frame_pipeline.FrameResult`,
        and the camera images it was computed from (in the calibration's order).

        ``frame`` counts the frames processed. ``time`` is when the frame was
        captured, in seconds since the epoch (live), or None for ``frame / fs``
        from the start (a recording, processed frame by frame).
        """
        recording = self.recording
        recording.set_time("frame", sequence=frame)
        if time is None:
            recording.set_time("time", duration=frame / self.fs)
        else:
            recording.set_time("time", timestamp=time)
        recording.log("plots/status", rr.Scalars(STATUS_CODES[result.status.name]))
        if images is not None and not self._images_now(time):
            images = None
        if images is not None:
            self.scene.show_images(images)
        if result.calibrated_model is not None:
            calibrated = result.calibrated_model
            self.scene.add_body("person", calibrated.model, calibrated.visual_model)
        if result.markers is None:
            # A lost frame: the last landmarks are not left on screen as if measured.
            self.scene.clear_markers("landmarks")
            self.scene.show(frame)
        else:
            self.scene.set_markers("landmarks", result.markers, LANDMARKS_RGBA,
                                   in_images=images is not None)
            self.scene.show(frame, {"person": result.q} if "person" in self.scene.bodies else None)
            recording.log("plots/joint_angles",
                          rr.Scalars(np.degrees(np.asarray(result.q[7:], dtype=float))))
        if result.reba is not None:
            recording.log("plots/reba", rr.Scalars(result.reba["reba"]))

    def _images_now(self, time):
        """Whether to send the images of the frame captured at ``time``: every
        frame's, unless ``images_per_s`` is set (live). One up to half a frame
        early counts, for the jitter of the cameras' clocks."""
        if self.images_per_s is None or time is None:
            return True
        if self._images_due is not None and time < self._images_due - 0.5 / self.fs:
            return False
        period = 1.0 / self.images_per_s
        on_time = self._images_due is not None and time - self._images_due < period
        self._images_due = (self._images_due if on_time else time) + period
        return True
