"""Recording control and CSV output, where the frames are processed.

Recording is turned on and off (:meth:`Recorder.set_enabled`) for the CSV files
only: each camera process copies its stream to a video file for the whole
session when ``SAVE_VID`` is on.
"""

import logging

from rtcosmik.saver.csv_saver import FrameFiles

LOGGER = logging.getLogger(__name__)


class Recorder:
    """Start/stop recording, and write every processed frame while on.

    Each row starts with the cameras' frame counters and ends with the frame's
    status and each camera's capture time (:class:`~rtcosmik.saver.csv_saver.FrameFiles`).

    Args:
        settings: the RT-COSMIK settings object. ``SAVE_CSV`` enables the CSV
            output, ``record_on_start`` whether recording begins immediately, and
            ``hand_estimator`` whether the hands are recorded too.
        num_cameras: how many per-camera frame counters to record.
        logger: optional logger. Messages are pre-formatted rather than passed
            printf-style, because the ROS bridge injects an rclpy logger whose
            ``info(message, **kwargs)`` takes no positional format arguments.
    """

    def __init__(self, settings, num_cameras, logger=None):
        self.settings = settings
        self.num_cameras = num_cameras
        self.logger = logger or LOGGER

        self.enabled = bool(getattr(settings, "record_on_start", False))
        self._csv = None
        self.rows = 0

    # -- lifecycle --------------------------------------------------------

    def start(self):
        """Open the CSV files."""
        if self.settings.SAVE_CSV:
            self._csv = FrameFiles(self.settings.SAVE_DIR, self.settings, self.num_cameras,
                                   live=True)
            self.logger.info(f"[REC] writing CSV to {self.settings.SAVE_DIR}")

        state = "ON" if self.enabled else "OFF (settings.record_on_start starts it with the run)"
        self.logger.info(f"[REC] csv={self.settings.SAVE_CSV} "
                         f"video={self.settings.SAVE_VID}, recording {state}")
        if not (self.settings.SAVE_CSV or self.settings.SAVE_VID):
            self.logger.warning(
                "[REC] nothing will be saved: both SAVE_CSV and SAVE_VID are False")
        return self

    def set_enabled(self, enabled):
        """Turn recording on or off, from any thread."""
        if enabled == self.enabled:
            return
        self.enabled = enabled
        self.logger.info(
            f"[REC] recording {'started' if enabled else 'stopped'}")

    def close(self):
        """Close the CSV files."""
        if self._csv is not None:
            self._csv.close()
            self._csv = None
        if self.rows:
            self.logger.info(f"[REC] {self.rows} rows written")

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc_info):
        self.close()
        return False

    # -- per-frame --------------------------------------------------------

    def record(self, frame_counters, timestamps, result):
        """Write one processed frame, if recording is on and CSV output is configured.

        Args:
            frame_counters: each camera's frame counter.
            timestamps: each camera's capture time, in seconds since the epoch.
            result: the frame's ``FrameResult``, LOST frames included.
        """
        if not (self.enabled and self._csv is not None):
            return False

        self._csv.write(frame_counters, result, timestamps)
        self.rows += 1
        return True
