"""A live rig, from its start to its stop: the cameras, or recordings standing in for them.

Every live program runs on a :class:`CameraRig`: it reads the newest images in
a work of its own, and the rig starts the cameras, waits for Ctrl-C or whatever
else ends the session, and stops everything in a bounded time.
"""
import logging
import os
import threading
from multiprocessing import Event

from rtcosmik.camera.cam_utils import recorded_videos, select_live_cameras
from rtcosmik.camera.camera import Camera, FrameSet, NewestFrames
from rtcosmik.camera.recordings import paired_images
from rtcosmik.saver.hotkeys import TerminalHotkeys
from rtcosmik.utils.mp_utils import create_camera_shared_ressources, run_session
from rtcosmik.utils.VideoReader import OfflineVideoSource

LOGGER = logging.getLogger(__name__)


class CameraRig:
    """The cameras of one live run, each in a process of its own.

    Make it, then :meth:`run` a work that reads the images::

        rig = CameraRig(settings, [0, 2], cam_params="config/cam_params")

        def work():
            while not rig.stopping():
                frame_set = rig.read()
                if frame_set is not None:
                    ...

        status = rig.run(work)

    The script that uses it must start its processes with ``spawn``
    (``multiprocessing.set_start_method``): the cameras start once its models
    are loaded, and a fork would copy those.

    Args:
        settings: the RT-COSMIK settings object: the images' size, rate and format.
        cameras: the cameras' ids, in order.
        cam_params: the calibration directory the ids come from: each one's device
            is found by it (:func:`~rtcosmik.camera.cam_utils.select_live_cameras`).
            None, before any calibration: the ids are the ``/dev/video`` numbers.
        replay: a folder of recordings, ``camera_<id>.mp4`` or ``.mkv``, played in
            the cameras' place at their own pace. They hold their first image until
            :meth:`release`.
        every_frame: with ``replay``, read every image of the recordings in order,
            however long each takes, instead of playing them: no camera process.
        record_to: a folder to record each camera's stream in, as it comes.
        logger: optional logger.

    Raises:
        FileNotFoundError: a recording is missing.
        RuntimeError: a camera is not attached, or another program uses it.
    """

    def __init__(self, settings, cameras, cam_params=None, replay=None, every_frame=False,
                 record_to=None, logger=None):
        self._logger = logger or LOGGER
        cameras = list(cameras)
        self.frame_shape = (settings.height, settings.width, 3)
        if replay is not None:
            sources = recorded_videos(replay, cameras)
            self._logger.info(f"[CAP] replaying {len(sources)} recordings from {replay}")
        elif cam_params is not None:
            sources = [f"/dev/video{index}" for index in select_live_cameras(cam_params, cameras)]
        else:
            sources = [f"/dev/video{camera}" for camera in cameras]

        buffers, stamps, locks, counters, self._barrier, self._stop = \
            create_camera_shared_ressources(len(cameras), self.frame_shape)
        self._released = Event()
        self._every_frame_read = False
        if every_frame:
            self._cameras = []
            self._reader = _EveryFrame(sources, self.frame_shape)
            return
        images = None if replay is None else paired_images(sources, self._logger)
        if record_to is not None:
            os.makedirs(record_to, exist_ok=True)
            self._logger.info(f"[CAP] recording video to {record_to}")
        self._cameras = [
            Camera(camera, buffers[i], stamps[i], locks[i], counters[i], self._barrier,
                   self._stop, self.frame_shape, settings.fs, settings.fourcc, source=sources[i],
                   # The camera's stream, copied: no decoding, no encoding.
                   record_path=(None if record_to is None
                                else os.path.join(record_to, f"camera_{camera}.mkv")),
                   realtime=replay is not None,
                   images=None if images is None else images[i],
                   calibrated_event=None if replay is None else self._released)
            for i, camera in enumerate(cameras)]
        self._reader = NewestFrames(counters, buffers, locks, stamps, self.frame_shape,
                                    logger=self._logger)

    def read(self):
        """The cameras' newest images, a :class:`~rtcosmik.camera.camera.FrameSet`;
        None while there is no new one. For the work of :meth:`run`."""
        frame_set = self._reader.read()
        if frame_set is None and not self._cameras:
            self._logger.info("Replay of every frame finished")
            self._every_frame_read = True
            self.stop()
        return frame_set

    def replay_ended(self):
        """Whether every recording of a replay has ended: the run then stops."""
        return self._every_frame_read or (bool(self._cameras) and all(
            camera.recording_ended.is_set() for camera in self._cameras))

    def release(self):
        """Let a replay go on past its first image."""
        self._released.set()

    def stop(self):
        """Ask the run to stop, from any thread."""
        self._stop.set()

    def stopping(self):
        """Whether the run is to stop: the work then returns."""
        return self._stop.is_set()

    def run(self, work, keys=None):
        """Run ``work()``, on a thread, with the cameras; from the main thread,
        which waits for Ctrl-C.

        The run stops on Ctrl-C, SIGTERM or :meth:`stop`, when the work or a
        camera ends, or when a replay does
        (:func:`~rtcosmik.utils.mp_utils.run_session`). A work still running ten
        seconds later ends the program, which nothing else could stop.

        Args:
            work: called without argument; returns once :meth:`stopping`.
            keys: what each key of the terminal does while it runs
                (:class:`~rtcosmik.saver.hotkeys.TerminalHotkeys`); None for no key.

        Returns:
            int: the program's exit status: 1 when the work or a camera failed.
        """
        try:
            return run_session(
                [*self._cameras, _Work(work, self._logger)], self._stop, self._barrier,
                while_running=None if keys is None else TerminalHotkeys(keys, self._logger),
                logger=self._logger)
        finally:
            if not self._cameras:
                self._reader.close()


class _EveryFrame:
    """Every image of recordings, in order, as :class:`NewestFrames` gives a rig's."""

    def __init__(self, videos, frame_shape):
        height, width, _ = frame_shape
        self._videos = OfflineVideoSource(paths=videos, size_wh=(width, height))
        self._count = 0

    def read(self):
        """The next images; None once a recording has ended."""
        frames = self._videos.read()
        if frames is None:
            return None
        self._count += 1
        return FrameSet(frames, [float("nan")] * len(frames), [self._count] * len(frames), 1)

    def close(self):
        """Stop the videos' decoders."""
        self._videos.release()


class _Work(threading.Thread):
    """A run's work on a thread, started, waited for and stopped as the camera
    processes are (:func:`~rtcosmik.utils.mp_utils.run_session`)."""

    def __init__(self, work, logger):
        super().__init__(name="the processing", daemon=True)
        self._work, self._logger = work, logger
        self.exitcode = None

    @property
    def pid(self):
        """None until started, as a process's."""
        return self.ident

    def run(self):
        """The work, its failure logged."""
        try:
            self._work()
            self.exitcode = 0
        except Exception:
            self._logger.exception("[STOP] the processing failed")
            self.exitcode = 1

    def terminate(self):
        """Nothing more: the stop event, already set, has asked it."""

    def kill(self):
        """A thread cannot be killed: the whole program ends, its cameras stopped."""
        os._exit(1)
