"""Camera processes: one per camera, publishing its latest image in shared memory."""
import os
import threading
import time
from typing import NamedTuple, Optional

import cv2

from rtcosmik.camera.sources import (FIRST_FRAME_TIMEOUT, NO_FRAME_TIMEOUT, REOPEN_INTERVAL,
                                     FFmpegSource, device_port, find_device, has_node)
from rtcosmik.utils.mp_utils import StopRequest, abort_barrier
import numpy as np
from datetime import datetime
import multiprocessing as mp
from multiprocessing import Process, Array, Value, Lock, Barrier, Event, Queue
import logging

LOGGER = logging.getLogger(__name__)

class CameraWatch:
    """Which cameras the others have left behind, for a reader of their shared memory.

    A camera is offline once the others have published for ``timeout``
    seconds without it: its frame counter was last seen to move more than
    ``timeout`` before another camera's. Cameras that all stop together are
    not offline: a frozen camera holds every other one at the barrier for
    :data:`NO_FRAME_TIMEOUT`, and with none publishing there is nothing to
    process without them. Before its first frame a camera is never offline:
    the rig is still starting.

    Args:
        num_cameras: number of cameras.
        timeout: seconds without a new frame; :data:`NO_FRAME_TIMEOUT` by default.
    """

    def __init__(self, num_cameras, timeout=NO_FRAME_TIMEOUT):
        self.timeout = timeout
        self._counters = [0] * num_cameras
        self._moved = [None] * num_cameras   # when each counter last moved

    def update(self, counters, now):
        """Take the cameras' frame counters, read at ``now`` (seconds);
        returns the offline cameras, in order."""
        for i, counter in enumerate(counters):
            if counter != self._counters[i]:
                self._counters[i], self._moved[i] = counter, now
        newest = max((moved for moved in self._moved if moved is not None), default=None)
        return tuple(i for i, moved in enumerate(self._moved)
                     if moved is not None and newest - moved > self.timeout)



class FrameSet(NamedTuple):
    """One set of a live rig's newest frames (:class:`NewestFrames`), one entry
    per camera."""
    frames: list      # the image, or None for an offline camera
    stamps: list      # when it was grabbed, s since 1970-01-01 UTC; NaN offline
    counters: list    # the camera's frame counter; NaN offline
    advance: Optional[int]  # how many frames the first camera of the set moved
                            # on since the last set: 1 keeps up; None at first


class NewestFrames:
    """The newest image of every camera of a live rig, read from the shared
    memory its camera processes publish to.

    :meth:`read` gives a :class:`FrameSet` once every camera has sent a new
    image since the last set, except those offline (:class:`CameraWatch`):
    their entries are None and NaN, and the set goes on without them. Images
    that arrived meanwhile are skipped, so the delay never grows. A camera
    going offline or coming back is logged. The standalone live process and
    the ROS 2 bridge both read their frames here.

    Args:
        frame_counters, camera_buffers, camera_locks, timestamp_buffers: the
            camera processes' shared memory, one entry per camera (see
            :func:`~rtcosmik.utils.mp_utils.create_camera_shared_ressources`).
        frame_shape: ``(height, width, 3)`` of the images.
        logger: optional logger.
        clock: seconds, for the offline timeout; ``time.perf_counter``.
    """

    def __init__(self, frame_counters, camera_buffers, camera_locks, timestamp_buffers,
                 frame_shape, logger=None, clock=time.perf_counter):
        self._shared = list(zip(camera_locks, camera_buffers, timestamp_buffers, frame_counters))
        self._shape = frame_shape
        self._logger = logger or LOGGER
        self._clock = clock
        self._watch = CameraWatch(len(self._shared))
        self._last = [0] * len(self._shared)   # each camera's counter in the last set
        self.offline = ()

    def read(self):
        """The newest frames, or None while a camera that is not offline has
        sent none since the last set."""
        n = len(self._shared)
        frames, stamps, counters = [None] * n, [float("nan")] * n, [float("nan")] * n
        seen = []
        for i, (lock, buffer, timestamp_buffer, counter) in enumerate(self._shared):
            with lock:
                seen.append(counter.value)
                if counter.value > self._last[i]:
                    timestamp = bytes(timestamp_buffer[:]).decode().strip("\x00")
                    if timestamp == "":   # nothing written yet
                        continue
                    frames[i] = np.frombuffer(buffer, dtype=np.uint8).reshape(self._shape).copy()
                    stamps[i] = datetime.fromisoformat(timestamp).timestamp()
                    counters[i] = counter.value

        offline = self._watch.update(seen, self._clock())
        for i in sorted(set(offline) - set(self.offline)):
            self._logger.warning("[CAP] view_%d: no new frame for %.1f s while the others "
                                 "sent theirs; processing without it", i, self._watch.timeout)
        for i in sorted(set(self.offline) - set(offline)):
            self._logger.warning("[CAP] view_%d is back", i)
        self.offline = offline

        fresh = [i for i, frame in enumerate(frames) if frame is not None]
        if not fresh or len(fresh) + len(offline) < n:
            return None
        first = fresh[0]
        advance = counters[first] - self._last[first] if self._last[first] else None
        for i in fresh:
            self._last[i] = counters[i]
        return FrameSet(frames, stamps, counters, advance)

class Camera(Process):
    """Grab one camera's images in step with the others, into shared memory.

    The device (or a recording standing in for it) is read through ffmpeg.
    Every camera process waits on a shared barrier before grabbing and before
    retrieving, so the cameras of a rig take their images together. The
    latest image is copied into ``shared_buffer`` with its timestamp, and
    ``frame_counter`` is incremented, under ``lock``.

    After its first image, a camera waits at most :data:`NO_FRAME_TIMEOUT`
    for each next one, so a frozen camera holds the others at the barrier no
    longer than that. It then grabs only once its source sends again; a
    source that ended is released. A device always hands over its newest
    frame, never one it queued (see :mod:`rtcosmik.camera.sources`).

    A device unplugged meanwhile is released too, and reopened once a device
    is plugged back into its USB port, under whatever number. Each reopening
    records to a new part: ``camera_0.2.mkv``, ``camera_0.3.mkv``, ...

    Args:
        cam_id: calibrated camera id, for logs; also the device
            ``/dev/video<cam_id>`` when ``source`` is None.
        shared_buffer: shared array of ``frame_shape``, uint8, the latest image.
        timestamp_buffer: shared 26-character buffer, the latest timestamp.
        lock: lock guarding the buffers and the counter.
        frame_counter: shared counter of the images published.
        barrier: barrier shared by all camera processes of the rig.
        stop_event: set to stop the process.
        frame_shape: ``(height, width, 3)`` of the images.
        cam_fps: camera frame rate (Hz).
        cam_fourcc: ``"MJPG"`` for MJPEG streams, anything else for raw YUYV.
        source: device path or video file to read instead of
            ``/dev/video<cam_id>``.
        record_path: file to copy the camera stream into, without
            re-encoding, or None.
        realtime: pace a video file at its own frame rate, as a camera would.
        calibrated_event: when given, a replay holds its first image until it
            is set, like a person standing still while the model calibrates.
        logger: optional logger.
    """
    def __init__(self, 
                 cam_id: int,
                 shared_buffer: Array,
                 timestamp_buffer: Array, # Character array for timestamp
                 lock: Lock,
                 frame_counter: Value,
                 barrier: Barrier,
                 stop_event: Event,
                 frame_shape: tuple = (720, 1280, 3),
                 cam_fps: int = 40,
                 cam_fourcc: str = "MJPG",
                 source=None,
                 record_path=None,
                 realtime=False,
                 calibrated_event=None,
                 logger=None,
                 ):
        
        super().__init__(name=f"camera {cam_id}")
        self.cam_id = cam_id
        self.shared_buffer = shared_buffer
        self.timestamp_buffer = timestamp_buffer  # For timestamp string
        self.lock = lock
        self.frame_counter = frame_counter
        self.barrier = barrier
        self.stop_event = stop_event
        
        # Video capture parameters
        self.frame_shape = frame_shape  # (height, width, channels)
        self.cam_fps = cam_fps
        self.cam_fourcc = cam_fourcc
        self.source = source
        self.record_path = record_path
        self.realtime = realtime
        self.calibrated_event = calibrated_event

        self.logger=logger or LOGGER

        # Validate timestamp buffer size (need 26 chars for format)
        if len(timestamp_buffer) != 26:
            raise ValueError("Timestamp buffer must be exactly 26 characters")

    def run(self):
        """Open the source, then publish images until the session stops
        (:class:`~rtcosmik.utils.mp_utils.StopRequest`)."""
        should_stop = StopRequest(self.stop_event)
        # ffmpeg rather than cv2.VideoCapture: it honours the low-latency flags
        # OpenCV ignores, and it can copy the camera's own stream to disk with no
        # re-encode. The same class replays a recording as a fake camera, which
        # is how the online path is tested without a rig.
        source = self.source if self.source is not None else f"/dev/video{self.cam_id}"
        cap = None
        try:
            try:
                cap = self._open(source, self.record_path)
            except (OSError, RuntimeError) as exc:
                # No ffmpeg, or the recording missing or unreadable.
                self.logger.error("[CAP] camera %d: %s could not start: %s",
                                  self.cam_id, source, exc)
                raise SystemExit(1)
            if not cap.isOpened():
                raise Exception(f"Camera {self.cam_id} could not be opened ({source}).")

            # reshape shared buffer once
            arr          = np.frombuffer(self.shared_buffer, dtype=np.uint8)
            frame_buffer = arr.reshape(self.frame_shape)

            # let everyone get to this point
            self.logger.info(f"[INFO] Camera {self.cam_id} is ready to acquire images ...")
            self.barrier.wait()

            held = None
            online = True
            # Where the camera is plugged in, to find it again once unplugged;
            # None for a source that is never reopened: a recording that ended
            # is done.
            port = device_port(source) if cap.is_device else None
            part = 1              # the part of the recording being written
            look_at = 0.0         # when to look for the camera next, while it is away
            reopened_at = None    # when it was reopened, until it delivers
            self._told = set()
            while not should_stop():
                # --- 1) all processes synchronize before grabbing next frame
                self.barrier.wait()

                # A replay must not run ahead while the model calibrates: in a
                # real session the subject stands still and waits, so the
                # recording is held on its first frame until the pipeline says
                # it is calibrated. Without this the first second of the trial
                # is consumed before tracking even starts.
                advance = (held is None or self.calibrated_event is None
                           or self.calibrated_event.is_set())

                # --- 2) tell the driver to queue the next frame. Waiting
                # longer only for the first: the rig is starting -- in slices,
                # to stop meanwhile if asked. Offline, only once the source
                # sends again.
                if advance and cap is not None:
                    if held is None:
                        deadline = time.monotonic() + FIRST_FRAME_TIMEOUT
                        grabbed = cap.grab(timeout=NO_FRAME_TIMEOUT)
                        while not (grabbed or cap.ended or should_stop()
                                   or time.monotonic() > deadline):
                            grabbed = cap.grab(timeout=NO_FRAME_TIMEOUT)
                        if not grabbed:
                            if should_stop():
                                break
                            # A setup problem, to fix before a session: busy
                            # device, wrong format, USB bandwidth. Going on
                            # without it would calibrate on fewer cameras
                            # than asked for (docs/live.md).
                            self.logger.error(
                                "[CAP] camera %d: %s could not start: %s", self.cam_id, source,
                                cap.error or ("its stream ended" if cap.ended else
                                              f"no frame in {FIRST_FRAME_TIMEOUT:.0f} s"))
                            raise SystemExit(1)
                    elif online or cap.ready():
                        grabbed = cap.grab(timeout=NO_FRAME_TIMEOUT)
                    else:
                        grabbed = False
                elif cap is None:
                    # The source ended: keep the others company at the
                    # barrier, without spinning.
                    time.sleep(0.5 / max(self.cam_fps, 1))

                # --- 3) wait here until everyone has grabbed
                self.barrier.wait()

                # --- 4) pull the actual image out of the buffer
                if advance:
                    if cap is None:
                        if port is not None and time.monotonic() >= look_at:
                            look_at = time.monotonic() + REOPEN_INTERVAL
                            cap = self._reopen(port, self._record_part(part + 1))
                            if cap is not None:
                                source, reopened_at, online = cap.source, time.monotonic(), False
                        continue
                    if not grabbed:
                        # Offline, an ffmpeg can go on running with its device
                        # unplugged: whether it is still there is in sysfs.
                        unplugged = False
                        if (port is not None and not online and not cap.ended
                                and time.monotonic() >= look_at):
                            look_at = time.monotonic() + REOPEN_INTERVAL
                            unplugged = find_device(port) != source
                        if cap.ended or unplugged:
                            until = " until it is back on its port" if port is not None else ""
                            reason = cap.error if cap.ended else ""
                            if reopened_at is not None:
                                self._tell("[CAP] camera %d: reopening %s failed (%s); trying again",
                                           self.cam_id, source, reason or "its stream ended")
                            elif cap.ended:
                                self.logger.warning(
                                    "[CAP] camera %d: %s ended%s; going on without it%s",
                                    self.cam_id, source, f" ({reason})" if reason else "", until)
                            else:
                                self.logger.warning(
                                    "[CAP] camera %d: %s is no longer plugged in; going on "
                                    "without it%s", self.cam_id, source, until)
                            cap.release()
                            cap, reopened_at = None, None
                        elif (reopened_at is not None
                              and time.monotonic() - reopened_at > FIRST_FRAME_TIMEOUT):
                            self._tell("[CAP] camera %d: %s sent nothing in %.0f s once "
                                       "reopened; trying again",
                                       self.cam_id, source, FIRST_FRAME_TIMEOUT)
                            cap.release()
                            cap, reopened_at = None, None
                        elif online:
                            self.logger.warning(
                                "[CAP] camera %d: no frame for %.1f s; going on without it",
                                self.cam_id, NO_FRAME_TIMEOUT)
                        online = False
                        continue
                    ret, frame = cap.retrieve()
                    if not ret:
                        continue
                    if not online:
                        self.logger.warning("[CAP] camera %d delivers again", self.cam_id)
                        online = True
                        self._told.clear()
                        if reopened_at is not None:
                            part, reopened_at = part + 1, None
                    held = frame
                else:
                    # Pace the hold at the camera's own rate. Without this the
                    # loop spins as fast as the barrier allows -- ffmpeg is not
                    # being read, so nothing throttles it -- and the frame
                    # counter races through tens of thousands of duplicates
                    # before calibration finishes.
                    frame = held
                    time.sleep(1.0 / max(self.cam_fps, 1))

                # --- 5) timestamp right away
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")

                # --- 6) resize/check, then write under lock. ffmpeg already
                # scales to frame_shape, so this is a no-op unless something
                # upstream changed the geometry.
                resized = (frame if frame.shape == tuple(self.frame_shape)
                           else cv2.resize(frame,
                                           (self.frame_shape[1], self.frame_shape[0])))
                with self.lock:
                    np.copyto(frame_buffer, resized)
                    self.timestamp_buffer[:26] = now_str.ljust(26, "\0").encode("utf-8")
                    self.frame_counter.value += 1

        except threading.BrokenBarrierError:
            # Broken to stop the session (stop_processes), or by another
            # camera on its way out.
            if not should_stop():
                self.logger.warning("[CAP] camera %d: another camera stopped; stopping",
                                    self.cam_id)
        finally:
            # Whatever ends this camera, the others must not wait for it.
            abort_barrier(self.barrier)
            if cap is not None:
                cap.release()
            self.logger.info(f"[INFO] Camera process for camera {self.cam_id} terminated...")

    def _open(self, source, record_path):
        """Start reading ``source``, recording it to ``record_path``."""
        return FFmpegSource(
            source,
            width=self.frame_shape[1], height=self.frame_shape[0],
            fps=self.cam_fps, input_format=("mjpeg" if self.cam_fourcc == "MJPG"
                                            else "yuyv422"),
            realtime=self.realtime, record_path=record_path, logger=self.logger).open()

    def _reopen(self, port, record_path):
        """Open the camera again if a device is plugged back into its USB
        ``port``; returns the source, or None while there is none to open."""
        path = find_device(port)
        if path is None:
            return None
        if not has_node(path):
            self._tell("[CAP] camera %d is back as %s, which has no node in this system's "
                       "/dev (in Docker, mount /dev, as docker/run.sh does); it stays offline",
                       self.cam_id, path)
            return None
        self._tell("[CAP] camera %d: back as %s; reopening it", self.cam_id, path)
        try:
            return self._open(path, record_path)
        except (OSError, RuntimeError) as exc:
            self._tell("[CAP] camera %d: reopening %s failed (%s); trying again",
                       self.cam_id, path, exc)
            return None

    def _record_part(self, part):
        """Where the ``part``-th opening of the camera records: reopening must
        not overwrite what was recorded before the camera was unplugged."""
        if self.record_path is None or part == 1:
            return self.record_path
        root, ext = os.path.splitext(self.record_path)
        return f"{root}.{part}{ext}"

    def _tell(self, message, *args):
        """Log ``message`` once while the camera is away: it is tried again
        every :data:`REOPEN_INTERVAL`."""
        if (message, args) not in self._told:
            self._told.add((message, args))
            self.logger.warning(message, *args)


class DisplayConsumer(Process):
    """Show the latest image of every camera in one OpenCV window.

    Reads the shared buffers the :class:`Camera` processes write; used by
    ``run_cameras.py`` to check a rig.
    """
    def __init__(self, 
                 frame_counters,
                 camera_buffers, 
                 camera_locks, 
                 timestamp_buffers, 
                 stop_event, 
                 frame_shape, 
                 num_cameras):
        super().__init__(name="display")
        self.camera_buffers = camera_buffers
        self.camera_locks = camera_locks
        self.timestamp_buffers = timestamp_buffers
        self.frame_shape = frame_shape  # (height, width, channels)
        self.num_cameras = num_cameras
        self.stop_event = stop_event

        self.last_frame_counters = [0] * self.num_cameras
        self.frame_counters = frame_counters
        
    def run(self):
        """Display the newest images until the session stops
        (:class:`~rtcosmik.utils.mp_utils.StopRequest`)."""
        should_stop = StopRequest(self.stop_event)
        
        # Optimization 1: Create a single window for all cameras
        combined_window = "Multi-Camera View"
        
        try: 
            while not should_stop():
                frames = []
                new_counters = []
                for i, (lock, buffer, cam_ts, frame_counter) in enumerate(zip(self.camera_locks, self.camera_buffers, self.timestamp_buffers, self.frame_counters)):
                    with lock:
                        #  Only accept data if this camera has produced a new frame
                        if frame_counter.value > self.last_frame_counters[i]:
                            # Read and copy shared data atomically
                            arr = np.frombuffer(buffer, dtype=np.uint8)
                            frame = arr.reshape(self.frame_shape).copy()
                            # Get current timestamp
                            timestamp = bytes(cam_ts[:]).decode().strip('\x00')

                            if timestamp == '': # empty data
                                continue
                            else:
                                frames.append(frame)
                            new_counters.append(frame_counter.value)
                if len(frames)!=self.num_cameras:
                    continue
                self.last_frame_counters = new_counters.copy()
            
                print(new_counters)
                # Optimization 1: Combine all frames into single view
                ########################################
                # Create a horizontal stack of frames
                combined_frame = np.hstack(frames)
                
                # Show combined view
                cv2.imshow(combined_window,  combined_frame)
                ########################################
                
                # Break on 'q' key press
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        finally:        
            cv2.destroyAllWindows()
            print("Display process terminated.")

