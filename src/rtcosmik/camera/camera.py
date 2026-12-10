"""Camera processes: one per camera, publishing its latest image in shared memory."""
import threading
import time

import cv2

from rtcosmik.camera.sources import FIRST_FRAME_TIMEOUT, NO_FRAME_TIMEOUT, FFmpegSource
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
                cap = FFmpegSource(
                    source,
                    width=self.frame_shape[1], height=self.frame_shape[0],
                    fps=self.cam_fps, input_format=("mjpeg" if self.cam_fourcc == "MJPG"
                                                    else "yuyv422"),
                    realtime=self.realtime, record_path=self.record_path,
                    logger=self.logger).open()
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
                        continue
                    if not grabbed:
                        if cap.ended:
                            reason = cap.error
                            self.logger.warning("[CAP] camera %d: %s ended%s; going on without it",
                                                self.cam_id, source,
                                                f" ({reason})" if reason else "")
                            cap.release()
                            cap = None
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

