"""Frame sources backed by ffmpeg, for live cameras and for replaying recordings.

Why not OpenCV. ``cv2.VideoCapture`` gives almost no control over buffering --
``CAP_PROP_BUFFERSIZE`` is advisory and widely ignored by the V4L2 backend -- so
frames queue up in the driver and arrive late. It also cannot record what it
captures without decoding to BGR and re-encoding, which costs CPU and loses
quality for no reason when the camera is already producing MJPEG.

ffmpeg fixes both. ``-fflags nobuffer -flags low_delay`` keeps latency down, and
a single invocation can write two outputs: the camera's own MJPEG stream copied
to disk with no re-encode, and raw BGR frames on stdout for the pipeline. So
recording becomes nearly free rather than a second decode/encode cycle.

The same class replays a recording as if it were a camera. With ``realtime=True``
frames are handed out at the file's own frame rate, which is what makes a
replay a real test: without pacing the pipeline is simply handed frames as fast
as it can take them, which measures throughput but proves nothing about whether
it keeps up with a live stream or drops frames. The pacing is done here, not
with ffmpeg's ``-re``: ``-re`` keeps to a schedule counted from ffmpeg's start,
so a reader that pauses (the calibration hold) gets the missed time back as a
burst of frames. A camera does not do that, and neither does this source.

The grab/retrieve split mirrors ``cv2.VideoCapture`` so the barrier protocol in
:class:`rtcosmik.camera.camera.Camera` is unchanged: every camera is told to
fetch a frame, all of them wait, and only then is each frame read out.

A device is read differently from a file: as fast as it sends, keeping only its
newest frame (:class:`_NewestFrame`). A device keeps capturing whether it is
read or not, and queues what it captured (ffmpeg's V4L2 input asks for 256
buffers). Read one frame at a time, in step with the other cameras, a camera
that fell behind once -- its device started first, the others waited for it --
would stay behind them for the rest of the session.

A camera is known by the USB port it is plugged into (:func:`device_port`), so
that one unplugged and plugged back in is found again, whatever number its
device node comes back under (:func:`find_device`).
"""

import logging
import os
import select
import shutil
import subprocess
import tempfile
import threading
import time

import numpy as np

from rtcosmik.camera.recordings import times_path

LOGGER = logging.getLogger(__name__)

NO_FRAME_TIMEOUT = 0.5
"""Seconds without a new frame after which a camera gives up waiting for it,
and the others go on without it (docs/live.md)."""

FIRST_FRAME_TIMEOUT = 5.0
"""Seconds a camera has to send its first frame. One that has not could not
start, and the session stops (docs/live.md). Webcams send it about 0.6 s after
ffmpeg starts."""

REOPEN_INTERVAL = 1.0
"""Seconds between two looks for an unplugged camera, and between two attempts
at reopening it (docs/live.md)."""

V4L2_SYSFS = "/sys/class/video4linux"
"""Where the kernel lists its V4L2 device nodes, each with the USB port its
device is plugged into."""


def device_port(path):
    """The USB port device node ``path`` is plugged into (its device in
    sysfs), or None for a node the kernel does not list: a recording, a node
    of a test."""
    name = os.path.basename(os.path.realpath(path))
    try:
        return os.path.realpath(os.path.join(V4L2_SYSFS, name, "device"), strict=True)
    except OSError:
        return None


def find_device(port):
    """The capture node now plugged into USB ``port``, as ``/dev/<name>``, or
    None. A camera plugged back in can come back under another number; its
    other nodes (metadata, ``index`` other than 0) send no frames."""
    try:
        names = sorted(os.listdir(V4L2_SYSFS))
    except OSError:
        return None
    for name in names:
        entry = os.path.join(V4L2_SYSFS, name)
        try:
            if os.path.realpath(os.path.join(entry, "device"), strict=True) != port:
                continue
            with open(os.path.join(entry, "index")) as index:
                if index.read().strip() == "0":
                    return f"/dev/{name}"
        except OSError:
            continue        # unplugged while being read
    return None


def has_node(path):
    """Whether ``path`` is the node of the device the kernel lists under its
    name. A container's /dev can be a copy made when it started (``docker
    run --privileged`` without ``-v /dev:/dev``): a camera back under a new
    number has no node there."""
    try:
        with open(os.path.join(V4L2_SYSFS, os.path.basename(path), "dev")) as dev:
            major, minor = (int(number) for number in dev.read().split(":"))
        return os.stat(path).st_rdev == os.makedev(major, minor)
    except (OSError, ValueError):
        return False


def ffmpeg_available():
    """Whether an ffmpeg binary is on PATH."""
    return shutil.which("ffmpeg") is not None


def probe_frame_rate(path):
    """The video stream's frame rate (frames per second), read with ffprobe.

    Raises:
        RuntimeError: ffprobe is missing, or the file has no readable rate.
    """
    if shutil.which("ffprobe") is None:
        raise RuntimeError("ffprobe is not on PATH; it is needed to pace a replay")
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True)
    try:
        num, den = out.stdout.strip().split("/")
        rate = float(num) / float(den)
    except (ValueError, ZeroDivisionError):
        rate = 0.0
    if not rate > 0:
        raise RuntimeError(f"cannot read the frame rate of {path}: "
                           f"{out.stderr.strip() or out.stdout.strip() or 'no video stream'}")
    return rate


class FFmpegSource:
    """One video source: a V4L2 device or a file, optionally recorded as it runs.

    Args:
        source: device path (``/dev/video0``) or a path to a video file.
        width, height: frame size to request.
        fps: frame rate to request from a device; ignored for files, which keep
            their own.
        input_format: the device's own format. ``mjpeg`` is what these cameras
            offer and is what makes ``record_path`` free.
        realtime: pace a file at its native rate, so a replay behaves like a
            live stream. Has no meaning for a device, which is already realtime.
        record_path: when set, the *source* stream is copied to this file with
            no re-encode, alongside the frames handed to the pipeline; with
            each image's capture time beside it
            (:mod:`rtcosmik.camera.recordings`).
        images: of a file, the numbers of the images to deliver, in order (one
            may be repeated); None delivers them all.
        logger: optional logger.
    """

    def __init__(self, source, width=1280, height=720, fps=40,
                 input_format="mjpeg", realtime=False, record_path=None,
                 logger=None, images=None):
        self.source = str(source)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.input_format = input_format
        self.realtime = bool(realtime)
        self.record_path = record_path
        self.images = images
        self._decoded = 0       # images read from the file so far
        self._delivered = 0     # and handed over
        self._last = None       # the one delivered last, to repeat
        self.logger = logger or LOGGER

        self.is_device = self.source.startswith("/dev/")
        self._frame_bytes = self.width * self.height * 3
        self._proc = None
        self._pending = None
        self._partial = None    # the frame being read, kept across a timeout
        self._got = 0           # its bytes read so far
        self._paced = False     # its pacing wait is done
        self.ended = False      # the stream ended: ffmpeg stopped or the file ran out
        self.frames_read = 0
        self._period = None     # seconds per frame when pacing a replay
        self._due = None        # when the next paced frame is due
        self._newest = None     # a device's reader (_NewestFrame)
        self._errors = None     # ffmpeg's error output (a temporary file)

    # -- lifecycle --------------------------------------------------------

    def open(self):
        """Start ffmpeg on the source; returns ``self``, to chain with the constructor."""
        if not ffmpeg_available():
            raise RuntimeError(
                "ffmpeg is not on PATH; install it or use the OpenCV source")
        if not self.is_device and not os.path.isfile(self.source):
            raise FileNotFoundError(f"no such recording: {self.source}")
        if self.realtime and not self.is_device:
            self._period = 1.0 / probe_frame_rate(self.source)
            self._due = None
        if self.record_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.record_path)),
                        exist_ok=True)
            if not self.is_device:          # a device's are written by ffmpeg
                if os.path.isfile(times_path(self.source)):
                    shutil.copyfile(times_path(self.source), times_path(self.record_path))
                elif os.path.isfile(times_path(self.record_path)):
                    os.remove(times_path(self.record_path))     # an earlier recording's

        self._partial, self._got, self._paced, self.ended = None, 0, False, False
        self._decoded, self._delivered, self._last = 0, 0, None
        # A session of its own: Ctrl-C in the terminal is not for ffmpeg, but
        # for the session to stop, which then stops ffmpeg (release()). Its
        # error output is kept, to say why it ended (error).
        self._errors = tempfile.TemporaryFile()
        self._proc = subprocess.Popen(self.command(), stdout=subprocess.PIPE,
                                      stderr=self._errors, bufsize=0,
                                      start_new_session=True)
        if self.is_device:
            self._newest = _NewestFrame(self._proc.stdout, self._frame_bytes, self.fps)
        self.logger.info("[CAP] %s %s%s", "device" if self.is_device else "replay",
                         self.source,
                         f", recording to {self.record_path}" if self.record_path else "")
        return self

    def command(self):
        """The ffmpeg invocation, as a list. Exposed so it can be asserted on."""
        # -nostdin: ffmpeg otherwise reads the terminal it inherits, and quits
        # on a 'q' typed there -- the key that stops recording (run_pipeline.py).
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin"]
        if self.is_device:
            # Low-latency flags belong on a live device only. On a file they make
            # ffmpeg start decoding mid-GOP, so the first frames come out
            # corrupted (measured: mean pixel difference of 45 against a normal
            # decode of the same frame).
            # Each captured frame once: ffmpeg's raw output otherwise keeps a
            # constant rate, and after a gap in capture sends one frame dozens
            # of times over (measured: about 50 copies after a 2 s freeze).
            # -ts abs, -copyts: each image keeps the time the driver captured it.
            cmd += ["-fflags", "nobuffer", "-flags", "low_delay", "-vsync", "passthrough",
                    "-copyts", "-f", "v4l2", "-ts", "abs", "-input_format", self.input_format,
                    "-video_size", f"{self.width}x{self.height}",
                    "-framerate", str(self.fps)]
        cmd += ["-i", self.source]

        if self.record_path:
            # Stream copy: the camera's MJPEG goes to disk untouched, so
            # recording costs no decode and no re-encode.
            cmd += ["-map", "0:v", "-c", "copy"]
            if self.is_device:
                # The video starts at 0; the capture times go beside it, one
                # written as each image comes.
                cmd += ["-bsf:v", "setts=ts=PTS-STARTPTS", "-y", self.record_path,
                        "-map", "0:v", "-c", "copy", "-f", "mkvtimestamp_v2",
                        "-flush_packets", "1", "-y", times_path(self.record_path)]
            else:
                cmd += ["-y", self.record_path]

        if not self.is_device:
            # Each recorded image once: at a constant rate, ffmpeg would repeat
            # some where the camera was late, and their numbers no longer be ``images``'.
            cmd += ["-vsync", "passthrough"]
        cmd += ["-map", "0:v", "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", f"{self.width}x{self.height}", "-"]
        return cmd

    def release(self):
        """Stop ffmpeg, which also ends a recording in progress."""
        if self._proc is None:
            return
        try:
            self._proc.terminate()
            if self._newest is None:
                # ffmpeg is ahead of its reader, blocked writing to the full
                # pipe, where SIGTERM does not reach it: read what it writes
                # until it ends. A device's reader does so already.
                deadline = time.perf_counter() + 2
                while (select.select([self._proc.stdout], [], [],
                                     max(deadline - time.perf_counter(), 0))[0]
                       and self._proc.stdout.read(self._frame_bytes)):
                    pass
            self._proc.wait(timeout=2)
        except Exception:
            self._proc.kill()
            self._proc.wait()
        finally:
            self._proc = None
            if self._newest is not None:
                self._newest.join()
                self._newest = None
            self._errors.close()
            self._errors = None

    @property
    def error(self):
        """The last line ffmpeg wrote to its error output, or ``''``: why the
        stream ended, when it did not just run out ("/dev/video0: Device or
        resource busy")."""
        if self._errors is None:
            return ""
        fd = self._errors.fileno()
        size = os.fstat(fd).st_size
        # pread: ffmpeg writes at the file's offset, which reading must not move.
        tail = os.pread(fd, min(size, 4096), max(size - 4096, 0))
        lines = tail.decode(errors="replace").splitlines()
        return next((line.strip() for line in reversed(lines) if line.strip()), "")

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc_info):
        self.release()
        return False

    # -- the cv2.VideoCapture-shaped interface ----------------------------

    def grab(self, timeout=None):
        """Pull the next frame's bytes off the pipe. Cheap; decode is retrieve.

        A pipe read returns whatever is available, which for a 2.7 MB frame is
        routinely a partial buffer -- so this loops until the frame is complete
        rather than treating a short read as end of stream.

        Args:
            timeout: the longest to wait for the stream, in seconds; None waits
                as long as it takes. A frozen camera sends nothing, and would
                otherwise hold its reader forever. A frame only partly read by
                then is kept, and the next call goes on with it.

        A device has a frame ready as soon as a frame newer than the one
        retrieved last has come (see :class:`_NewestFrame`).

        Returns:
            bool: whether a frame is ready to retrieve. False when nothing came
            in time, or when the stream ended, which sets :attr:`ended`.
        """
        if self._proc is None:
            return False
        if self._newest is not None:
            ready = self._newest.wait(timeout)
            self.ended = self._newest.ended
            return ready
        if self._period is not None and not self._paced:
            self._pace()
            self._paced = True
        wanted = None
        if self.images is not None:
            if self._delivered == len(self.images):
                self._pending, self.ended = None, True
                return False
            wanted = int(self.images[self._delivered])
            if wanted < self._decoded:      # the one delivered last, again
                self._pending, self._paced = self._last, False
                self._delivered += 1
                return True
        deadline = None if timeout is None else time.perf_counter() + timeout
        while self._read_image(deadline):
            if wanted is None or self._decoded > wanted:
                self._pending, self._partial, self._paced = self._partial, None, False
                self._last = self._pending
                self._delivered += 1
                return True
            self._partial = None            # before the one wanted
        return False

    def _read_image(self, deadline):
        """Read the file's next image into ``_partial``; False when it has not
        all come by ``deadline``, or at the end of the file, which sets ``ended``."""
        if self._partial is None:
            self._partial, self._got = bytearray(self._frame_bytes), 0
        view = memoryview(self._partial)
        while self._got < self._frame_bytes:
            if deadline is not None:
                wait = max(deadline - time.perf_counter(), 0.0)
                if not select.select([self._proc.stdout], [], [], wait)[0]:
                    return False
            chunk = self._proc.stdout.readinto(view[self._got:])
            if not chunk:                      # genuine end of stream
                self._pending, self._partial, self.ended = None, None, True
                return False
            self._got += chunk
        self._decoded += 1
        return True

    def ready(self):
        """Whether :meth:`grab` has something to go on with: the stream has
        sent bytes not read yet (from a device, a newer frame), or ended.
        Never waits."""
        if self._newest is not None:
            return self._newest.wait(0) or self._newest.ended
        return (self._proc is not None
                and bool(select.select([self._proc.stdout], [], [], 0)[0]))

    def _pace(self):
        """Wait until the next replayed frame is due, as a camera would deliver it.

        A reader more than one frame late -- the calibration hold, a stall --
        restarts the schedule from now: the replay resumes where the reader
        stopped, at the recording's rate, instead of catching up in a burst.
        """
        now = time.perf_counter()
        if self._due is None or now - self._due > self._period:
            self._due = now
        elif self._due > now:
            time.sleep(self._due - now)
        self._due += self._period

    def retrieve(self):
        """Return the frame grabbed last, as an (H, W, 3) BGR array; from a
        device, the newest frame it has sent."""
        if self._newest is not None:
            self._pending = self._newest.take()
        if self._pending is None:
            return False, None
        frame = np.frombuffer(self._pending, dtype=np.uint8).reshape(
            self.height, self.width, 3)
        self._pending = None
        self.frames_read += 1
        return True, frame

    def read(self):
        """grab + retrieve, for callers that do not need the split."""
        if not self.grab():
            return False, None
        return self.retrieve()

    def isOpened(self):  # noqa: N802 - matches cv2.VideoCapture
        """Whether ffmpeg is running, as ``cv2.VideoCapture.isOpened``."""
        return self._proc is not None and self._proc.poll() is None


class _NewestFrame:
    """Reads a device's stream on a thread as fast as it comes, keeping only
    the newest frame.

    Only a frame that had to be waited for is kept: a frame that comes at once
    -- within 0.4 of a frame period of asking for it -- was queued, and newer
    ones follow (measured on two webcams at 40 fps: about 1.5 ms against
    23 ms). Nor is a frame that came after a wait long enough to put its camera
    offline (``NO_FRAME_TIMEOUT``): it may be the oldest of a queue, if ffmpeg
    itself was held up rather than the device. The next one tells.

    Args:
        stream: ffmpeg's stdout, raw frames of ``frame_bytes`` each.
        frame_bytes: the size of one frame.
        fps: the device's frame rate.
    """

    def __init__(self, stream, frame_bytes, fps):
        self._stream, self._frame_bytes = stream, frame_bytes
        self._at_once = 0.4 / max(fps, 1)
        self._changed = threading.Condition()
        self._frame = None        # the newest frame kept
        self._kept = 0            # frames kept so far
        self._taken = 0           # of those, the newest taken by take()
        self.ended = False
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        frame = bytearray(self._frame_bytes)
        view = memoryview(frame)
        while True:
            got, asked, waited = 0, time.perf_counter(), None
            while got < self._frame_bytes:
                try:
                    chunk = self._stream.readinto(view[got:])
                except (OSError, ValueError):      # the pipe was closed
                    chunk = 0
                if not chunk:
                    with self._changed:
                        self.ended = True
                        self._changed.notify_all()
                    return
                if waited is None:
                    waited = time.perf_counter() - asked
                got += chunk
            if self._at_once < waited <= NO_FRAME_TIMEOUT:
                with self._changed:
                    self._frame, self._kept = frame, self._kept + 1
                    self._changed.notify_all()
                frame = bytearray(self._frame_bytes)   # the kept one is never written again
                view = memoryview(frame)

    def wait(self, timeout=None):
        """Wait at most ``timeout`` seconds (None: as long as it takes) for a
        frame newer than the one taken last; whether there is one."""
        with self._changed:
            return self._changed.wait_for(
                lambda: self._kept > self._taken or self.ended, timeout) and self._kept > self._taken

    def take(self):
        """The newest frame kept, if newer than the one taken last; else None."""
        with self._changed:
            if self._kept == self._taken:
                return None
            self._taken = self._kept
            return self._frame

    def join(self):
        """Wait for the reader to stop, once the stream is closed."""
        self._thread.join(timeout=2)
