"""Shared memory between the camera processes and the pipeline, and
how the processes of a live session stop.

A session stops in one way, whatever ends it -- Ctrl-C, SIGTERM, or its parent
process dying: the stop event is set and the cameras' barrier is broken, so
that a camera waiting there for another wakes up. Ctrl-C reaches every process
of the terminal at once; only the parent acts on it (:func:`wait_for_stop`),
and the children ignore it from their start (:func:`start_processes`).
Otherwise some of them would quit in the middle of the barrier, and leave the
others waiting there for good. The parent acts on the first signal only: any
later one, a second Ctrl-C or the pair ``timeout`` sends, is answered with a
line saying the session is already stopping.
"""
import contextlib
import logging
import os
import signal
import threading
import time

import numpy as np
import multiprocessing as mp
from multiprocessing import util as mp_util

LOGGER = logging.getLogger(__name__)

def create_shared_buffer(shape, dtype):
    """Create shared memory buffer for camera frames"""
    # Convert numpy dtype to ctype
    ctype = np.ctypeslib.as_ctypes_type(dtype)
    size = int(np.prod(shape))
    return mp.Array(ctype, size, lock=False)

def create_camera_shared_ressources(num_cameras, frame_shape):
    """The shared memory the camera processes write and the pipeline reads.

    Returns:
        tuple: ``(camera_buffers, camera_timestamps, camera_locks,
        frame_counters, barrier, stop_event)``: per camera (lists, in camera
        order) its image buffer of ``frame_shape`` uint8, its capture time (a
        26-character ISO string), the lock guarding both and its frame
        counter; then the barrier the cameras start at and the event that
        stops the session.
    """
    camera_buffers = []
    camera_timestamps = []
    camera_locks = []
    frame_counters = [] 

    barrier = mp.Barrier(num_cameras)
    stop_event = mp.Event()
    
    for _ in range(num_cameras):
        # Create frame buffer
        camera_buffers.append(create_shared_buffer(frame_shape, np.uint8))
        # Create timestamp buffer
        camera_timestamps.append(mp.Array('c', 26))  # 26-character buffer
        camera_locks.append(mp.Lock())
        frame_counters.append(mp.Value('L', 0))  # Unsigned long counter
    
    return camera_buffers, camera_timestamps, camera_locks, frame_counters, barrier, stop_event


def abort_barrier(barrier, timeout=1.0):
    """Break ``barrier``, waking the processes waiting at it with
    ``threading.BrokenBarrierError``. Waits at most ``timeout`` seconds: a
    process killed while holding the barrier's lock would block it for good."""
    thread = threading.Thread(target=barrier.abort, daemon=True)
    thread.start()
    thread.join(timeout)


class StopRequest:
    """Whether a child process of a live session should stop; call it.

    Make it in the child's ``run()`` once it has something to finish before
    it ends: a camera to release, files being written. From then on SIGTERM
    asks the child to stop instead of ending it at once, and it ignores
    Ctrl-C, which is its parent's to handle (see the module docstring). It
    should stop once the session's ``stop_event`` is set, it got SIGTERM, or
    its parent is gone: without a parent, nothing would ever stop it, and its
    cameras would stay open.

    Args:
        stop_event: the session's stop event.
    """

    def __init__(self, stop_event):
        self._event = stop_event
        self._terminated = False
        self._parent = mp.parent_process()
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        # Only a flag: setting the event here could deadlock on its lock,
        # held by the code the signal interrupted.
        signal.signal(signal.SIGTERM, self._on_sigterm)
        # Once run() is over, the child's exit status stands. Python resets
        # the handler above early in its shutdown, which takes a spawned
        # camera about 0.5 s: the stop's SIGTERM would end it there, and its
        # status would read -SIGTERM. An ignored signal stays ignored.
        # multiprocessing runs this right after run() returns.
        mp_util.Finalize(None, signal.signal, args=(signal.SIGTERM, signal.SIG_IGN),
                         exitpriority=100)

    def _on_sigterm(self, signum, frame):
        self._terminated = True

    def __call__(self):
        return (self._terminated or self._event.is_set()
                or (self._parent is not None and not self._parent.is_alive()))


#: Seconds a stop waits for the processes before killing them.
STOP_TIMEOUT = 10.0


def _answer_signals(timeout=STOP_TIMEOUT):
    """From now on, answer Ctrl-C and SIGTERM with a line saying the session is
    already stopping, instead of acting on them."""
    message = f"[STOP] already stopping, this takes up to {timeout:.0f} s\n".encode()

    def answer(signum, frame):
        try:
            os.write(2, message)    # not the logger: the signal may have interrupted it
        except OSError:
            pass
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, answer)


def _stop_on_signal(signum, frame):
    """The session's first Ctrl-C or SIGTERM: stop. Any later one is answered,
    from before anything else runs (see :func:`_answer_signals`)."""
    _answer_signals()
    raise KeyboardInterrupt


def _stop_on_signals():
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, _stop_on_signal)


def start_processes(processes):
    """Start a live session's ``processes``, ignoring Ctrl-C from their start
    (see the module docstring)."""
    ctrl_c = signal.signal(signal.SIGINT, signal.SIG_IGN)      # inherited
    try:
        for process in processes:
            process.start()
    finally:
        signal.signal(signal.SIGINT, ctrl_c)


def wait_for_stop(processes, stop_event, logger=None):
    """Wait, in a live session's parent, until the session should stop: on
    Ctrl-C or SIGTERM, once ``stop_event`` is set, once one of
    ``processes`` has ended, as the others cannot go on without it, or once
    every camera replays a recording that has ended.

    From the first of those signals on, the parent only answers them: the stop
    that follows (:func:`stop_processes`) takes a bounded time, and
    interrupting it would leave the processes running.
    """
    logger = logger or LOGGER
    asked = []

    # Only a flag, as in StopRequest: raised inside stop_event.is_set(), an
    # exception could leave the event's lock held, and the stop waiting for it.
    def ask(signum, frame):
        _answer_signals()
        asked.append(signum)

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, ask)
        while not (asked or stop_event.is_set()):
            ended = [process for process in processes if not process.is_alive()]
            for process in ended:
                (logger.info if process.exitcode == 0 else logger.error)(
                    "[STOP] %s ended (exit code %s); stopping the session",
                    process.name, process.exitcode)
            if ended:
                break
            # A replay's cameras (Camera.recording_ended): they do not come back.
            recordings = [process.recording_ended for process in processes
                          if hasattr(process, "recording_ended")]
            if recordings and all(recording.is_set() for recording in recordings):
                logger.info("[STOP] every recording has ended; stopping the session")
                break
            time.sleep(0.1)
        if asked:
            logger.info("[STOP] stopping the session")
    finally:
        _answer_signals()


def stop_processes(processes, stop_event, barrier, timeout=STOP_TIMEOUT, logger=None):
    """Stop a live session's processes, from the parent.

    Sets ``stop_event``, breaks ``barrier`` and sends every process SIGTERM:
    one with a :class:`StopRequest` finishes what it was doing, releases its
    camera and writes its files; one still loading has nothing to finish and
    ends at once. One still running after ``timeout`` seconds is killed, and
    the log says so. Ctrl-C and SIGTERM are only answered meanwhile, for the
    reason :func:`wait_for_stop` gives. Processes never started are skipped.

    Returns:
        list: the processes that had to be killed.
    """
    logger = logger or LOGGER
    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)}
    _answer_signals(timeout)
    try:
        started = [process for process in processes if process.pid is not None]
        stop_event.set()
        abort_barrier(barrier)
        for process in started:
            process.terminate()
        deadline = time.monotonic() + timeout
        for process in started:
            process.join(max(deadline - time.monotonic(), 0.0))
        forced = [process for process in started if process.is_alive()]
        for process in forced:
            logger.warning("[STOP] %s did not stop within %.0f s; killing it",
                           process.name, timeout)
            process.kill()
            process.join()
        return forced
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


def run_session(processes, stop_event, barrier, while_running=None, logger=None):
    """Run a live session, from its parent: start ``processes``, wait until the
    session should stop (:func:`wait_for_stop`), then stop them all
    (:func:`stop_processes`).

    Args:
        processes: the session's processes, not started yet.
        stop_event: set when the session should stop.
        barrier: the one the cameras start at, broken to stop them.
        logger: where the messages go.
        while_running: a context manager held while the session runs, such
            as the terminal's hotkeys.

    Once every process has stopped, Ctrl-C and SIGTERM do again what they did
    before: a script that goes on after its session can still be interrupted.

    Returns:
        int: the script's exit status: 1 when a process failed or had to be
        killed, else 0.
    """
    logger = logger or LOGGER
    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGINT, signal.SIGTERM)}
    try:
        try:
            start_processes(processes)
            # Ctrl-C stops the session from here on, while ``while_running``
            # starts too, not from the wait only.
            _stop_on_signals()
            with while_running or contextlib.nullcontext():
                wait_for_stop(processes, stop_event, logger)
        except KeyboardInterrupt:
            _answer_signals()
            logger.info("[STOP] stopping the session")
    finally:
        forced = stop_processes(processes, stop_event, barrier, logger=logger)
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
    # Every process's, once all have ended: the first to end is not always
    # the one that failed. SIGTERM is how stop_processes ends one still loading.
    failed = [process for process in processes
              if process.exitcode not in (None, 0, -signal.SIGTERM)]
    return int(bool(failed or forced))
