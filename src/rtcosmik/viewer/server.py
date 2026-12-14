"""The Rerun viewer's server for one run, on this computer only.

The server is Rerun's own program, run as a process of its own: it hosts the
web viewer, and the gRPC proxy the run logs to and the viewer reads from. It is
bound to 127.0.0.1, so nobody else on the network can see the camera images:
from another computer, forward both ports over SSH. It ends with the run that
started it, however that ends (Linux's parent-death signal), so a killed run
leaves no server holding its ports.
"""
import ctypes
import os
import signal
import socket
import subprocess
import time
from urllib.parse import quote

#: The ports tried first; the next free ones are taken when they are in use.
WEB_PORT, GRPC_PORT = 9090, 9876
#: Seconds to wait for the server to listen.
START_TIMEOUT = 10.0


def _rerun_program():
    """The Rerun program installed with the Python package (rerun-sdk)."""
    import rerun_cli
    return os.path.join(os.path.dirname(rerun_cli.__file__), "rerun")


def _free_port(start, taken=()):
    """The first port from ``start`` free on 127.0.0.1, other than ``taken``."""
    for port in range(start, start + 100):
        if port in taken:
            continue
        with socket.socket() as probe:
            # As a server binds: a port left in TIME_WAIT by a closed connection
            # is free, one another server listens on is not.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"no free port from {start} to {start + 99}")


def _end_with_parent():
    """In the server's process, before it starts: end it when its parent ends."""
    PR_SET_PDEATHSIG = 1
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGTERM)


class RerunServer:
    """Start a Rerun server for this run: the web viewer and the gRPC proxy.

    Attributes:
        web_url: what to open in a browser: the web viewer, connected to the run.
        grpc_url: where the run logs to (``rerun.RecordingStream.connect_grpc``).
        web_port, grpc_port: the ports, on 127.0.0.1.
        pid: the server's process.

    Raises:
        RuntimeError: the server did not start listening in time.
    """

    def __init__(self):
        self.grpc_port = _free_port(GRPC_PORT)
        self.web_port = _free_port(WEB_PORT, taken={self.grpc_port})
        self._process = subprocess.Popen(
            [_rerun_program(), "--serve-web", "--bind", "127.0.0.1",
             "--port", str(self.grpc_port), "--web-viewer-port", str(self.web_port)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            preexec_fn=_end_with_parent)
        self.pid = self._process.pid
        self.grpc_url = f"rerun+http://127.0.0.1:{self.grpc_port}/proxy"
        self.web_url = f"http://127.0.0.1:{self.web_port}/?url={quote(self.grpc_url, safe='')}"
        try:
            self._wait_listening()
        except Exception:
            self.close()
            raise

    def _wait_listening(self):
        deadline = time.monotonic() + START_TIMEOUT
        for port in (self.grpc_port, self.web_port):
            while True:
                if self._process.poll() is not None:
                    raise RuntimeError(f"the Rerun server exited with status "
                                       f"{self._process.returncode}")
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise RuntimeError(f"the Rerun server did not listen on port {port} "
                                           f"within {START_TIMEOUT:g} s")
                    time.sleep(0.05)

    def close(self):
        """Stop the server."""
        self._process.kill()
        self._process.wait()


def start_viewer(logger):
    """Start this run's viewer server, logging its URL; None when it cannot be
    started: the run goes on without a viewer, with a warning."""
    try:
        server = RerunServer()
    except Exception as exc:
        logger.warning("[VIZ] no viewer (%s: %s); the run goes on without it",
                       type(exc).__name__, exc)
        return None
    logger.info("[VIZ] viewer at %s (from another computer, forward ports %d and %d)",
                server.web_url, server.web_port, server.grpc_port)
    return server


def keep_open(server):
    """From a terminal, keep the viewer open until Enter (or Ctrl-C), to look
    back through the run; without one, return at once."""
    import sys
    if not sys.stdin.isatty():
        return
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        input(f"\nThe viewer stays open at {server.web_url}\npress Enter to close it. ")
    except (EOFError, KeyboardInterrupt):
        pass


def flush_recording(recording, logger, timeout_sec=5.0):
    """Send the viewer what ``recording`` still holds, waiting ``timeout_sec`` at most.

    A viewer behind a slow link may not have taken it all by then: the rest is
    not sent, with a warning, and Rerun's own flush at exit is turned off, as
    it would wait for it for good (so would ``recording.disconnect()``).

    Returns:
        bool: whether everything was sent; only then disconnect ``recording``.
    """
    import rerun as rr
    try:
        recording.flush(timeout_sec=timeout_sec)
        return True
    except RuntimeError:
        logger.warning("[VIZ] the viewer had not received everything %.0f s after the end "
                       "(a slow link?); the rest is not sent", timeout_sec)
        rr.unregister_shutdown()
        return False


def connect_recording(url, logger):
    """A recording stream to the viewer's server at ``url`` (``RerunServer.grpc_url``),
    or None: none given, or a failure, with a warning."""
    if url is None:
        return None
    try:
        import rerun as rr
        recording = rr.RecordingStream("rtcosmik")
        recording.connect_grpc(url)
        return recording
    except Exception as exc:
        logger.warning("[VIZ] no viewer (%s: %s); going on without it",
                       type(exc).__name__, exc)
        return None
