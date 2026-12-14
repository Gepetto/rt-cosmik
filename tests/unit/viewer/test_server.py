"""The Rerun viewer's server: on this computer only, and never outliving its run."""
import os
import subprocess
import sys
import time
from urllib.parse import quote

import psutil

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")))

from rtcosmik.viewer.server import RerunServer      # noqa: E402


def listening(pid):
    """The addresses ``(ip, port)`` a process listens on."""
    return {tuple(connection.laddr) for connection in psutil.Process(pid).connections("inet")
            if connection.status == psutil.CONN_LISTEN}


def gone(pid, timeout=5.0):
    """Whether process ``pid`` has ended within ``timeout`` seconds."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            return True
        time.sleep(0.05)
    return False


def test_the_viewer_is_served_on_this_computer_only():
    server = RerunServer()
    try:
        addresses = listening(server.pid)
        assert {ip for ip, _ in addresses} == {"127.0.0.1"}
        assert {server.grpc_port, server.web_port} <= {port for _, port in addresses}
        assert server.web_url.startswith(f"http://127.0.0.1:{server.web_port}/")
        assert quote(server.grpc_url, safe="") in server.web_url
    finally:
        server.close()
    assert gone(server.pid)


def test_a_second_run_takes_other_ports():
    first, second = RerunServer(), RerunServer()
    try:
        assert {first.grpc_port, first.web_port}.isdisjoint({second.grpc_port, second.web_port})
        assert {second.grpc_port, second.web_port} <= {port for _, port in listening(second.pid)}
    finally:
        first.close()
        second.close()


def test_a_killed_run_leaves_no_server():
    # As a run killed by the system, or by kill -9: no cleanup code runs.
    run = subprocess.run(
        [sys.executable, "-c",
         "import os, signal\n"
         "from rtcosmik.viewer.server import RerunServer\n"
         "print(RerunServer().pid, flush=True)\n"
         "os.kill(os.getpid(), signal.SIGKILL)\n"],
        capture_output=True, text=True, timeout=60,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert run.returncode == -9
    assert gone(int(run.stdout.split()[0]))


def _log_then_wait(grpc_url, logged):
    """What a live session's pipeline process does with the viewer, then wait to be killed."""
    import rerun as rr
    recording = rr.RecordingStream("rtcosmik_test")
    recording.connect_grpc(grpc_url)
    recording.log("world/points", rr.Points3D([[0.0, 0.0, 0.0]]))
    recording.flush(timeout_sec=5.0)
    logged.set()
    time.sleep(60)


def test_a_killed_pipeline_leaves_the_sessions_server_serving():
    # The server belongs to the session's parent: it outlives a pipeline that
    # crashed, and closes with the session.
    import multiprocessing as mp
    import signal
    server = RerunServer()
    try:
        context = mp.get_context("spawn")
        logged = context.Event()
        pipeline = context.Process(target=_log_then_wait, args=(server.grpc_url, logged))
        pipeline.start()
        assert logged.wait(30)
        os.kill(pipeline.pid, signal.SIGKILL)
        pipeline.join()
        assert {server.grpc_port, server.web_port} <= {port for _, port in listening(server.pid)}
    finally:
        server.close()
    assert gone(server.pid)


SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "src"))

# A viewer that takes nothing (a socket that never reads): the extreme of one
# behind a slow link. Rerun's flush then times out, and its disconnect and its
# own flush at exit would wait for good.
STUCK_VIEWER = """
import logging, socket, sys
import numpy as np
import rerun as rr
from rtcosmik.viewer.server import flush_recording
logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
viewer = socket.socket(); viewer.bind(("127.0.0.1", 0)); viewer.listen()
recording = rr.RecordingStream("stuck")
recording.connect_grpc(f"rerun+http://127.0.0.1:{viewer.getsockname()[1]}/proxy")
for _ in range(50):
    recording.log("image", rr.Image(np.zeros((360, 640, 3), np.uint8) + _))
print("sent all:", flush_recording(recording, logging.getLogger("viewer"), timeout_sec=1.0))
"""


def test_a_viewer_that_takes_nothing_does_not_hold_the_process_up():
    run = subprocess.run([sys.executable, "-c", STUCK_VIEWER], capture_output=True, text=True,
                         timeout=60, env={**os.environ, "PYTHONPATH": SRC})
    assert run.returncode == 0, run.stderr[-2000:]
    assert "sent all: False" in run.stdout
    assert "[VIZ] the viewer had not received everything 1 s after the end" in run.stdout
