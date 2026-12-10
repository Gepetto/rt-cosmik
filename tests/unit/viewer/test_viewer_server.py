"""The viewer's server belongs to the session's parent, not to the pipeline.

meshcat stops the server it starts only on a normal exit (``atexit``): a
pipeline that crashed or was killed left it running, holding its port, and the
next session's viewer moved to another one (slice 9h-2).
"""
import multiprocessing as mp
import os
import signal

import numpy as np

from rtcosmik.viewer.viewer import ViewerServer


def _servers():
    """Process ids of the meshcat servers running."""
    found = set()
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as cmdline:
                if b"meshcat.servers.zmqserver" in cmdline.read():
                    found.add(int(pid))
        except OSError:
            pass
    return found


def _draw(zmq_url, drawn):
    """What the pipeline's viewer does, then wait to be killed."""
    import time
    import meshcat
    import meshcat.geometry as g
    vis = meshcat.Visualizer(zmq_url=zmq_url)
    vis["markers"].set_object(g.PointCloud(position=np.zeros((3, 1)), color=np.ones((3, 1))))
    drawn.set()
    time.sleep(60)


def test_a_killed_pipeline_leaves_no_viewer_server():
    before = _servers()
    server = ViewerServer()
    drawn = mp.Event()
    pipeline = mp.Process(target=_draw, args=(server.zmq_url, drawn))
    pipeline.start()
    assert drawn.wait(20)

    os.kill(pipeline.pid, signal.SIGKILL)
    pipeline.join()
    assert len(_servers() - before) == 1          # the session's, still serving

    server.close()
    assert _servers() - before == set()
