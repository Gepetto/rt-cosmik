"""An offline run survives a viewer that fails (ticket 69).

The sample trial runs from its recorded landmarks (the fixture's NLF output,
replayed through ``--landmarks``), with a viewer whose server cannot start, one
whose every call raises, and one whose calls never return. Each run must write
its files and say that the viewer is off. A working viewer is served on this
computer and closed with the run; from a terminal it stays open until Enter.

Needs the sample trial (scripts/bash/fetch_sample.sh) and the front-end
fixture (see test_pipeline_characterization.py); no GPU.
"""
import json
import os
import pty
import select
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import psutil
import pytest

from replay import fixture_dir, write_recorded_landmarks

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "data" / "comfi_sample"
TRIAL = SAMPLE / "videos" / "2112" / "RobotWelding"

pytestmark = pytest.mark.skipif(
    not TRIAL.is_dir() or not (fixture_dir() / "frontend.npz").is_file(),
    reason=f"needs the sample in {SAMPLE} and the front-end fixture")

#: Runs run_pipeline.py (argv[2:]) with the viewer broken as argv[1] says ("none": working).
LAUNCHER = '''
import runpy, sys, threading
import rerun
from rtcosmik.viewer import server

MODE = sys.argv[1]


def cannot_start(self, *args, **kwargs):
    raise ConnectionError("no viewer server could be started")


def broken(self, *args, **kwargs):
    if MODE == "raise":
        raise RuntimeError("the viewer's connection is broken")
    threading.Event().wait()


if MODE == "start":
    server.RerunServer.__init__ = cannot_start
elif MODE in ("raise", "hang"):
    rerun.RecordingStream.log = broken
sys.argv = ["run_pipeline.py"] + sys.argv[2:]
runpy.run_path("{script}", run_name="__main__")
'''
SAYS = {"start": "[VIZ] no viewer (ConnectionError",
        "raise": "[VIZ] the viewer failed (RuntimeError",
        "hang": "[VIZ] the viewer stopped answering"}


@pytest.fixture(scope="module")
def landmarks(tmp_path_factory):
    """The fixture's recorded NLF output, as one landmark file per camera."""
    out = tmp_path_factory.mktemp("landmarks")
    return out, write_recorded_landmarks(out)


@pytest.mark.parametrize("mode", SAYS)
def test_an_offline_run_survives_a_broken_viewer(mode, landmarks, tmp_path):
    directory, cameras = landmarks
    launcher = tmp_path / "launch.py"
    launcher.write_text(LAUNCHER.replace("{script}", str(REPO / "scripts/python/core/run_pipeline.py")))
    out = tmp_path / "out"

    run = subprocess.run(
        [sys.executable, str(launcher), mode, "--dataset", str(SAMPLE), "--participant", "2112",
         "--task", "RobotWelding", "--cameras", *map(str, cameras), "--landmarks", str(directory),
         "--out", str(out)],
        capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL,
        env={**os.environ, "BROWSER": "true",
             "PYTHONPATH": f"{REPO / 'src'}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"})

    assert run.returncode == 0, run.stderr[-3000:]
    assert SAYS[mode] in run.stderr, run.stderr[-3000:]
    frames = len(pd.read_csv(TRIAL / "camera_0_timestamps.csv"))
    for name in ("markers.csv", "joint_angles.csv", "reba.csv"):
        rows = pd.read_csv(out / name)
        assert len(rows) == frames and (rows["status"] == "tracking").sum() > 0.9 * frames, name
    info = json.loads((out / "run_info.json").read_text())
    assert info["frames_read"] == frames and info["joint_names"]


def servers():
    """The process ids of the Rerun servers running."""
    return {process.pid for process in psutil.process_iter(["exe", "cmdline"])
            if "rerun_cli" in " ".join(process.info["cmdline"] or [])}


def command(launcher, landmarks, out, mode="none"):
    directory, cameras = landmarks
    return [sys.executable, str(launcher), mode, "--dataset", str(SAMPLE), "--participant", "2112",
            "--task", "RobotWelding", "--cameras", *map(str, cameras), "--landmarks",
            str(directory), "--out", str(out)]


ENV = {**os.environ, "BROWSER": "true",
       "PYTHONPATH": f"{REPO / 'src'}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}


@pytest.fixture
def launcher(tmp_path):
    path = tmp_path / "launch.py"
    path.write_text(LAUNCHER.replace("{script}", str(REPO / "scripts/python/core/run_pipeline.py")))
    return path


def test_an_offline_run_serves_its_viewer_and_closes_it(launcher, landmarks, tmp_path):
    before = servers()
    run = subprocess.run(command(launcher, landmarks, tmp_path / "out"), capture_output=True,
                         text=True, timeout=600, stdin=subprocess.DEVNULL, env=ENV)

    assert run.returncode == 0, run.stderr[-3000:]
    assert "[VIZ] viewer at http://127.0.0.1:" in run.stderr, run.stderr[-3000:]
    assert servers() - before == set()      # without a terminal, closed with the run


def test_from_a_terminal_the_viewer_stays_open_until_enter(launcher, landmarks, tmp_path):
    before = servers()
    terminal, attached = pty.openpty()
    run = subprocess.Popen(command(launcher, landmarks, tmp_path / "out"), stdin=attached,
                           stdout=attached, stderr=attached, env=ENV)
    os.close(attached)
    said = b""
    deadline = time.monotonic() + 600
    try:
        while b"press Enter to close it" not in said and time.monotonic() < deadline:
            if select.select([terminal], [], [], 1.0)[0]:
                try:
                    said += os.read(terminal, 65536)
                except OSError:             # the run has ended: nothing more to read
                    break
        assert b"press Enter to close it" in said, said[-3000:].decode(errors="replace")
        assert len(servers() - before) == 1      # the run is over, its viewer still open
        assert (tmp_path / "out" / "run_info.json").is_file()

        os.write(terminal, b"\n")
        deadline = time.monotonic() + 60
        while run.poll() is None and time.monotonic() < deadline:
            if select.select([terminal], [], [], 0.5)[0]:
                try:
                    os.read(terminal, 65536)        # drained, or the run blocks writing
                except OSError:
                    break
        assert run.wait(timeout=5) == 0
        assert servers() - before == set()
    finally:
        if run.poll() is None:
            run.kill()
        os.close(terminal)
