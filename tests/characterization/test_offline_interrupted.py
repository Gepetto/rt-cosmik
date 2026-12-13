"""Ctrl-C ends an offline run cleanly (ticket 70).

The sample trial runs from its recorded landmarks (``--landmarks``) and gets a
SIGINT once it is processing frames, then a second one: the run must end with
status 130, every file on the same frame, and run_info.json marked interrupted.

Needs the sample trial (scripts/bash/fetch_sample.sh) and the front-end
fixture (see test_pipeline_characterization.py); no GPU.
"""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest

from replay import fixture_dir, write_recorded_landmarks

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "data" / "comfi_sample"
TRIAL = SAMPLE / "videos" / "2112" / "RobotWelding"

pytestmark = pytest.mark.skipif(
    not TRIAL.is_dir() or not (fixture_dir() / "frontend.npz").is_file(),
    reason=f"needs the sample in {SAMPLE} and the front-end fixture")


def _rows(path):
    try:
        with open(path) as handle:
            return sum(1 for _ in handle) - 1
    except FileNotFoundError:
        return 0


def test_ctrl_c_ends_an_offline_run_with_every_file_on_the_same_frame(tmp_path):
    cameras = write_recorded_landmarks(tmp_path / "landmarks")
    out = tmp_path / "out"
    run = subprocess.Popen(
        [sys.executable, str(REPO / "scripts/python/core/run_pipeline.py"), "--dataset", str(SAMPLE),
         "--participant", "2112", "--task", "RobotWelding", "--cameras", *map(str, cameras),
         "--landmarks", str(tmp_path / "landmarks"), "--out", str(out)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, stdin=subprocess.DEVNULL,
        env={**os.environ, "BROWSER": "true",
             "PYTHONPATH": f"{REPO / 'src'}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"})
    try:
        deadline = time.monotonic() + 300
        while _rows(out / "reba.csv") < 100 and run.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        run.send_signal(signal.SIGINT)
        time.sleep(0.05)
        run.send_signal(signal.SIGINT)        # ignored while the run finishes
        _, stderr = run.communicate(timeout=120)
    finally:
        if run.poll() is None:
            run.kill()

    assert run.returncode == 130, stderr[-3000:]
    assert "[STOP] interrupted after" in stderr and "Traceback" not in stderr, stderr[-3000:]
    info = json.loads((out / "run_info.json").read_text())
    frames = len(pd.read_csv(TRIAL / "camera_0_timestamps.csv"))
    assert info["interrupted"] is True and 100 <= info["frames_read"] < frames
    for name in ("markers.csv", "joint_angles.csv", "reba.csv"):
        assert _rows(out / name) == info["frames_written"] == info["frames_read"], name
