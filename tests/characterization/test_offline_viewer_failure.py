"""An offline run survives a viewer that fails (ticket 69).

The sample trial runs from its recorded landmarks (the fixture's NLF output,
replayed through ``--landmarks``), with meshcat's viewer replaced by one that
cannot start, one whose every call raises (as when two runs shared its server),
and one whose calls never return (as once its server has died). Each run must
write its files and say that the viewer is off.

Needs the sample trial (scripts/bash/fetch_sample.sh) and the front-end
fixture (see test_pipeline_characterization.py); no GPU.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from replay import fixture_dir

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "data" / "comfi_sample"
TRIAL = SAMPLE / "videos" / "2112" / "RobotWelding"

pytestmark = pytest.mark.skipif(
    not TRIAL.is_dir() or not (fixture_dir() / "frontend.npz").is_file(),
    reason=f"needs the sample in {SAMPLE} and the front-end fixture")

#: Runs run_pipeline.py (argv[2:]) with meshcat's viewer broken as argv[1] says.
LAUNCHER = '''
import runpy, sys, threading
import meshcat

MODE = sys.argv[1]


class BrokenViewer:
    """A meshcat viewer that cannot start, or whose every call raises or never returns."""

    def __init__(self, *args, **kwargs):
        if MODE == "start":
            raise ConnectionError("no meshcat server could be started")

    def url(self):
        return "http://127.0.0.1:7000/static/"

    def __getitem__(self, path):
        return self

    def __getattr__(self, name):
        def call(*args, **kwargs):
            if MODE == "raise":
                raise RuntimeError("Operation cannot be accomplished in current state")
            threading.Event().wait()
        return call


meshcat.Visualizer = BrokenViewer
sys.argv = ["run_pipeline.py"] + sys.argv[2:]
runpy.run_path("{script}", run_name="__main__")
'''

SAYS = {"start": "[VIZ] no viewer (ConnectionError",
        "raise": "[VIZ] the viewer failed (RuntimeError",
        "hang": "[VIZ] the viewer stopped answering"}


@pytest.fixture(scope="module")
def landmarks(tmp_path_factory):
    """The fixture's recorded NLF output, as one landmark file per camera."""
    sys.path.insert(0, str(REPO / "src"))
    from rtcosmik.config_loader import settings
    from rtcosmik.front_end.precomputed import write_landmarks

    directory = fixture_dir()
    cameras = json.loads((directory / "meta.json").read_text())["trial"]["cameras"]
    with np.load(directory / "frontend.npz") as data:
        frontend = {key: data[key] for key in data.files}
    out = tmp_path_factory.mktemp("landmarks")
    for c, camera in enumerate(cameras):
        write_landmarks(out, camera, frontend["poses3d"][:, c], frontend["poses3d_present"][:, c],
                        settings.marker_names, "NLF, recorded (sample fixture)",
                        pixels=frontend["keypoints"][:, c],
                        uncertainties=frontend["uncertainties"][:, c])
    return out, cameras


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
