"""An offline run in which no frame is ever calibrated still ends cleanly.

Nobody seen in a whole trial (an estimator that never finds the person, here
replayed through ``--landmarks``): every frame is LOST, the model is never
calibrated. The run used to stop after writing its CSV files, on the model it
then wrote into run_info.json, and wrote no run_info.json. It now writes one,
with no model, and says so.

Needs the sample trial (scripts/bash/fetch_sample.sh); no GPU.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "data" / "comfi_sample"
TRIAL = SAMPLE / "videos" / "2112" / "RobotWelding"
CAMERAS = (0, 2, 4, 6)

pytestmark = pytest.mark.skipif(not TRIAL.is_dir(), reason=f"needs the sample in {SAMPLE}")


def test_a_trial_nobody_is_seen_in_writes_its_files_and_no_model(tmp_path):
    sys.path.insert(0, str(REPO / "src"))
    from rtcosmik.config_loader import settings
    from rtcosmik.front_end.precomputed import write_landmarks

    frames = len(pd.read_csv(TRIAL / "camera_0_timestamps.csv"))
    landmarks = tmp_path / "nobody"
    for camera in CAMERAS:
        write_landmarks(landmarks, camera, np.zeros((frames, len(settings.marker_names), 3)),
                        np.zeros(frames, bool), settings.marker_names, "nobody")
    out = tmp_path / "out"

    run = subprocess.run(
        [sys.executable, str(REPO / "scripts/python/core/run_pipeline.py"), "--dataset", str(SAMPLE),
         "--participant", "2112", "--task", "RobotWelding", "--landmarks", str(landmarks),
         "--out", str(out)],
        capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL,
        env={**os.environ, "BROWSER": "true",
             "PYTHONPATH": f"{REPO / 'src'}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"})

    assert run.returncode == 0, run.stderr[-2000:]
    assert "no frame was calibrated" in run.stderr
    rows = pd.read_csv(out / "joint_angles.csv")
    assert len(rows) == frames and set(rows["status"]) == {"lost"}
    info = json.loads((out / "run_info.json").read_text())
    assert (info["root_placement_rotation"], info["joint_names"], info["joint_placements"]) == (
        None, None, None)
    assert info["frames_read"] == frames
