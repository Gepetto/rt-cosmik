"""A live session draws in the viewer it serves.

The sample trial is replayed through the live path (``--online --replay``), its
cameras paced at their recorded rate, and stopped with Ctrl-C once the
pipeline reports its throughput: the session served its viewer on this
computer, the pipeline drew in it, and nothing of it is left. Needs the sample
trial and the GPU (NLF): opt-in, RTCOSMIK_GPU_TESTS=1.
"""
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SAMPLE = REPO / "data" / "comfi_sample"
TRIAL = SAMPLE / "videos" / "2112" / "RobotWelding"

pytestmark = pytest.mark.skipif(
    os.environ.get("RTCOSMIK_GPU_TESTS") != "1" or not TRIAL.is_dir(),
    reason="set RTCOSMIK_GPU_TESTS=1, with the sample trial: runs NLF on the GPU")


def answers(url):
    """Whether the viewer's page is served at ``url``."""
    try:
        with urllib.request.urlopen(url, timeout=5) as page:
            return page.status == 200
    except OSError:
        return False


def test_a_live_session_serves_its_viewer_and_closes_it(tmp_path):
    settings = tmp_path / "settings.py"      # a live session records into output_dir
    settings.write_text("from rtcosmik.config_loader import DefaultSettings\n\n\n"
                        "class Settings(DefaultSettings):\n"
                        f"    output_dir = {str(tmp_path / 'output')!r}\n")
    run = subprocess.Popen(
        [sys.executable, "-u", str(REPO / "scripts/python/core/run_pipeline.py"), "--online",
         "--replay", str(TRIAL), "--cam-params", str(SAMPLE / "cam_params" / "2112"),
         "--subject", str(SAMPLE / "metadata" / "2112.yaml"), "--cameras", "0", "2", "4", "6"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        env={**os.environ, "BROWSER": "true", "RTCOSMIK_SETTINGS_PATH": str(settings)})
    said = []
    reader = threading.Thread(target=lambda: said.extend(run.stdout), daemon=True)
    reader.start()
    try:
        deadline = time.monotonic() + 300
        while not any("[TIME]" in line for line in said):   # calibrated, and processing
            assert run.poll() is None and time.monotonic() < deadline, "".join(said)[-3000:]
            time.sleep(0.5)
        url = re.search(r"\[VIZ\] viewer at (http://127\.0\.0\.1:\d+)", "".join(said)).group(1)
        assert answers(url)
        time.sleep(3)

        run.send_signal(signal.SIGINT)
        assert run.wait(timeout=120) == 0, "".join(said)[-3000:]
    finally:
        if run.poll() is None:
            run.kill()
    reader.join(timeout=10)
    log = "".join(said)

    drawn = re.search(r"\[VIZ\] (\d+) display updates", log)
    assert drawn and int(drawn.group(1)) > 0, log[-3000:]   # the pipeline drew in it
    assert "the viewer failed" not in log and "stopped answering" not in log
    assert not answers(url)                                  # closed with the session
