"""The fetch scripts: checked downloads, and a repository that is not a Git checkout.

``fetch_checked`` (scripts/bash/download.sh) is driven with local ``file://``
URLs, so no test needs the network. The scripts are run from a copy of the
repository's scripts outside any Git checkout, as a downloaded archive is.
"""
import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
BASH = REPO / "scripts" / "bash"


def _fetch(directory, name, source, sha):
    return subprocess.run(
        ["bash", "-c", 'source "$1"; set -e; fetch_checked "$2" "$3" "$4" "$5"', "-",
         str(BASH / "download.sh"), str(directory), name, f"file://{source}", sha],
        capture_output=True, text=True)


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "upstream" / "model.bin"
    path.parent.mkdir()
    path.write_bytes(os.urandom(4096))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_a_download_is_checked_then_kept(source, tmp_path):
    path, sha = source
    out = tmp_path / "weights"

    first = _fetch(out, "model.bin", path, sha)
    assert first.returncode == 0, first.stderr
    assert (out / "model.bin").read_bytes() == path.read_bytes()
    assert not (out / "model.bin.part").exists()

    path.unlink()                                     # nothing left to download
    again = _fetch(out, "model.bin", path, sha)
    assert again.returncode == 0 and "[OK] model.bin already present" in again.stdout


def test_a_corrupt_file_is_downloaded_again(source, tmp_path):
    path, sha = source
    out = tmp_path / "weights"
    out.mkdir()
    (out / "model.bin").write_bytes(b"cut short")

    run = _fetch(out, "model.bin", path, sha)

    assert run.returncode == 0, run.stderr
    assert (out / "model.bin").read_bytes() == path.read_bytes()


@pytest.mark.parametrize("case", ["another file", "no such file"])
def test_a_wrong_or_failed_download_leaves_nothing(source, tmp_path, case):
    path, sha = source
    out = tmp_path / "weights"
    if case == "another file":
        sha = "0" * 64
    else:
        path = path.with_name("gone.bin")

    run = _fetch(out, "model.bin", path, sha)

    assert run.returncode == 2
    assert "[ERR] model.bin" in run.stderr
    assert not (out / "model.bin").exists() and not (out / "model.bin.part").exists()


@pytest.fixture
def unpacked(tmp_path):
    """The repository's scripts outside any Git checkout, as in a downloaded archive."""
    root = tmp_path / "rt-cosmik-main"
    shutil.copytree(BASH, root / "scripts" / "bash")
    assert subprocess.run(["git", "-C", str(root), "rev-parse"], capture_output=True).returncode != 0
    return root


@pytest.mark.parametrize("script", ["fetch_models.sh", "fetch_instanthmr.sh", "fetch_fah.sh"])
def test_the_scripts_find_their_repository_without_git(unpacked, script):
    run = subprocess.run(["bash", str(unpacked / "scripts" / "bash" / script), "--help"],
                         capture_output=True, text=True, env={**os.environ, "WEIGHTS_DIR": ""})
    assert run.returncode == 0, run.stderr
    assert f"{unpacked}/weights" in run.stdout


@pytest.mark.parametrize("script", ["fetch_instanthmr.sh", "fetch_fah.sh"])
def test_an_unknown_option_is_refused_with_the_usage(unpacked, script):
    run = subprocess.run(["bash", str(unpacked / "scripts" / "bash" / script), "--bogus"],
                         capture_output=True, text=True)
    assert run.returncode == 2 and run.stderr.startswith("usage:")


INSTANTHMR = REPO / "weights" / "instanthmr"


@pytest.mark.skipif(not (INSTANTHMR / "mhr-body.onnx").is_file(),
                    reason="needs InstantHMR's files (scripts/bash/fetch_instanthmr.sh)")
def test_instanthmr_files_already_there_are_kept_without_git(unpacked, tmp_path):
    """Run for real: every file is there and checked, so nothing is downloaded."""
    weights = tmp_path / "weights"
    (weights / "instanthmr").mkdir(parents=True)
    for file in INSTANTHMR.iterdir():
        if file.is_file():
            (weights / "instanthmr" / file.name).symlink_to(file)

    run = subprocess.run(["bash", str(unpacked / "scripts" / "bash" / "fetch_instanthmr.sh")],
                         capture_output=True, text=True, timeout=120,
                         env={**os.environ, "WEIGHTS_DIR": str(weights)})

    assert run.returncode == 0, run.stderr
    assert run.stdout.count("already present") == 4 and "[DL]" not in run.stdout


@pytest.fixture
def fetch_engines(unpacked, tmp_path):
    """Run fetch_models.sh for one camera, with the weights there and stand-ins
    for Python and the exporter; returns the engines it built."""
    weights, tools = tmp_path / "weights", tmp_path / "tools"
    for name in ("nlf/nlf_s_multi_0.2.2.torchscript", "yolo/yolov10n.pt", "yolo/yolo11n.pt", "yolo/yolo26n.pt"):
        (weights / name).parent.mkdir(parents=True, exist_ok=True)
        (weights / name).touch()
    tools.mkdir()
    for name, text in {
            "sha256sum": "",
            "python3": 'case "$*" in *config_loader*) echo yolov10n 640 736x1280 ;; *get_device_name*) echo "$BUILT_FOR" ;; esac',
            "yolo": 'for a in "$@"; do case "$a" in model=*) m="${a#model=}" ;; esac; done\n'
                    'echo "$BUILT_FOR" > "${m%.pt}.engine"'}.items():
        (tools / name).write_text(f"#!/usr/bin/env bash\n{text}\n")
        (tools / name).chmod(0o755)

    def run(built_for):
        done = subprocess.run(["bash", str(unpacked / "scripts" / "bash" / "fetch_models.sh")],
                              capture_output=True, text=True, timeout=60,
                              env={**os.environ, "PATH": f"{tools}:{os.environ['PATH']}", "BATCHES": "1",
                                   "WEIGHTS_DIR": str(weights), "NLF_DIR": "", "YOLO_DIR": "",
                                   "BUILT_FOR": built_for})
        assert done.returncode == 0, done.stderr
        return done.stdout.count("Exporting yolov10n"), {
            e.name: e.read_text().strip() for e in (weights / "yolo").glob("*.engine")}
    return run


def test_the_detector_engines_are_built_again_for_another_tensorrt_or_gpu(fetch_engines):
    """An engine loads only in the TensorRT that built it, on the GPU it was built for."""
    engines = ("yolov10n_b1.engine", "yolov10n_tiled_736x1280.engine")
    assert fetch_engines("10.15,A") == (2, dict.fromkeys(engines, "10.15,A"))
    assert fetch_engines("10.15,A") == (0, dict.fromkeys(engines, "10.15,A"))   # kept
    assert fetch_engines("10.16,A") == (2, dict.fromkeys(engines, "10.16,A"))
    assert fetch_engines("10.16,B") == (2, dict.fromkeys(engines, "10.16,B"))
