"""``run_preview.py``: which preview each command line runs, and on what."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "python" / "core" / "run_preview.py"


@pytest.fixture
def run(monkeypatch):
    """``run(*options)``: the preview run, live or of a trial, and what it was given."""
    spec = importlib.util.spec_from_file_location("run_preview", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []
    trial = SimpleNamespace(calibration=SimpleNamespace(cameras=(2, 0)), videos=["2.mp4", "0.mp4"])
    monkeypatch.setattr(module, "load_trial", lambda args: calls.append(args.cameras) or trial)
    monkeypatch.setattr(module, "list_cameras", lambda: {4: "one", 0: "another"})
    monkeypatch.setattr(module, "set_start_method", lambda method: None)
    monkeypatch.setattr(module.settings, "cameras", (0, 2))
    monkeypatch.setattr(module.settings, "cam_calib_path", "rig")
    monkeypatch.setattr(module, "preview_live", lambda settings, mode, cameras, cam_params, logger:
                        calls.append(("live", mode, cameras, cam_params)) or 0)
    monkeypatch.setattr(module, "preview_offline", lambda settings, mode, cameras, videos, *_:
                        calls.append(("trial", mode, cameras, videos)) or 0)

    def call(*options):
        assert module.main(options) == 0
        return calls
    return call


def test_the_cameras_are_all_those_attached_with_no_calibration(run):
    assert run("cameras") == [("live", "cameras", [0, 4], None)]


def test_the_cameras_can_be_named(run):
    assert run("cameras", "--cameras", "4") == [("live", "cameras", [4], None)]


@pytest.mark.parametrize("mode", ["landmarks", "fused"])
def test_the_estimates_are_shown_live_on_the_settings_rig(run, mode):
    assert run(mode) == [("live", mode, [0, 2], "rig")]


def test_a_live_preview_takes_another_rig(run):
    assert run("fused", "--cameras", "4", "0", "--cam-params", "other") == [
        ("live", "fused", [4, 0], "other")]


@pytest.mark.parametrize("trial", [("--dataset", "D"), ("--trial-dir", "T"), ("--videos", "a", "b")])
def test_a_trial_named_is_shown_in_the_cameras_place(run, trial):
    assert run("fused", *trial) == [[0, 2], ("trial", "fused", [2, 0], ["2.mp4", "0.mp4"])]


def test_what_to_show_must_be_said(run, capsys):
    with pytest.raises(SystemExit):
        run()
    assert "cameras,landmarks,fused" in capsys.readouterr().err
