"""A run whose pipeline cannot be built: one line saying why, and no results."""
import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from rtcosmik.pipeline import offline_run
from rtcosmik.utils.dataset import Trial

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "python" / "core" / "run_pipeline.py"
REASON = ("NLF engine weights/nlf/nlf_s_multi_0.2.2.engine was built with TensorRT 10.0.0.0, "
          "and 10.15.1.29 is installed; rebuild it with scripts/python/core/export_nlf_engine.py")


def failing_pipeline(*_, **__):
    raise RuntimeError(REASON)


@pytest.fixture
def run(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("run_pipeline", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    calibration = SimpleNamespace(cameras={0: None, 2: None})
    monkeypatch.setattr(module, "load_trial",
                        lambda args: Trial(calibration, ["0.mp4", "2.mp4"], None, out_dir))
    monkeypatch.setattr(module, "load_subject", lambda path: (1.8, 70.0, "m"))
    monkeypatch.setattr(module, "start_page", lambda make_page, logger: None)
    monkeypatch.setattr(offline_run, "FramePipeline", failing_pipeline)
    args = argparse.Namespace(no_save=False, landmarks=None, participant=None, task=None,
                              cameras=[0, 2])
    return module, args, out_dir


def test_a_pipeline_that_cannot_be_built_says_why_in_one_line(run, caplog):
    module, args, _ = run
    assert module.run_offline(args) == 1
    errors = [record for record in caplog.records if record.levelname == "ERROR"]
    assert [record.getMessage() for record in errors] == [f"[ERR] {REASON}"]
    assert errors[0].exc_info is None


def test_a_pipeline_that_cannot_be_built_leaves_no_result_files(run):
    module, args, out_dir = run
    module.run_offline(args)
    assert list(out_dir.iterdir()) == []


@pytest.mark.parametrize("error", [RuntimeError, FileNotFoundError])
def test_a_live_run_that_cannot_start_says_why_in_one_line(run, monkeypatch, caplog, error):
    module, args, _ = run
    args.cam_params, args.subject, args.replay = None, None, None

    def session(*_, **__):
        raise error(REASON)
    monkeypatch.setattr(module, "LiveSession", session)
    assert module.run_live(args) == 1
    errors = [record for record in caplog.records if record.levelname == "ERROR"]
    assert [record.getMessage() for record in errors] == [f"[ERR] {REASON}"]
    assert errors[0].exc_info is None


def test_a_camera_without_calibration_is_told_with_the_command_that_calibrates(tmp_path):
    from rtcosmik.calibration.files import load_camera_parameters
    with pytest.raises(FileNotFoundError, match=r"camera 7 is not calibrated.*\./rtcosmik calibrate cameras"):
        load_camera_parameters(tmp_path, [7])


def test_an_offline_trial_that_is_not_there_is_said_in_one_line(run, monkeypatch, caplog):
    module, args, _ = run

    def missing(_):
        raise FileNotFoundError("Trial directory does not exist: data/none")
    monkeypatch.setattr(module, "load_trial", missing)
    assert module.run_offline(args) == 1
    assert [record.getMessage() for record in caplog.records if record.levelname == "ERROR"] == [
        "[ERR] Trial directory does not exist: data/none"]
