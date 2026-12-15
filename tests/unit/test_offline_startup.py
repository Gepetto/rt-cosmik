"""An offline run whose pipeline cannot be built: one line saying why, and no results."""
import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "python" / "core" / "run_pipeline.py"
REASON = ("NLF engine weights/nlf/nlf_s_multi_0.2.2.engine was built with TensorRT 10.0.0.0, "
          "and 10.15.1.29 is installed; rebuild it with scripts/python/core/export_nlf_engine.py")


class NoVideos:
    def __init__(self, **_):
        pass

    def release(self):
        pass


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
                        lambda args: (calibration, ["0.mp4", "2.mp4"], None, out_dir))
    monkeypatch.setattr(module, "load_subject", lambda path: (1.8, 70.0, "m"))
    monkeypatch.setattr(module, "start_page", lambda make_page, logger: None)
    monkeypatch.setattr(module, "OfflineVideoSource", NoVideos)
    monkeypatch.setattr(module, "FramePipeline", failing_pipeline)
    args = argparse.Namespace(online=False, no_save=False, landmarks=None)
    return module, args, out_dir


def test_a_pipeline_that_cannot_be_built_says_why_in_one_line(run, caplog):
    module, args, _ = run
    with pytest.raises(SystemExit) as exit_:
        module.main(args)
    assert exit_.value.code == 1
    errors = [record for record in caplog.records if record.levelname == "ERROR"]
    assert [record.getMessage() for record in errors] == [f"[ERR] {REASON}"]
    assert errors[0].exc_info is None


def test_a_pipeline_that_cannot_be_built_leaves_no_result_files(run):
    module, args, out_dir = run
    with pytest.raises(SystemExit):
        module.main(args)
    assert list(out_dir.iterdir()) == []
