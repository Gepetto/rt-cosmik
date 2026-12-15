"""The per-view detector engines are built at ``settings.yolo_imgsz``
(``fetch_models.sh``, recorded in each engine's ``.meta`` as ``<cameras>,<size>``),
and one built for other images is refused at startup, naming the command that
rebuilds it."""
from types import SimpleNamespace

import pytest

import rtcosmik.model_weights as model_weights


def _engine(folder, name, meta=None):
    (folder / name).write_bytes(b"engine")
    if meta is not None:
        (folder / f"{name}.meta").write_text(meta)


def test_an_engine_built_for_the_configured_size_is_used(tmp_path):
    _engine(tmp_path, "det_b4.engine", "4,640")
    assert model_weights.resolve_detector_engine(tmp_path / "det.engine", 4, 640) == str(tmp_path / "det_b4.engine")


def test_an_engine_built_for_another_size_is_refused_and_the_fix_named(tmp_path):
    _engine(tmp_path, "det_b4.engine", "4,640")
    with pytest.raises(RuntimeError) as refused:
        model_weights.resolve_detector_engine(tmp_path / "det.engine", 4, 480)
    assert "was built for 640-pixel detector images, but settings.yolo_imgsz is 480" in str(refused.value)
    assert "bash scripts/bash/fetch_models.sh" in str(refused.value)


def test_an_engine_without_a_recorded_size_is_used(tmp_path):
    # An install older than the sidecars: nothing to check against.
    _engine(tmp_path, "det_b4.engine")
    assert model_weights.resolve_detector_engine(tmp_path / "det.engine", 4, 480) == str(tmp_path / "det_b4.engine")


def test_the_single_engine_of_an_older_install_is_checked_too(tmp_path):
    _engine(tmp_path, "det.engine", "4,640")
    with pytest.raises(RuntimeError, match="settings.yolo_imgsz is 480"):
        model_weights.resolve_detector_engine(tmp_path / "det.engine", 4, 480)


def test_the_detector_engine_is_looked_up_at_the_settings_image_size(tmp_path):
    _engine(tmp_path, "det_b5.engine", "5,640")      # five cameras: detected per view
    settings = SimpleNamespace(yolo_path=str(tmp_path / "det.engine"), detection_mode="tiled",
                               yolo_imgsz=480, yolo_tiled_imgsz=(736, 1280))
    with pytest.raises(RuntimeError, match="settings.yolo_imgsz is 480"):
        model_weights.detector_engine(settings, 5)
