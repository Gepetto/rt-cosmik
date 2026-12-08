"""Loading the settings, and the fallback settings matching settings.py.

A settings file that cannot be loaded is an error, never replaced by defaults.
DefaultSettings is used only when there is no settings file at all. Its values
once drifted from settings.py (another IK, another filter cutoff, the heels
swapped against nlf_indices), so a broken settings.py silently ran a different
pipeline; test_default_settings_match_settings_py keeps the two in step.
"""
import importlib.util
import logging
import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "src")))

from rtcosmik import config_loader                     # noqa: E402
from rtcosmik.config_loader import DefaultSettings, load_settings  # noqa: E402

SETTINGS_PY = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "settings.py"))


def test_default_settings_match_settings_py():
    spec = importlib.util.spec_from_file_location("project_settings", SETTINGS_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    project, fallback = module.Settings(), DefaultSettings()

    names = {n for n in dir(project) + dir(fallback) if not n.startswith("_")}
    names.discard("device")  # settings.py picks CUDA; the fallback avoids torch
    for name in sorted(names):
        assert getattr(fallback, name, None) == getattr(project, name, None), name


GOOD = """from dataclasses import dataclass


@dataclass
class Settings:
    fusion: str = "median"
"""


def _use_settings_file(monkeypatch, tmp_path, name, text):
    """Write a settings file and point RTCOSMIK_SETTINGS_PATH at it."""
    path = tmp_path / name
    path.write_text(text)
    monkeypatch.setenv("RTCOSMIK_SETTINGS_PATH", str(path))
    return path.resolve()


def test_the_settings_file_named_by_the_environment_is_loaded(monkeypatch, tmp_path):
    _use_settings_file(monkeypatch, tmp_path, "mine.py", GOOD)
    assert load_settings().fusion == "median"


@pytest.mark.parametrize("text, cause", [
    (GOOD + "    fs: int = 60 +\n", SyntaxError),
    ("import no_such_module_for_rtcosmik\n" + GOOD, ModuleNotFoundError),
], ids=["syntax-error", "failed-import"])
def test_a_settings_file_that_fails_to_import_is_an_error(monkeypatch, tmp_path, text, cause):
    path = _use_settings_file(monkeypatch, tmp_path, "mine.py", text)
    with pytest.raises(RuntimeError, match="failed to load") as error:
        load_settings()
    assert str(path) in str(error.value)
    assert isinstance(error.value.__cause__, cause)


def test_a_settings_file_that_is_not_python_is_an_error(monkeypatch, tmp_path):
    path = _use_settings_file(monkeypatch, tmp_path, "mine.yaml", "fusion: median\n")
    with pytest.raises(RuntimeError, match="cannot be imported as a Python module") as error:
        load_settings()
    assert str(path) in str(error.value)


def test_a_settings_file_without_a_settings_class_is_an_error(monkeypatch, tmp_path):
    path = _use_settings_file(monkeypatch, tmp_path, "mine.py",
                              GOOD.replace("class Settings", "class Config"))
    with pytest.raises(RuntimeError, match="defines no Settings class") as error:
        load_settings()
    assert str(path) in str(error.value)


def test_settings_that_fail_to_build_are_an_error(monkeypatch, tmp_path):
    path = _use_settings_file(monkeypatch, tmp_path, "mine.py", GOOD + """
    def __post_init__(self):
        raise ValueError("cameras must not be empty")
""")
    with pytest.raises(RuntimeError, match="cameras must not be empty") as error:
        load_settings()
    assert str(path) in str(error.value)
    assert isinstance(error.value.__cause__, ValueError)


def test_a_settings_path_that_names_no_file_is_an_error(monkeypatch, tmp_path):
    # Today the checkout's settings.py would be loaded in its place.
    monkeypatch.setenv("RTCOSMIK_SETTINGS_PATH", str(tmp_path / "missing.py"))
    with pytest.raises(FileNotFoundError, match="RTCOSMIK_SETTINGS_PATH"):
        load_settings()


def test_without_any_settings_file_the_defaults_are_used(monkeypatch, tmp_path, caplog):
    monkeypatch.delenv("RTCOSMIK_SETTINGS_PATH", raising=False)
    monkeypatch.setattr(config_loader, "_guess_project_root", lambda: tmp_path)
    with caplog.at_level(logging.WARNING, logger="rtcosmik.config_loader"):
        loaded = load_settings()
    assert isinstance(loaded, DefaultSettings)
    assert "No project settings.py found" in caplog.text
