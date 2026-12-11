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
from pathlib import Path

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


def _settings_text(*statements):
    """A settings file: the repository's settings.py, then ``statements`` in __post_init__."""
    body = "".join(f"        {statement}\n" for statement in statements)
    return (f"from runpy import run_path\n\nBase = run_path({SETTINGS_PY!r})['Settings']\n\n\n"
            f"class Settings(Base):\n    def __post_init__(self):\n"
            f"        super().__post_init__()\n{body}")


GOOD = _settings_text("self.fusion = 'median'")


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


#: The settings with a closed set of values, and what each accepts.
ALLOWED = {
    "fusion": ("invvar", "mean", "median"),
    "filter_type": ("lowpass", "one_euro"),
    "ik_type": ("mhe", "sbs"),
    "mhe_backend": ("acados", "fatrop"),
    "mhe_profile": ("realtime", "accurate"),
    "ik_code": ("c", "python"),
    "fourcc": ("MJPG", "YUYV"),
    "human_gender": ("m", "f"),
    "shoulder_reseed": (False, True),
    "nlf_backend": ("torchscript", "tensorrt"),
    "detection_mode": ("per_view", "tiled"),
    "detection_trigger": ("every_frame", "when_lost"),
}

#: A realistic mistake for each of them.
MISTAKES = {
    "fusion": "mode",
    "filter_type": "highpass",   # accepted by scipy: it would strip the positions
    "ik_type": "MHE",
    "mhe_backend": "acado",
    "mhe_profile": "fast",
    "ik_code": "C",              # today: silently the Python OCP
    "fourcc": "mjpg",            # today: silently raw YUYV
    "human_gender": "male",      # today: silently the female tables
    "shoulder_reseed": "yes",
    "nlf_backend": "trt",
    "detection_mode": "per-view",
    "detection_trigger": "every frame",
}


def _load_error(monkeypatch, tmp_path, *statements):
    """The ValueError a settings file with ``statements`` raises, and that file's path."""
    path = _use_settings_file(monkeypatch, tmp_path, "mine.py", _settings_text(*statements))
    with pytest.raises(ValueError) as error:
        load_settings()
    return str(error.value), path


@pytest.mark.parametrize("name, value", [(n, v) for n, values in ALLOWED.items() for v in values])
def test_every_allowed_value_loads(monkeypatch, tmp_path, name, value):
    _use_settings_file(monkeypatch, tmp_path, "mine.py", _settings_text(f"self.{name} = {value!r}"))
    assert getattr(load_settings(), name) == value


@pytest.mark.parametrize("name, value", sorted(MISTAKES.items()))
def test_a_value_outside_the_choices_is_an_error(monkeypatch, tmp_path, name, value):
    message, path = _load_error(monkeypatch, tmp_path, f"self.{name} = {value!r}")
    assert str(path) in message
    assert f"{name} is {value!r}; expected one of {ALLOWED[name]}" in message


def test_every_problem_is_reported_at_once(monkeypatch, tmp_path):
    message, _ = _load_error(monkeypatch, tmp_path,
                             "self.fourcc = 'mjpg'", "self.human_gender = 'male'")
    assert "fourcc is 'mjpg'" in message
    assert "human_gender is 'male'" in message


def test_a_missing_setting_is_an_error(monkeypatch, tmp_path):
    # An older settings.py, written before the fusion setting existed.
    text = Path(SETTINGS_PY).read_text()
    older = text.replace('    fusion: str = "invvar"\n', "")
    assert older != text
    _use_settings_file(monkeypatch, tmp_path, "settings.py", older)
    with pytest.raises(ValueError, match="missing settings: fusion$"):
        load_settings()


def test_a_misspelled_setting_is_an_error(monkeypatch, tmp_path):
    # Today the misspelled name is ignored and the run uses the default fusion.
    message, _ = _load_error(monkeypatch, tmp_path, "self.fusoin = 'median'")
    assert "unknown setting 'fusoin' (did you mean 'fusion'?)" in message


@pytest.mark.parametrize("statement, problem", [
    ("self.nlf_indices = self.nlf_indices[:-1]",
     "nlf_indices has 42 entries but marker_names has 43"),
    ("self.keys_to_track_list = self.keys_to_track_list + ['RSHOULDER']",
     "keys_to_track_list names markers that are not in marker_names: RSHOULDER"),
    ("self.marker_names = ['RASI'] + self.marker_names[:1] + self.marker_names[2:]",
     "marker_names repeats RASI"),
    ("self.keys_to_track_list = []",
     "keys_to_track_list is empty: the inverse kinematics would fit no marker"),
], ids=["nlf-indices-count", "untracked-key", "repeated-marker", "no-tracked-marker"])
def test_landmark_lists_that_disagree_are_an_error(monkeypatch, tmp_path, statement, problem):
    message, _ = _load_error(monkeypatch, tmp_path, statement)
    assert problem in message


def test_the_choices_follow_the_code():
    from rtcosmik.ik.ocp_model import SOLVER_PROFILES
    from rtcosmik.nlf.nlf import BACKENDS, DETECTION_MODES, DETECTION_TRIGGERS
    from rtcosmik.triangulation.triangulation import FUSION_RULES
    assert config_loader.CHOICES == ALLOWED
    assert ALLOWED["fusion"] == FUSION_RULES
    assert ALLOWED["nlf_backend"] == BACKENDS
    assert ALLOWED["detection_mode"] == DETECTION_MODES
    assert ALLOWED["detection_trigger"] == DETECTION_TRIGGERS
    assert set(ALLOWED["mhe_backend"]) == set(SOLVER_PROFILES)
    for backend, profiles in SOLVER_PROFILES.items():
        assert set(ALLOWED["mhe_profile"]) == set(profiles), backend


def test_joints_to_lock_load(monkeypatch, tmp_path):
    _use_settings_file(monkeypatch, tmp_path, "mine.py",
                       _settings_text("self.locked_joints = ['left_wrist_Z', 'right_wrist_Z']"))
    assert load_settings().locked_joints == ["left_wrist_Z", "right_wrist_Z"]


def test_an_unknown_joint_to_lock_is_an_error(monkeypatch, tmp_path):
    # apply_joint_locks would refuse it too, but only on the first frame.
    message, _ = _load_error(monkeypatch, tmp_path,
                             "self.locked_joints = ['left_wrist_Z', 'left_wrsit_X']")
    assert ("locked_joints names a joint the model does not have: 'left_wrsit_X' "
            "(did you mean 'left_wrist_X'?)") in message


def test_locked_joints_must_be_a_list(monkeypatch, tmp_path):
    message, _ = _load_error(monkeypatch, tmp_path, "self.locked_joints = 'left_wrist_Z'")
    assert "locked_joints must be a list of joint names, got 'left_wrist_Z'" in message


def test_the_lockable_joints_are_the_models():
    import example_robot_data as robex
    model = robex.human.HumanLoader(height=1.8, weight=70.0, gender="m").robot.model
    assert config_loader.MODEL_JOINTS == tuple(list(model.names)[2:])   # past universe and root


@pytest.mark.parametrize("statement", ["self.restart_residual = None",
                                       "self.restart_residual = 0.05",
                                       "self.restart_interval = 0"])
def test_gap_recovery_settings_load(monkeypatch, tmp_path, statement):
    _use_settings_file(monkeypatch, tmp_path, "mine.py", _settings_text(statement))
    load_settings()


@pytest.mark.parametrize("statement, problem", [
    ("self.restart_residual = 0",
     "restart_residual must be a positive distance in metres, or None never to restart; got 0"),
    ("self.restart_residual = '0.02'",
     "restart_residual must be a positive distance in metres, or None never to restart; got '0.02'"),
    ("self.restart_residual = 20",
     "restart_residual is 20 m: it is in metres (0.020 for 20 mm)"),
    ("self.restart_interval = -1",
     "restart_interval must be zero or a positive number of seconds; got -1"),
], ids=["zero", "text", "millimetres", "negative-interval"])
def test_bad_gap_recovery_settings_are_an_error(monkeypatch, tmp_path, statement, problem):
    message, _ = _load_error(monkeypatch, tmp_path, statement)
    assert problem in message


def test_a_tiled_detector_image_of_another_size_loads(monkeypatch, tmp_path):
    _use_settings_file(monkeypatch, tmp_path, "mine.py",
                       _settings_text("self.yolo_tiled_imgsz = (1088, 1280)"))
    assert load_settings().yolo_tiled_imgsz == (1088, 1280)


@pytest.mark.parametrize("size", ["(720, 1280)", "736", "(736, 1280, 3)", "(0, 1280)", "(736.0, 1280)"],
                         ids=["not-a-multiple", "one-number", "three-numbers", "zero", "float"])
def test_a_tiled_detector_image_the_detector_cannot_take_is_an_error(monkeypatch, tmp_path, size):
    message, _ = _load_error(monkeypatch, tmp_path, f"self.yolo_tiled_imgsz = {size}")
    assert ("yolo_tiled_imgsz must be (height, width) in pixels, each a positive multiple "
            f"of 32; got {size}") in message


@pytest.mark.parametrize("size", ["0", "500", "True", "'640'", "640.0"])
def test_a_detector_image_size_that_is_not_a_positive_multiple_of_32_is_an_error(
        monkeypatch, tmp_path, size):
    message, _ = _load_error(monkeypatch, tmp_path, f"self.yolo_imgsz = {size}")
    assert f"yolo_imgsz must be a positive multiple of 32 pixels; got {size}" in message


def test_a_detector_image_size_that_is_a_multiple_of_32_loads(monkeypatch, tmp_path):
    _use_settings_file(monkeypatch, tmp_path, "mine.py", _settings_text("self.yolo_imgsz = 480"))
    assert load_settings().yolo_imgsz == 480


def test_another_checkerboard_loads(monkeypatch, tmp_path):
    _use_settings_file(monkeypatch, tmp_path, "mine.py", _settings_text(
        "self.checkerboard_rows = 7", "self.checkerboard_columns = 10",
        "self.checkerboard_square_size = 0.025"))
    loaded = load_settings()
    assert (loaded.checkerboard_rows, loaded.checkerboard_columns,
            loaded.checkerboard_square_size) == (7, 10, 0.025)


@pytest.mark.parametrize("statement, problem", [
    # OpenCV refuses a board of fewer than 3 inner corners each way.
    ("self.checkerboard_rows = 2",
     "checkerboard_rows counts the inner corners (squares - 1), at least 3; got 2"),
    # Counting squares instead of corners shows only when the board is never found.
    ("self.checkerboard_columns = 7.0",
     "checkerboard_columns counts the inner corners (squares - 1), at least 3; got 7.0"),
    ("self.checkerboard_square_size = 0",
     "checkerboard_square_size must be a positive length in metres; got 0"),
    # Millimetres would place every camera a thousand times too far.
    ("self.checkerboard_square_size = 108",
     "checkerboard_square_size is 108 m: it is in metres (0.108 for 108 mm)"),
], ids=["too-few-corners", "float-corners", "zero-square", "millimetres"])
def test_a_checkerboard_the_calibration_cannot_use_is_an_error(
        monkeypatch, tmp_path, statement, problem):
    message, _ = _load_error(monkeypatch, tmp_path, statement)
    assert problem in message


def test_another_wand_loads(monkeypatch, tmp_path):
    _use_settings_file(monkeypatch, tmp_path, "mine.py", _settings_text(
        "self.wand_marker_size = 0.1", "self.wand_tip_offset = (0.0, -0.4, 0.05)"))
    loaded = load_settings()
    assert (loaded.wand_marker_size, loaded.wand_tip_offset) == (0.1, (0.0, -0.4, 0.05))


@pytest.mark.parametrize("statement, problem", [
    ("self.wand_marker_size = -0.176",
     "wand_marker_size must be a positive length in metres; got -0.176"),
    # Millimetres would put the marker, and every pointed position, 1000 times too far.
    ("self.wand_marker_size = 176",
     "wand_marker_size is 176 m: it is in metres (0.176 for 176 mm)"),
    ("self.wand_tip_offset = (0.0, 0.271)",
     "wand_tip_offset must be (x, y, z) in metres in the marker's frame; got (0.0, 0.271)"),
    ("self.wand_tip_offset = (0, 271, 0)",
     "wand_tip_offset is 271.0 m long: it is in metres ((0.0, 0.271, 0.0) for 271 mm)"),
], ids=["negative-marker", "millimetre-marker", "two-numbers", "millimetre-offset"])
def test_a_wand_the_calibration_cannot_use_is_an_error(monkeypatch, tmp_path, statement, problem):
    message, _ = _load_error(monkeypatch, tmp_path, statement)
    assert problem in message
