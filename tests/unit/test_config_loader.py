"""Loading the settings: the defaults, changed by the lines of settings.py.

The defaults are in effect from DefaultSettings alone. They were once copied in
settings.py too, and the copies drifted (another IK, another filter cutoff, the
heels swapped against nlf_indices), so a broken settings.py silently ran a
different pipeline. settings.py now lists every setting a user changes as a
commented line showing its default, checked against DefaultSettings here; the
lines a user uncomments, plain lines under ``class Settings``, are the changes.
A settings file that cannot be loaded is an error, never replaced by defaults.
"""
import ast
from dataclasses import fields
import importlib.util
import logging
import os
import re
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "src")))

from rtcosmik import config_loader                     # noqa: E402
from rtcosmik.config_loader import DefaultSettings, load_settings  # noqa: E402

SETTINGS_PY = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "settings.py"))


def _settings_module(path):
    spec = importlib.util.spec_from_file_location("project_settings", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_checkouts_settings_change_no_default():
    # A fresh checkout runs the defaults docs/configuration.md lists.
    assert vars(_settings_module(SETTINGS_PY).Settings()) == vars(DefaultSettings())


#: The settings settings.py does not list: dt follows fs, cosmik_path is the
#: checkout, and the others describe the model.
NOT_LISTED = {"dt", "cosmik_path", "marker_names", "nlf_indices", "joint_angles_names"}


def _uncommented(lines):
    return [line.replace("    # ", "    ", 1) for line in lines]


def _listed():
    """settings.py's lines, and its commented settings: (name, entry, line span) each.

    A setting's span is its commented assignment, several lines for a list; its
    entry adds the comments above it, back to the previous blank line or setting.
    """
    names = {f.name for f in fields(DefaultSettings)}
    lines = Path(SETTINGS_PY).read_text(encoding="utf-8").splitlines()
    listed, notes, i = [], [], 0
    while i < len(lines):
        match = re.match(r"    # (\w+) = ", lines[i])
        if match and match.group(1) in names:
            j = i + 1
            while True:
                try:
                    ast.parse(textwrap.dedent("\n".join(_uncommented(lines[i:j]))))
                    break
                except SyntaxError:
                    assert j < len(lines), f"{match.group(1)} never ends"
                    j += 1
            listed.append((match.group(1), "\n".join(notes + lines[i:j]), range(i, j)))
            notes, i = [], j
            continue
        notes = notes + [lines[i]] if lines[i].strip() else []
        i += 1
    return lines, listed


def test_settings_py_lists_every_setting_with_its_default(tmp_path):
    # Uncommenting every setting of settings.py changes nothing: each line
    # shows its setting's true default, so the list cannot drift from them.
    lines, listed = _listed()
    names = [name for name, _, _ in listed]
    assert len(names) == len(set(names)), "a setting is listed twice"
    assert set(names) == {f.name for f in fields(DefaultSettings)} - NOT_LISTED
    tail = "\n".join(lines[listed[-1][2].stop:])
    for name in NOT_LISTED:
        assert re.search(rf"\b{name}\b", tail), f"the closing comment does not name {name}"

    for _, _, span in listed:
        lines[span.start:span.stop] = _uncommented(lines[span.start:span.stop])
    uncommented = tmp_path / "settings.py"
    uncommented.write_text("\n".join(lines) + "\n")
    assert vars(_settings_module(uncommented).Settings()) == vars(DefaultSettings())


@pytest.mark.parametrize("name", sorted(config_loader.CHOICES))
def test_settings_py_names_every_choice(name):
    entry = {listed: entry for listed, entry, _ in _listed()[1]}[name]
    for choice in config_loader.CHOICES[name]:
        assert (str(choice) if isinstance(choice, bool) or choice is None
                else f'"{choice}"') in entry, choice


@pytest.mark.parametrize("doc, least", [("docs/configuration.md", 40), ("README.md", 10)])
def test_the_documented_defaults_are_the_defaults(doc, least):
    # The Default column of the tables of settings; computed ones are
    # described in words.
    defaults = vars(DefaultSettings())
    documented, with_defaults = {}, False
    for line in (Path(SETTINGS_PY).parent / doc).read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            with_defaults = False
        elif line.startswith("| Setting |"):
            with_defaults = line.startswith("| Setting | Default |")
        elif with_defaults and line.startswith("| `"):
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            names = re.findall(r"`(\w+)`", cells[0])
            assert set(names) <= set(defaults), line
            if cells[1].startswith("`"):
                values = re.findall(r"`([^`]*)`", cells[1])
                assert len(values) == len(names), line
                documented.update(zip(names, map(ast.literal_eval, values)))
    assert len(documented) > least
    assert documented == {name: defaults[name] for name in documented}


@pytest.mark.parametrize("name", sorted(config_loader.CHOICES))
def test_the_documentation_names_every_choice(name):
    page = (Path(SETTINGS_PY).parent / "docs" / "configuration.md").read_text(encoding="utf-8")
    # The Values cell, the third of the setting's row.
    row = next(line for line in page.splitlines() if line.startswith(f"| `{name}` |"))
    values = {ast.literal_eval(value) for value in re.findall(r"`([^`]*)`", row.split(" | ")[2])}
    assert values == set(config_loader.CHOICES[name])


def test_the_documentation_names_every_joint_that_can_be_locked():
    page = (Path(SETTINGS_PY).parent / "docs" / "configuration.md").read_text(encoding="utf-8")
    section = page.split("### Joints that can be locked")[1].split("\n## ")[0]
    named = set(re.findall(r"`((?:middle|right)_\w+)`", section))
    assert named == {joint for joint in config_loader.MODEL_JOINTS if not joint.startswith("left_")}
    assert {joint.replace("left_", "right_", 1) for joint in config_loader.MODEL_JOINTS} == named


def _changes_text(*lines):
    """A settings file written as settings.py is: ``lines`` under ``class Settings``."""
    body = "".join(f"    {line}\n" for line in lines) or "    pass\n"
    return ("from rtcosmik.config_loader import DefaultSettings\n\n\n"
            f"class Settings(DefaultSettings):\n{body}")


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
    "preset": ("standard", "budget"),
    "pose_estimator": ("nlf", "instanthmr"),
    "instanthmr_model": ("medium-commercial", "medium"),
    "hand_estimator": (None, "fah"),
    "hand_boxes": ("detector", "body"),
    "SAVE_VID": (False, True),
    "SAVE_CSV": (False, True),
    "record_on_start": (False, True),
    "viewer_scene": (False, True),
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
    "preset": "fast",
    "pose_estimator": "InstantHMR",
    "instanthmr_model": "medium_commercial",
    "hand_estimator": "FAH",
    "hand_boxes": "forearms",
    "SAVE_VID": "no",            # a text is true: the videos were saved
    "SAVE_CSV": "False",
    "record_on_start": "off",
    "viewer_scene": None,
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


@pytest.mark.parametrize("lines, said", [
    (["self.worn_camera = 4", "self.hand_estimator = None"], "hand_estimator"),
    (["self.worn_camera = '4'", "self.hand_estimator = 'fah'"], "worn_camera must be None or the calibration id"),
])
def test_a_worn_camera_is_an_id_and_needs_the_hands(monkeypatch, tmp_path, lines, said):
    assert said in _load_error(monkeypatch, tmp_path, *lines)[0]


def test_a_worn_camera_loads_with_the_hands(monkeypatch, tmp_path):
    _use_settings_file(monkeypatch, tmp_path, "mine.py", _changes_text(
        "worn_camera = 4", 'hand_estimator = "fah"'))
    assert load_settings().worn_camera == 4


def test_every_problem_is_reported_at_once(monkeypatch, tmp_path):
    message, _ = _load_error(monkeypatch, tmp_path,
                             "self.fourcc = 'mjpg'", "self.human_gender = 'male'")
    assert "fourcc is 'mjpg'" in message
    assert "human_gender is 'male'" in message


def test_a_missing_setting_is_an_error(monkeypatch, tmp_path):
    # An older settings file listing every setting, written before fusion existed.
    _use_settings_file(monkeypatch, tmp_path, "settings.py", (
        "from rtcosmik.config_loader import DefaultSettings\n\n\n"
        "class Settings:\n"
        "    def __init__(self):\n"
        "        vars(self).update(vars(DefaultSettings()))\n"
        "        del self.fusion\n"))
    with pytest.raises(ValueError, match="missing settings: fusion$"):
        load_settings()


def test_plain_lines_under_class_settings_change_the_settings(monkeypatch, tmp_path):
    # Without a type, a dataclass would silently keep the default.
    _use_settings_file(monkeypatch, tmp_path, "settings.py", _changes_text(
        'fusion = "median"', "cameras = (0, 2)", "yolo_conf = 0.3",
        'keys_to_track_list = ["RASI", "LASI", "RPSI", "LPSI"]',
        "human_height: float = 1.77"))
    loaded = load_settings()
    assert (loaded.fusion, loaded.cameras, loaded.yolo_conf, loaded.human_height) == (
        "median", (0, 2), 0.3, 1.77)
    assert loaded.keys_to_track_list == ["RASI", "LASI", "RPSI", "LPSI"]
    assert loaded.marker_names == DefaultSettings().marker_names


def test_what_is_computed_follows_the_lines_it_is_computed_from(monkeypatch, tmp_path):
    runs = tmp_path / "runs"
    _use_settings_file(monkeypatch, tmp_path, "settings.py", _changes_text(
        "fs = 60", 'yolo_model = "yolo11n"', f"output_dir = {str(runs)!r}",
        'no_trial = "pilot_03"'))
    loaded = load_settings()
    assert loaded.dt == 1 / 60
    assert Path(loaded.yolo_path).name == "yolo11n.engine"
    assert loaded.SAVE_DIR == str(runs / "pilot_03")


def test_a_computed_path_can_be_set(monkeypatch, tmp_path):
    _use_settings_file(monkeypatch, tmp_path, "settings.py", _changes_text(
        'nlf_path = "/models/nlf_s.torchscript"', 'cam_calib_path = "/rig/calibration"'))
    loaded = load_settings()
    assert (loaded.nlf_engine_path, loaded.cam_calib_path) == (
        "/models/nlf_s.engine", "/rig/calibration")


def test_a_time_step_against_the_frame_rate_is_an_error(monkeypatch, tmp_path):
    _use_settings_file(monkeypatch, tmp_path, "settings.py", _changes_text("dt = 0.01"))
    with pytest.raises(ValueError, match=r"dt is 0.01 but fs is 40: dt is 1/fs, set fs instead"):
        load_settings()


def test_the_settings_say_what_they_change(monkeypatch, tmp_path, capsys):
    path = _use_settings_file(monkeypatch, tmp_path, "settings.py", _changes_text(
        'fusion = "median"', "cameras = (0, 2)", "fs = 60"))
    load_settings()
    said = capsys.readouterr().err
    assert said == (f"RT-COSMIK settings from {path}: the defaults, except:\n"
                    "  fs = 60 (default 40)\n"
                    "  cameras = (0, 2) (default (0, 2, 4, 6))\n"
                    "  fusion = 'median' (default 'invvar')\n")


def test_unchanged_settings_say_so(monkeypatch, tmp_path, capsys):
    path = _use_settings_file(monkeypatch, tmp_path, "settings.py", _changes_text())
    load_settings()
    assert capsys.readouterr().err == f"RT-COSMIK settings from {path}: the defaults\n"


def test_a_spawned_child_loads_the_settings_silently(monkeypatch, tmp_path, capsys):
    _use_settings_file(monkeypatch, tmp_path, "settings.py", _changes_text('fusion = "median"'))
    monkeypatch.setattr(config_loader.multiprocessing, "parent_process", lambda: object())
    assert load_settings().fusion == "median"
    assert capsys.readouterr().err == ""


def test_a_preset_sets_its_settings(monkeypatch, tmp_path):
    _use_settings_file(monkeypatch, tmp_path, "settings.py", _changes_text('preset = "standard"'))
    loaded = load_settings()
    assert (loaded.preset, loaded.detection_trigger, loaded.N) == ("standard", "every_frame", 10)
    assert loaded.hand_boxes == "detector"
    # What the preset does not name keeps its default.
    assert (loaded.fusion, loaded.mhe_profile) == ("invvar", "realtime")


def test_a_line_wins_over_the_preset(monkeypatch, tmp_path):
    _use_settings_file(monkeypatch, tmp_path, "settings.py", _changes_text(
        'preset = "budget"', "N = 5"))
    loaded = load_settings()
    assert (loaded.detection_trigger, loaded.N) == ("when_lost", 5)


@pytest.mark.parametrize("asked", ['preset = "budget"', 'detection_trigger = "when_lost"'])
def test_instanthmr_runs_the_detector_on_every_frame_and_says_so(monkeypatch, tmp_path, capsys,
                                                                  asked):
    # InstantHMR gives no uncertainty to tell when a view loses the person: with
    # "when_lost", a view the person left would be fused as seen until the end.
    _use_settings_file(monkeypatch, tmp_path, "settings.py", _changes_text(
        asked, 'pose_estimator = "instanthmr"'))
    assert load_settings().detection_trigger == "every_frame"
    assert ("  detection_trigger = 'every_frame', not 'when_lost': InstantHMR cannot tell "
            "when a view loses the person\n") in capsys.readouterr().err


@pytest.mark.parametrize("asked", ['preset = "budget"', 'hand_boxes = "body"'])
def test_with_instanthmr_fah_finds_the_hands_with_its_detector_and_says_so(monkeypatch, tmp_path, capsys,
                                                                          asked):
    # InstantHMR gives no uncertainty to tell which hands a view sees: at the
    # end of every forearm, FAH would find a hand, there or not.
    _use_settings_file(monkeypatch, tmp_path, "settings.py", _changes_text(
        asked, 'pose_estimator = "instanthmr"', 'hand_estimator = "fah"'))
    assert load_settings().hand_boxes == "detector"
    assert ("  hand_boxes = 'detector', not 'body': InstantHMR cannot tell which hands "
            "a view sees\n") in capsys.readouterr().err


def test_a_preset_given_when_loading_replaces_the_files(monkeypatch, tmp_path):
    # As run_ocp_codegen.py loads each preset: the file's other lines still win.
    _use_settings_file(monkeypatch, tmp_path, "settings.py", _changes_text(
        'preset = "standard"', 'fusion = "median"'))
    loaded = load_settings(preset="budget")
    assert (loaded.preset, loaded.N, loaded.fusion) == ("budget", 2, "median")


@pytest.mark.parametrize("name", sorted(config_loader.PRESETS))
def test_every_preset_passes_the_checks(monkeypatch, name):
    monkeypatch.delenv("RTCOSMIK_SETTINGS_PATH", raising=False)
    loaded = load_settings(preset=name)    # the checkout's settings.py
    for setting, value in config_loader.PRESETS[name].items():
        assert getattr(loaded, setting) == value


def test_the_message_says_what_the_preset_set(monkeypatch, tmp_path, capsys):
    path = _use_settings_file(monkeypatch, tmp_path, "settings.py", _changes_text(
        'preset = "standard"', "N = 5"))
    load_settings()
    assert capsys.readouterr().err == (
        f"RT-COSMIK settings from {path}: the defaults, except:\n"
        "  preset = 'standard' (default 'budget')\n"
        "  hand_boxes = 'detector' (default 'body', set by the preset 'standard')\n"
        "  detection_trigger = 'every_frame' (default 'when_lost', set by the preset 'standard')\n"
        "  N = 5 (default 2)\n")


def test_the_hands_are_on_by_default_with_the_preset_that_keeps_up():
    defaults = DefaultSettings()
    assert (defaults.hand_estimator, defaults.preset, defaults.N) == ("fah", "budget", 2)


def test_a_misspelled_line_is_an_error(monkeypatch, tmp_path):
    _use_settings_file(monkeypatch, tmp_path, "settings.py", _changes_text('fusoin = "median"'))
    with pytest.raises(ValueError, match=r"unknown setting 'fusoin' \(did you mean 'fusion'\?\)"):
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
    from rtcosmik.front_end.estimator import DETECTION_MODES, DETECTION_TRIGGERS
    from rtcosmik.front_end.nlf.estimator import BACKENDS
    from rtcosmik.fusion import FUSION_RULES
    assert config_loader.CHOICES == ALLOWED
    assert ALLOWED["preset"] == tuple(config_loader.PRESETS)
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


@pytest.mark.parametrize("line, problem", [
    ("human_height = 180", "human_height must be a height in metres, from 0.5 to 2.5 (1.80 for 180 cm); got 180"),
    ("human_height = '1.80'", "human_height must be a height in metres, from 0.5 to 2.5 (1.80 for 180 cm); got '1.80'"),
    ("human_height = 0", "human_height must be"),
    ("human_weight = 0", "human_weight must be a positive number of kilograms; got 0"),
    ("fs = 0", "fs must be a positive number of images per second; got 0"),
    ("fs = -40", "fs must be"),
    ("fs = '40'", "fs must be"),
    ("fs = True", "fs must be"),
    ("width = 0", "width must be a whole number, at least 1; got 0"),
    ("width = '1280'", "width must be"),
    ("height = 720.0", "height must be"),
    ("order = 0", "order must be a whole number, at least 1; got 0"),
    ("N = 1", "N must be a whole number, at least 2; got 1"),
    ("N = '10'", "N must be"),
    ("N = 10.0", "N must be"),
    ("yolo_conf = 20", "yolo_conf must be a confidence from 0 to 1; got 20"),
    ("yolo_conf = -1", "yolo_conf must be"),
    ("cutoff_freq = 0", "cutoff_freq must be a positive frequency in hertz; got 0"),
    ("one_euro_min_cutoff = 0", "one_euro_min_cutoff must be a positive frequency in hertz; got 0"),
    ("one_euro_beta = -1", "one_euro_beta must be zero or a positive number; got -1"),
    ("one_euro_beta = float('nan')", "one_euro_beta must be"),
    ("cameras = 0", "cameras must list the calibration ids of the cameras, each once, such as (0, 2); got 0"),
    ("cameras = ()", "cameras must list"),
    ("cameras = (0, 0)", "cameras must list"),
    ("cameras = ('0', '2')", "cameras must list"),
    ("cameras = (0, -2)", "cameras must list"),
    ("cost_weights = [1, 1e-3]", "cost_weights must be 3 numbers, landmarks, state and acceleration, the first "
                                 "positive and none negative; got [1, 0.001]"),
    ("cost_weights = [1, -1, 1e-5]", "cost_weights must be"),
    ("cost_weights = [0, 1, 1]", "cost_weights must be"),
    ("cost_weights = 1", "cost_weights must be"),
    ("no_trial = ''", "no_trial must be the name of a folder; got ''"),
    ("no_trial = 3", "no_trial must be"),
    ("output_dir = 3", "output_dir must be a path; got 3"),
    ("nlf_path = 3", "nlf_path must be a path; got 3"),
])
def test_a_value_no_run_can_use_is_an_error_that_names_the_setting(monkeypatch, tmp_path, line, problem):
    """Most of them ran to the end, wrong, or failed far from the setting."""
    path = _use_settings_file(monkeypatch, tmp_path, "mine.py", _changes_text(line))
    with pytest.raises(ValueError) as error:
        load_settings()
    assert str(path) in str(error.value) and problem in str(error.value)


@pytest.mark.parametrize("line, value", [
    ("cameras = [0, 2]", [0, 2]), ("cameras = (3,)", (3,)), ("fs = 39.5", 39.5), ("human_height = 2", 2),
    ("no_trial = 'day 2/walk'", "day 2/walk"), ("cost_weights = (1, 0, 0)", (1, 0, 0)), ("N = 2", 2),
    ("output_dir = Path('/data')", Path("/data")), ("yolo_conf = 0", 0),
])
def test_an_unusual_value_a_run_can_use_loads(monkeypatch, tmp_path, line, value):
    _use_settings_file(monkeypatch, tmp_path, "mine.py", "from pathlib import Path\n" + _changes_text(line))
    assert getattr(load_settings(), line.split(" =")[0]) == value


def test_the_low_pass_filter_needs_its_cutoff_under_half_the_frame_rate(monkeypatch, tmp_path):
    _use_settings_file(monkeypatch, tmp_path, "mine.py", _changes_text("fs = 20"))
    assert load_settings().cutoff_freq == 10, "the one-euro filter does not read it"
    _use_settings_file(monkeypatch, tmp_path, "low.py", _changes_text("fs = 20", 'filter_type = "lowpass"'))
    with pytest.raises(ValueError, match="cutoff_freq is 10 Hz: the low-pass filter takes less than half of fs, 10 Hz"):
        load_settings()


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
