"""``./rtcosmik``: the script each command runs, and what ``setup`` prepares for
the settings.

The command runs in a copy of the repository's layout where every script, and
``ros2`` and ``colcon``, only writes down how it was called. The settings are
read by the real loader.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = ["fetch_models", "fetch_sample", "fetch_fah"]
RECORD = '#!/usr/bin/env bash\necho "$(basename "$0") $*" >> "{log}"\n'


@pytest.fixture
def run(tmp_path):
    """``run(*args, settings="", **env)``: the finished process, and the calls
    it made, in order."""
    root, tools, log = tmp_path / "checkout", tmp_path / "bin", tmp_path / "calls"
    (root / "scripts" / "bash").mkdir(parents=True)
    tools.mkdir()
    shutil.copy(REPO / "rtcosmik", root)
    (root / "src").symlink_to(REPO / "src")

    def tool(path, text):
        path.write_text(text.replace("{log}", str(log)))
        path.chmod(0o755)

    for name in SCRIPTS:
        tool(root / "scripts" / "bash" / f"{name}.sh", RECORD)
    # `python3 -c` is the command's own questions; a script is written down.
    tool(tools / "python3", f"""#!/usr/bin/env bash
if [[ "$1" == -c ]]; then [[ -z "${{NO_TOOLBOX:-}}" ]] || exit 1; exec "{sys.executable}" "$@"; fi
echo "$(basename "$1") ${{*:2}}" >> "{{log}}"
[[ "$*" != *--check* || -z "${{SOLVER_STALE:-}}" ]]
""")
    tool(tools / "ros2", RECORD)
    # As colcon does: the workspace gets the file that makes the package known.
    tool(tools / "colcon", RECORD + '[[ -z "${BUILD_FAILS:-}" ]] || { echo "no such base"; exit 1; }\n'
                                    'mkdir -p install && echo "export BRIDGE=built" > install/setup.bash\n')

    def call(*args, settings="", **env):
        path = tmp_path / "settings.py"
        path.write_text("from rtcosmik.config_loader import DefaultSettings\n\n\n"
                        f"class Settings(DefaultSettings):\n    pass\n{settings}")
        log.write_text("")
        done = subprocess.run(
            [str(root / "rtcosmik"), *args], capture_output=True, text=True, cwd=tmp_path,
            env={**os.environ, "PATH": f"{tools}:{os.environ['PATH']}", "ROS_HOME": str(tmp_path / "ros"),
                 "RTCOSMIK_SETTINGS_PATH": str(path), **env})
        return done, log.read_text().splitlines()

    return call


@pytest.mark.parametrize("args, script", [
    (["sample"], "fetch_sample.sh "),
    (["calibrate", "cameras", "--cameras", "0", "2"], "calibrate_cameras.py --cameras 0 2"),
    (["calibrate", "world", "--robot"], "set_world_frame.py --robot"),
    (["calibrate", "walk"], "calibrate_from_human.py "),
    (["live"], "run_pipeline.py --online"),
    (["live", "--cameras", "0", "2"], "run_pipeline.py --online --cameras 0 2"),
    (["offline", "--dataset", "D", "--task", "a task"], "run_pipeline.py --dataset D --task a task"),
    (["preview", "cameras"], "run_preview.py cameras"),
    (["preview", "fused", "--dataset", "D"], "run_preview.py fused --dataset D"),
    (["compare", "--reference", "R"], "compare_to_mocap.py --reference R"),
])
def test_a_command_runs_its_script_with_the_options_given(run, args, script):
    done, calls = run(*args)
    assert done.returncode == 0, done.stderr
    assert [call.rstrip() for call in calls] == [script.rstrip()]


# ------------------------------------------------- setup: what settings.py asks for

def test_setup_prepares_the_default_settings(run):
    done, calls = run("setup", SOLVER_STALE="1")
    assert done.returncode == 0, done.stderr
    assert calls == ["fetch_models.sh ", "fetch_sample.sh ", "fetch_fah.sh ",
                     "run_ocp_codegen.py --backend acados --profile realtime --preset budget --check",
                     "run_ocp_codegen.py --backend acados --profile realtime --preset budget"]


def test_setup_fetches_nothing_of_the_hands_without_them(run):
    _, calls = run("setup", settings="    hand_estimator = None\n")
    assert calls == ["fetch_models.sh ",
                     "run_ocp_codegen.py --backend acados --profile realtime --preset budget --check"]


def test_setup_keeps_a_solver_that_is_up_to_date(run):
    _, calls = run("setup")
    assert calls[-1] == "run_ocp_codegen.py --backend acados --profile realtime --preset budget --check"


def test_setup_prepares_what_the_settings_select(run):
    done, calls = run("setup", SOLVER_STALE="1", settings=(
        '    hand_estimator = "fah"\n    pose_estimator = "instanthmr"\n'
        '    mhe_backend = "fatrop"\n    mhe_profile = "accurate"\n    preset = "budget"\n'))
    assert done.returncode == 0, done.stderr
    # FAH's engines are calibrated on the sample's images. The other preset's solver is
    # not built: with the hands, fatrop's at 10 nodes takes 27 minutes and 15 GB.
    assert calls == ["fetch_models.sh --instanthmr", "fetch_sample.sh ", "fetch_fah.sh ",
                     "run_ocp_codegen.py --backend fatrop --profile accurate --preset budget --check",
                     "run_ocp_codegen.py --backend fatrop --profile accurate --preset budget"]


def test_setup_generates_no_solver_for_the_frame_by_frame_ik(run):
    _, calls = run("setup", settings='    ik_type = "sbs"\n    hand_estimator = None\n')
    assert calls == ["fetch_models.sh "]


def test_setup_stops_on_settings_that_are_refused(run):
    done, calls = run("setup", settings='    hand_estimator = "fha"\n')
    assert done.returncode != 0 and "hand_estimator" in done.stderr
    assert calls == []


# ------------------------------------------------------------------------ live --ros

def test_with_ros_the_package_is_built_then_launched(run):
    done, calls = run("live", "--ros")
    assert done.returncode == 0, done.stderr
    assert len(calls) == 2
    assert calls[0].startswith("colcon build --base-paths ") and calls[0].endswith("/checkout/ros2")
    assert calls[1] == "ros2 launch rtcosmik_ros start.launch.py"


def test_with_ros_the_options_are_the_launch_files(run, tmp_path):
    (tmp_path / "videos").mkdir()
    (tmp_path / "person.yaml").touch()
    done, calls = run("live", "--cameras", "0", "2", "--subject", "person.yaml", "--ros",
                      "--replay", "videos", "--cam-params", "videos", "use_rviz:=false")
    assert done.returncode == 0, done.stderr
    assert calls[1] == ("ros2 launch rtcosmik_ros start.launch.py cameras:=0 2 "
                        f"subject:={tmp_path}/person.yaml replay_dir:={tmp_path}/videos "
                        f"cam_calib_path:={tmp_path}/videos use_rviz:=false")


def test_with_ros_an_option_it_does_not_have_is_refused(run):
    done, calls = run("live", "--ros", "--no-save")
    assert done.returncode == 2 and "--no-save" in done.stderr
    assert calls == []


def test_with_ros_cameras_without_their_ids_are_refused(run):
    done, calls = run("live", "--ros", "--cameras", "--replay", "videos")
    assert done.returncode == 2 and "--cameras" in done.stderr
    assert calls == []


def test_a_package_that_does_not_build_is_not_launched(run):
    done, calls = run("live", "--ros", BUILD_FAILS="1")
    assert done.returncode != 0 and "no such base" in done.stderr
    assert len(calls) == 1


# --------------------------------------------------------------------- wrong use

def test_help_lists_the_commands(run):
    done, calls = run()
    assert done.returncode == 0 and calls == []
    for command in ("setup", "sample", "calibrate", "preview", "live", "offline", "compare", "settings.py"):
        assert command in done.stdout


@pytest.mark.parametrize("args", [["lvie"], ["calibrate"], ["calibrate", "camera"], ["setup", "--hands"]])
def test_an_unknown_command_is_refused_with_the_usage(run, args):
    done, calls = run(*args)
    assert done.returncode == 2 and "./rtcosmik setup" in done.stderr
    assert calls == []


def test_outside_the_container_it_says_how_to_enter_it(run):
    done, calls = run("live", NO_TOOLBOX="1")
    assert done.returncode == 1 and "docker/run.sh ./rtcosmik live" in done.stderr
    assert calls == []
