"""A COMFI trial's room: what it resolves from the dataset, what it draws, and
that it degrades.

The dataset tests run on one COMFI trial when ``COMFI_ROOT`` names the dataset's
root, and are skipped otherwise.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")))

from rtcosmik.viewer.comfi_scene import Room, TrialAssets, robot_joints_by_frame      # noqa: E402
from rtcosmik.viewer.page import Page      # noqa: E402

COMFI = Path(os.environ.get("COMFI_ROOT", ""))
needs_comfi = pytest.mark.skipif(not os.environ.get("COMFI_ROOT")
                                 or not (COMFI / "cam_params" / "1012").is_dir(),
                                 reason="COMFI_ROOT does not name the COMFI dataset")
SAMPLE_CAMERAS = Path(__file__).resolve().parents[3] / "data" / "comfi_sample" / "cam_params" / "2112"
needs_sample = pytest.mark.skipif(not SAMPLE_CAMERAS.is_dir(), reason="sample trial not fetched")


@pytest.fixture
def page():
    page = Page()
    yield page
    page.close()


def drawn(page):
    """The names of what the room added to the page, with their handles."""
    return {name: handle for name, handle in page.server.scene._handle_from_node_name.items()
            if name.startswith("/room")}


def human():
    import example_robot_data as robex
    return robex.human.HumanLoader(height=1.70, weight=51.0, gender="f").robot


def test_without_a_dataset_the_room_is_empty(page):
    assets = TrialAssets.resolve(None, None, None)
    assert assets.missing == ["dataset"]
    Room(page.server.scene, assets).show(0)
    assert not drawn(page)


def test_missing_assets_are_listed_not_raised(page, tmp_path):
    (tmp_path / "robot" / "robot_in_world").mkdir(parents=True)          # looks like COMFI
    assets = TrialAssets.resolve(tmp_path, "0000", "RobotWelding")
    assert "robot base pose" in assets.missing
    assert assets.robot_base is None
    Room(page.server.scene, assets).show(0)              # and it still draws
    assert not drawn(page)


def test_another_dataset_gets_no_comfi_room(page, tmp_path):
    """Same layout, not COMFI: even with a forces/ folder and a task named like
    a COMFI bench task, no plates, table or robot are invented."""
    (tmp_path / "forces").mkdir()
    for task in ("Screwing", "RobotWelding"):
        assets = TrialAssets.resolve(tmp_path, "S01", task)
        assert assets.table is None and assets.force_plates == () and assets.robot_base is None
        Room(page.server.scene, assets)
        assert not drawn(page)


@needs_comfi
def test_robot_trial_resolves_every_asset():
    assets = TrialAssets.resolve(COMFI, "1012", "RobotWelding")
    assert assets.robot_base is not None and assets.table is not None
    assert len(assets.force_plates) == 5
    frames = sorted(assets.robot_joints)
    assert len(frames) > 1000 and all(len(q) == 7 for q in assets.robot_joints.values())
    assert assets.missing == []


@needs_comfi
def test_tasks_without_a_robot_get_neither_robot_nor_table():
    assets = TrialAssets.resolve(COMFI, "1012", "Lifting")
    assert assets.robot_base is None and assets.table is None and assets.robot_joints == {}
    assert len(assets.force_plates) == 5


@needs_comfi
def test_the_robot_table_moves_with_the_robot():
    """The robot sits on its table, and was moved between sessions: the table
    follows the base, level, with its top at the base's height."""
    for participant in ("1012", "1118"):
        assets = TrialAssets.resolve(COMFI, participant, "RobotWelding")
        base, table = assets.robot_base, assets.table
        assert table["height"] == pytest.approx(base[2, 3])
        np.testing.assert_allclose(table["pose"][:3, 2], [0, 0, 1])              # level
        local = np.linalg.inv(table["pose"]) @ np.r_[base[:3, 3], 1.0]
        length, width = table["size"]
        assert abs(local[0]) < length / 2 and abs(local[1]) < width / 2      # base on the top


@needs_comfi
def test_work_bench_tasks_get_the_bench():
    for task in ("Screwing", "PolishingSat"):
        table = TrialAssets.resolve(COMFI, "1012", task).table
        assert table is not None and table["height"] < 0.9


def test_the_room_is_drawn_and_the_robot_moves(page):
    base = np.eye(4)
    base[:3, 3] = [1.0, 0.5, 0.8]
    states = {0: np.zeros(7), 5: np.full(7, 0.5)}
    table = {"pose": np.eye(4), "size": (1.2, 0.7), "height": 0.8}
    room = Room(page.server.scene, TrialAssets(robot_base=base, robot_joints=states, table=table,
                                               force_plates=(((0.5, 0.6), (-0.8, -0.3)),)))
    names = set(drawn(page))
    assert "/room/force_plates/0" in names
    assert {"/room/table/top", *(f"/room/table/leg_{i}" for i in range(4))} <= names

    def links():
        return np.array([handle.position for _, handle in room.robot.meshes])
    room.show(0)
    first = links()
    room.show(5)
    moved = links()
    assert len(first) and not np.allclose(first, moved)
    room.show(6)                          # no state at this frame: it keeps the last
    np.testing.assert_array_equal(links(), moved)


@needs_comfi
def test_a_trials_robot_moves_with_its_recorded_states(page):
    assets = TrialAssets.resolve(COMFI, "1012", "RobotWelding")
    room = Room(page.server.scene, assets)
    positions = []
    for frame in (min(assets.robot_joints), max(assets.robot_joints)):
        room.show(frame)
        positions.append(np.array([handle.position for _, handle in room.robot.meshes]))
    assert not np.allclose(*positions)


def test_a_robot_row_goes_with_the_frame_of_its_own_time(tmp_path):
    """Not to one 0.2 s away: the times are compared in ns, whatever unit pandas reads them in."""
    robot, video = tmp_path / "robot" / "aligned" / "1", tmp_path / "videos" / "1" / "T"
    robot.mkdir(parents=True)
    video.mkdir(parents=True)
    (video / "camera_0_timestamps.csv").write_text(
        "frame_index,timestamp\n0,2024-05-01T10:00:00.000000Z\n1,2024-05-01T10:00:00.500000Z\n")
    (robot / "1_T.csv").write_text(
        "_cam_time," + ",".join(f"panda_joint{i}_position[rad]" for i in range(1, 8)) + "\n"
        "2024-05-01T10:00:00.000000Z" + ",0.1" * 7 + "\n"
        "2024-05-01T10:00:00.300000Z" + ",0.2" * 7 + "\n")
    joints = robot_joints_by_frame(tmp_path, "1", "T")
    assert {frame: q.tolist() for frame, q in joints.items()} == {0: [0.1] * 7}
