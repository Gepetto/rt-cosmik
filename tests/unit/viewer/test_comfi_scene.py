"""The COMFI scene, logged to Rerun: what it resolves from the dataset, what it
draws, and that it degrades.

The scene is logged to a recording saved in a file and read back. The dataset
tests run on one COMFI trial when ``COMFI_ROOT`` names the dataset's root, and
are skipped otherwise; the camera tests on the sample trial's calibration
(scripts/bash/fetch_sample.sh).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin
import pytest

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")))

from rtcosmik.calibration import Calibration      # noqa: E402
from rtcosmik.viewer.comfi_scene import ComfiScene, TrialAssets      # noqa: E402

from .recording import Recorded      # noqa: E402

COMFI = Path(os.environ.get("COMFI_ROOT", ""))
needs_comfi = pytest.mark.skipif(not os.environ.get("COMFI_ROOT")
                                 or not (COMFI / "cam_params" / "1012").is_dir(),
                                 reason="COMFI_ROOT does not name the COMFI dataset")
SAMPLE_CAMERAS = Path(__file__).resolve().parents[3] / "data" / "comfi_sample" / "cam_params" / "2112"
needs_sample = pytest.mark.skipif(not SAMPLE_CAMERAS.is_dir(), reason="sample trial not fetched")


def camera_in_world(calibration, index):
    """Camera ``index``'s axes and centre in the world, from its calibration."""
    R, T = calibration.projections[index][:, :3], calibration.projections[index][:, 3]
    return calibration.world_R @ R.T, calibration.world_R @ (-R.T @ T) + calibration.world_T


def human():
    import example_robot_data as robex
    return robex.human.HumanLoader(height=1.70, weight=51.0, gender="f").robot


def test_without_a_dataset_the_scene_is_bare(tmp_path):
    assets = TrialAssets.resolve(None, None, None)
    assert assets.missing == ["dataset"]
    recorded = Recorded(tmp_path / "scene.rrd")
    scene = ComfiScene(recorded.stream, assets=assets)
    assert scene.robot is None
    rows = recorded.read()
    assert not Recorded.under(rows, "/world/room")          # no table, plates or robot
    assert "/world" in rows                                 # the world, z up, is still there


def test_missing_assets_are_listed_not_raised(tmp_path):
    (tmp_path / "robot" / "robot_in_world").mkdir(parents=True)          # looks like COMFI
    assets = TrialAssets.resolve(tmp_path, "0000", "RobotWelding")
    assert "robot base pose" in assets.missing
    assert assets.robot_base is None
    recorded = Recorded(tmp_path / "scene.rrd")
    ComfiScene(recorded.stream, assets=assets)              # and it still draws
    assert not Recorded.under(recorded.read(), "/world/room/robot")


def test_another_dataset_gets_no_comfi_room(tmp_path):
    """Same layout, not COMFI: even with a forces/ folder and a task named like
    a COMFI bench task, no plates, table or robot are invented."""
    (tmp_path / "forces").mkdir()
    for task in ("Screwing", "RobotWelding"):
        assets = TrialAssets.resolve(tmp_path, "S01", task)
        assert assets.table is None and assets.force_plates == () and assets.robot_base is None
        recorded = Recorded(tmp_path / f"{task}.rrd")
        ComfiScene(recorded.stream, assets=assets)
        assert not Recorded.under(recorded.read(), "/world/room")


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


@needs_comfi
def test_scene_draws_the_room_and_follows_the_robot(tmp_path):
    assets = TrialAssets.resolve(COMFI, "1012", "RobotWelding")
    recorded = Recorded(tmp_path / "scene.rrd")
    scene = ComfiScene(recorded.stream, assets=assets)
    frames = sorted(assets.robot_joints)
    first = frames[len(frames) // 2]
    # A later frame where the robot has moved.
    later = next(frame for frame in frames[frames.index(first):]
                 if np.abs(assets.robot_joints[frame] - assets.robot_joints[first]).max() > 0.2)
    for frame in (first, later):
        recorded.stream.set_time("frame", sequence=frame)
        scene.show(frame)
    rows = recorded.read()

    assert len(Recorded.at(rows, "/world/room/table", "Boxes3D:half_sizes")) == 5  # top, 4 legs
    assert len(Recorded.at(rows, "/world/room/force_plates", "Boxes3D:half_sizes")) == 5
    link = [path for path in Recorded.under(rows, "/world/room/robot/") if "link4" in path][0]
    assert Recorded.at(rows, link, "Mesh3D:triangle_indices")     # its Collada meshes, drawn
    assert not np.allclose(Recorded.at(rows, link, "Transform3D:translation", first),
                           Recorded.at(rows, link, "Transform3D:translation", later))


def test_a_body_is_drawn_from_its_loaded_meshes_and_posed(tmp_path):
    person = human()
    recorded = Recorded(tmp_path / "scene.rrd")
    scene = ComfiScene(recorded.stream)
    scene.add_body("estimate", person.model, person.visual_model)
    recorded.stream.set_time("frame", sequence=3)
    scene.show(3, {"estimate": person.q0})
    rows = recorded.read()

    geometries = person.visual_model.geometryObjects
    assert len(Recorded.under(rows, "/world/bodies/estimate/")) == len(geometries)
    data, placements = person.model.createData(), pin.GeometryData(person.visual_model)
    pin.forwardKinematics(person.model, data, person.q0)
    pin.updateGeometryPlacements(person.model, data, person.visual_model, placements)
    for geometry, placement in zip(geometries, placements.oMg):
        path = f"/world/bodies/estimate/{geometry.name}"
        assert len(Recorded.at(rows, path, "Mesh3D:triangle_indices")) == geometry.geometry.num_tris
        np.testing.assert_allclose(Recorded.at(rows, path, "Transform3D:translation", 3),
                                   [placement.translation], atol=1e-6)


@needs_sample
def test_the_cameras_are_placed_and_show_their_images(tmp_path):
    calibration = Calibration.load(SAMPLE_CAMERAS, [0, 2, 4, 6])
    recorded = Recorded(tmp_path / "scene.rrd")
    scene = ComfiScene(recorded.stream, calibration)
    recorded.stream.set_time("frame", sequence=0)
    scene.show_images([np.full((720, 1280, 3), 128, np.uint8)] * 4)
    rows = recorded.read()

    for index, camera_id in enumerate(calibration.cameras):
        _, centre = camera_in_world(calibration, index)
        path = f"/world/cameras/camera_{camera_id}"
        np.testing.assert_allclose(Recorded.at(rows, path, "Transform3D:translation"), [centre],
                                   atol=1e-6)
        assert Recorded.at(rows, f"{path}/image", "Pinhole:resolution") == [[640, 360]]
        assert Recorded.at(rows, f"{path}/image", "EncodedImage:media_type", 0) == ["image/jpeg"]


@needs_sample
def test_landmarks_are_drawn_and_projected_into_each_camera(tmp_path):
    calibration = Calibration.load(SAMPLE_CAMERAS, [0, 2, 4, 6])
    recorded = Recorded(tmp_path / "scene.rrd")
    scene = ComfiScene(recorded.stream, calibration)
    recorded.stream.set_time("frame", sequence=0)
    scene.show_images([np.full((720, 1280, 3), 128, np.uint8)] * 4)
    axes, centre = camera_in_world(calibration, 0)
    ahead = centre + 2.0 * axes[:, 2]          # on camera 0's optical axis
    scene.set_markers("landmarks", [ahead, [np.nan] * 3])
    rows = recorded.read()

    np.testing.assert_allclose(Recorded.at(rows, "/world/markers/landmarks",
                                           "Points3D:positions", 0), [ahead], atol=1e-5)
    # Seen at the principal point, in the image shrunk to 640 px wide.
    K = np.asarray(calibration.intrinsics[0]) * 0.5
    pixels = Recorded.at(rows, f"/world/cameras/camera_{calibration.cameras[0]}/image/landmarks",
                         "Points2D:positions", 0)
    np.testing.assert_allclose(pixels, [[K[0, 2], K[1, 2]]], atol=1e-3)
