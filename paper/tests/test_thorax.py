"""The thorax switch: the published formula moves only the joint's position, by millimetres on COMFI."""
from pathlib import Path

import numpy as np

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "comfi_1012_lifting"


def first_mocap_frame(settings):
    from rtcosmik_paper.landmarks import with_stand_ins
    from rtcosmik_paper.reference import head_raise, load_mocap_markers
    names, data = load_mocap_markers(FIXTURE / "mocap" / "aligned" / "1012" / "Lifting",
                                     settings.keys_to_track_list, head_raise("1012"))
    return with_stand_ins(dict(zip(names, data[0])))


def test_select_swaps_the_toolbox_function_and_back():
    from rtcosmik.human_model import model_utils
    from rtcosmik_paper import thorax
    assert thorax.select(True) == "published"
    assert model_utils.get_thorax_pose is thorax.published_thorax_pose
    assert thorax.select(False) == "release"
    assert model_utils.get_thorax_pose is thorax.RELEASE_THORAX


def test_published_formula_keeps_the_axes_and_moves_the_joint_by_millimetres(mocap_settings):
    from rtcosmik_paper import thorax
    markers = first_mocap_frame(mocap_settings)
    published = thorax.published_thorax_pose(markers, "f", 1.7)
    release = thorax.RELEASE_THORAX(markers, "f", 1.7)
    np.testing.assert_array_equal(published[:3, :3], release[:3, :3])
    moved = np.linalg.norm(published[:3, 3] - release[:3, 3])
    assert 0.5e-3 < moved < 10e-3, moved


def test_published_formula_is_the_element_wise_product(mocap_settings):
    """pelvis + direction * (R_pelvis @ (0, length, 0)), element by element."""
    from rtcosmik.human_model import model_utils
    from rtcosmik_paper import thorax
    markers = first_mocap_frame(mocap_settings)
    pelvis = model_utils.get_pelvis_pose(markers, "m")
    direction = model_utils.get_torso_pose(markers)[:3, 3] - pelvis[:3, 3]
    direction /= np.linalg.norm(direction)
    expected = pelvis[:3, 3] + direction * (pelvis[:3, :3] @ np.array([0.0, 1.8 * 0.0839, 0.0]))
    np.testing.assert_allclose(thorax.published_thorax_pose(markers, "m", 1.8)[:3, 3], expected,
                               rtol=0, atol=1e-15)
