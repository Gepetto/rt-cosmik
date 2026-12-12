"""RT-COSMIK's landmarks on an MHR mesh: SMPL-X vertices through MHR's mapping.

Each landmark is the barycentric combination of the MHR triangle the mapping
names; the hand landmarks of KNUCKLES are the named keypoints instead. A
mapping of another shape, or a vertex outside it, is refused.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")))

from rtcosmik.front_end.mhr import KNUCKLES, MHRLandmarks  # noqa: E402

FACES = np.array([[0, 1, 2], [2, 3, 4]])
MESH = np.array([[0.0, 0.0, 3.0], [1.0, 0.0, 3.0], [0.0, 1.0, 3.0], [1.0, 1.0, 3.0], [2.0, 2.0, 4.0]])
KEYPOINT_NAMES = ["nose", "right_middle_third_joint", "left_thumb_second_joint"]


def _mapping(tmp_path, triangles=(0, 1, 1), weights=((1, 0, 0), (0.2, 0.3, 0.5), (0, 0, 1))):
    path = tmp_path / "mhr2smplx_mapping.npz"
    np.savez(path, triangle_ids=np.asarray(triangles), baryc_coords=np.asarray(weights, float))
    return path


def test_a_landmark_is_its_triangles_barycentric_combination(tmp_path):
    landmarks = MHRLandmarks(_mapping(tmp_path), FACES, [1, 0, 2])
    points = landmarks(MESH)
    np.testing.assert_allclose(points[0], 0.2 * MESH[2] + 0.3 * MESH[3] + 0.5 * MESH[4], rtol=1e-6)
    np.testing.assert_allclose(points[1], MESH[0], rtol=1e-6)
    np.testing.assert_allclose(points[2], MESH[4], rtol=1e-6)
    # Batches of meshes too.
    np.testing.assert_allclose(landmarks(np.stack([MESH, MESH + 1]))[1], points + 1, rtol=1e-6)


def test_the_hand_landmarks_are_the_knuckles(tmp_path):
    names = ["RMID", "RASI", "LTHU"]
    keypoints = np.array([[9.0, 9.0, 9.0], [1.5, 2.5, 3.5], [4.0, 5.0, 6.0]])
    points = MHRLandmarks(_mapping(tmp_path), FACES, [0, 1, 2], names, KEYPOINT_NAMES)(MESH, keypoints)
    np.testing.assert_array_equal(points[0], keypoints[1])     # RMID: right_middle_third_joint
    np.testing.assert_array_equal(points[2], keypoints[2])     # LTHU: left_thumb_second_joint
    np.testing.assert_allclose(points[1], 0.2 * MESH[2] + 0.3 * MESH[3] + 0.5 * MESH[4], rtol=1e-6)
    assert set(KNUCKLES) == {"RTHU", "RMID", "RPIN", "LTHU", "LMID", "LPIN"}


def test_a_vertex_outside_the_mapping_is_refused(tmp_path):
    with pytest.raises(ValueError, match="out of"):
        MHRLandmarks(_mapping(tmp_path), FACES, [0, 3])


def test_a_mapping_of_another_shape_is_refused(tmp_path):
    with pytest.raises(ValueError, match="one triangle and three weights"):
        MHRLandmarks(_mapping(tmp_path, weights=((1, 0), (0, 1), (1, 0))), FACES, [0])
