"""RT-COSMIK's landmarks on the mesh of the MHR body model.

InstantHMR, like SAM 3D Body, outputs the Momentum Human Rig (MHR) mesh: 18,439
vertices in the camera's frame. RT-COSMIK's landmarks are SMPL-X template
vertices (``settings.nlf_indices``), which NLF reads directly. MHR's own
SMPL-X mapping (``mhr2smplx_mapping.npz``, tools/mhr_smpl_conversion of
github.com/facebookresearch/MHR, Apache License 2.0;
scripts/bash/fetch_instanthmr.sh downloads it) places each SMPL-X vertex on
the MHR mesh as a triangle and barycentric weights. The landmarks keep NLF's
definition, with nothing fitted to motion capture.

The hands are the exception. The thumb, middle-finger and little-finger
landmarks are fingertips, and the model's hand is rigid, so curled fingers read
as a flexed wrist. MHR estimators are taken at the knuckles instead, MHR70
keypoints (:data:`KNUCKLES`): on six COMFI trials this halved SAM 3D Body's
wrist-flexion error, from 26.1 to 12.1 deg, below NLF's 14.4.
"""
import numpy as np

#: The hand landmarks taken at an MHR70 keypoint, by name: the knuckles.
KNUCKLES = {
    "RTHU": "right_thumb_second_joint", "RMID": "right_middle_third_joint",
    "RPIN": "right_pinky_third_joint",
    "LTHU": "left_thumb_second_joint", "LMID": "left_middle_third_joint",
    "LPIN": "left_pinky_third_joint",
}


class MHRLandmarks:
    """Named SMPL-X template vertices, located on MHR meshes.

    Args:
        mapping_path: MHR's ``mhr2smplx_mapping.npz``.
        faces: (F, 3) the MHR mesh's triangles, as the estimator gives them.
        vertices: the SMPL-X template vertices to locate, in order.
        names: the landmarks' names, in order; those of :data:`KNUCKLES` are
            then taken at their keypoint. None for points without names (the
            person's surface).
        keypoint_names: the MHR70 keypoints, in the estimator's order; needed
            with ``names``.

    Raises:
        ValueError: the mapping is not one row per SMPL-X vertex, or a vertex
            is out of its range.
    """

    def __init__(self, mapping_path, faces, vertices, names=None, keypoint_names=None):
        with np.load(mapping_path) as mapping:
            triangles, weights = mapping["triangle_ids"], mapping["baryc_coords"]
        if triangles.ndim != 1 or weights.shape != (len(triangles), 3):
            raise ValueError(f"{mapping_path} is not one triangle and three weights per SMPL-X vertex")
        vertices = np.asarray(vertices, dtype=int)
        if vertices.size and (vertices.min() < 0 or vertices.max() >= len(triangles)):
            raise ValueError(f"SMPL-X vertices out of {mapping_path}'s {len(triangles)}")
        self.ids = np.asarray(faces)[triangles[vertices]]               # (L, 3) MHR vertices
        self.weights = weights[vertices].astype(np.float32)            # (L, 3)
        self.knuckles = []                                             # (landmark, keypoint)
        if names is not None:
            self.knuckles = [(i, list(keypoint_names).index(KNUCKLES[name]))
                             for i, name in enumerate(names) if name in KNUCKLES]

    def __call__(self, vertices, keypoints=None):
        """The (..., L, 3) points of (..., V, 3) ``vertices``; ``keypoints`` (..., 70, 3) for the knuckles."""
        vertices = np.asarray(vertices)
        points = np.einsum("...ljc,lj->...lc", vertices[..., self.ids, :], self.weights)
        if self.knuckles:
            keypoints = np.asarray(keypoints)
            for landmark, keypoint in self.knuckles:
                points[..., landmark, :] = keypoints[..., keypoint, :]
        return points
