"""The thoracic joint's placement: the formula behind the published numbers, or the toolbox's.

The thoracic joint lies the abdomen's length (a ratio of the subject's height) above
the pelvis, towards the middle of the shoulders. The published numbers placed it at
``pelvis + direction * (R_pelvis @ (0, length, 0))``, an element-wise product that is
right only when the world's up direction is a positive axis. The toolbox has since
corrected it to ``pelvis + length * direction``, which holds in any frame. On COMFI
(z up) the joint moves by about 3 mm, and the whole-body error of Table I by a few
hundredths of a degree.

The scripts of this folder use the published formula by default, so that they give
the published numbers; ``--release-thorax`` runs the toolbox's own. Everything else
is the toolbox's: only this one function is swapped, in this process.
"""
import numpy as np

from rtcosmik.human_model import model_utils

#: The toolbox's own formula.
RELEASE_THORAX = model_utils.get_thorax_pose


def published_thorax_pose(mks_positions, gender="m", subject_height=1.80):
    """The thorax frame with the joint where the published numbers placed it.

    The axes are the toolbox's (the pelvis's, orthogonalized); only the translation
    differs, computed as it was then.
    """
    pose = RELEASE_THORAX(mks_positions, gender, subject_height)
    abdomen_ratio = 0.0839 if gender == "m" else 0.0776
    pelvis_pose = model_utils.get_pelvis_pose(mks_positions, gender)
    pelvis = pelvis_pose[:3, 3].reshape(3, 1)
    direction = model_utils.get_torso_pose(mks_positions)[:3, 3].reshape(3, 1) - pelvis
    direction = direction / np.linalg.norm(direction)
    offset = (pelvis_pose[:3, :3].reshape(3, 3)
              @ np.array([[0.0], [subject_height * abdomen_ratio], [0.0]])).reshape(3, 1)
    pose[:3, 3] = (pelvis + direction * offset).reshape(3,)
    return pose


def select(published=True):
    """Use the published formula (default) or the toolbox's for every model built after this call.

    Returns:
        str: ``"published"`` or ``"release"``, for a run's run_info.json.
    """
    model_utils.get_thorax_pose = published_thorax_pose if published else RELEASE_THORAX
    return "published" if published else "release"
