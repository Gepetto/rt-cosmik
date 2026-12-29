"""An offline run's folder is named after what distinguishes it (utils/dataset.run_variant).

The camera count and the IK, as always, and whatever differs from the defaults:
the pose estimator, or the landmark files a run replays instead, the preset and
the hands. A run with the default settings keeps its usual name.
"""
import pytest

from rtcosmik.config_loader import DefaultSettings, settings
from rtcosmik.utils.dataset import run_variant

CAMERAS = [0, 2, 4, 6]


@pytest.fixture(autouse=True)
def defaults(monkeypatch):
    for name in ("preset", "hand_estimator"):
        monkeypatch.setattr(settings, name, getattr(DefaultSettings, name))


def test_a_default_run_keeps_its_name():
    assert run_variant(CAMERAS) == "4cam_mhe_acados"


def test_another_pose_estimator_is_named(monkeypatch):
    monkeypatch.setattr(settings, "pose_estimator", "instanthmr")
    assert run_variant(CAMERAS) == "4cam_mhe_acados_instanthmr"


def test_replayed_landmarks_are_named_by_their_folder(monkeypatch):
    # Whatever estimator wrote them, not the one of the settings.
    monkeypatch.setattr(settings, "pose_estimator", "instanthmr")
    assert run_variant(CAMERAS, landmarks="/data/estimates/sam3d/") == \
        "4cam_mhe_acados_landmarks-sam3d"


def test_another_preset_is_named(monkeypatch):
    monkeypatch.setattr(settings, "preset", "standard")
    assert run_variant(CAMERAS[:1]) == "1cam_mhe_acados_standard"


def test_a_run_with_the_hands_and_one_without_do_not_share_a_folder(monkeypatch):
    names = set()
    for hands in (None, "fah"):
        monkeypatch.setattr(settings, "hand_estimator", hands)
        names.add(run_variant(CAMERAS))
    assert len(names) == 2 and "4cam_mhe_acados" in names
