"""The recorded views as the toolbox's precomputed landmarks, and the stand-ins."""
from pathlib import Path

import numpy as np

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "comfi_1012_lifting"


def test_stand_ins_fill_only_what_is_missing_from_tracked_landmarks():
    from rtcosmik_paper.landmarks import MOCAP_DROPPED, with_stand_ins
    rng = np.random.default_rng(0)
    names = ["RPSI", "LPSI", "C7", "RWRI", "RMWRI", "RELB", "RMELB", "LWRI", "LMWRI", "LELB",
             "LMELB", "REar", "LEar", "Head"]
    given = {name: rng.normal(size=3) for name in names}
    completed = with_stand_ins(given)
    assert set(completed) == set(names) | set(MOCAP_DROPPED)
    assert all(completed[name] is given[name] for name in names)
    assert all(np.isfinite(completed[name]).all() for name in MOCAP_DROPPED)
    other = with_stand_ins(given, scale=0.6)
    assert all(not np.allclose(other[name], completed[name]) for name in MOCAP_DROPPED)


def test_views_become_files_the_toolbox_replays(tmp_path, paper_settings):
    from rtcosmik.calibration import Calibration
    from rtcosmik.front_end.precomputed import PrecomputedFrontEnd, read_landmarks
    from rtcosmik_paper.landmarks import PARITY_DROPPED, write_trial_landmarks
    names = list(paper_settings.marker_names)
    cameras, estimator = write_trial_landmarks(FIXTURE / "views" / "1012" / "Lifting.npz", tmp_path, names)
    assert cameras == [0, 2, 4, 6] and "fold 0" in estimator
    with np.load(FIXTURE / "views" / "1012" / "Lifting.npz") as views:
        recorded = views["poses3d"]
    tracked = [i for i, name in enumerate(names) if name not in PARITY_DROPPED]
    for c, camera in enumerate(cameras):
        arrays = read_landmarks(tmp_path / f"camera_{camera}.npz")
        np.testing.assert_array_equal(arrays["landmarks"][:, tracked], recorded[:, c])
        assert np.isfinite(arrays["landmarks"][arrays["valid"]]).all()
        assert list(arrays["marker_names"]) == names
    calibration = Calibration.load(FIXTURE / "cam_params" / "1012", cameras)
    front_end = PrecomputedFrontEnd(paper_settings, calibration, tmp_path, cameras)
    assert front_end.frames == len(recorded)


def test_stand_ins_complete_a_motion_capture_without_head_and_medial_leg_markers():
    from rtcosmik_paper.landmarks import with_stand_ins
    rng = np.random.default_rng(1)
    names = ["RASI", "LASI", "RPSI", "LPSI", "C7", "RSHO", "LSHO", "RELB", "LELB", "RMELB", "LMELB",
             "RWRI", "LWRI", "RMWRI", "LMWRI", "RKNE", "LKNE", "RANK", "LANK"]
    completed = with_stand_ins({name: rng.normal(size=3) for name in names})
    for name in ("Head", "REar", "LEar", "Nose", "REye", "LEye", "RMKNE", "LMKNE", "RMANK", "LMANK"):
        assert np.isfinite(completed[name]).all(), name
