"""Posture REBA (ticket 68): the published sheet, the neutral posture, frame by frame.

The scores are checked against the REBA sheet (Hignett & McAtamney, 2000) from
angles given relative to the neutral posture; the neutral posture, the trunk's
inclination and the two descriptions of a raised arm from joint angles and
landmarks, over a trial and frame by frame.
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rtcosmik.config_loader import settings
from rtcosmik.ergonomics.reba import (
    ANGLES, NEUTRAL_SECONDS, RISK_NAMES, TABLE_A, TABLE_B, TABLE_C, PostureReba,
    score, trial)

FS = 40
NEUTRAL = round(NEUTRAL_SECONDS * FS)


def _neutral(**inputs):
    """One posture, in degrees (metres for the raise) from neutral."""
    x = {key: 0.0 for key in ("neck_flex", "neck_side", "neck_rot", "trunk_flex", "trunk_side",
                              "trunk_rot", "r_knee", "l_knee", "r_sh_flex", "l_sh_flex",
                              "r_sh_abd", "l_sh_abd", "r_raise", "l_raise", "r_elbow", "l_elbow",
                              "r_wr_flex", "l_wr_flex", "r_wr_dev", "l_wr_dev")}
    x["r_elbow"] = x["l_elbow"] = 80.0     # lower arm 1
    x.update(inputs)
    return {key: int(v[0]) for key, v in score(x).items()}


# ---- The sheet, from angles relative to neutral ----

@pytest.mark.parametrize("inputs, expected", [
    ({}, 1), ({"neck_flex": 15}, 1), ({"neck_flex": 25}, 2), ({"neck_flex": -5}, 2),
    ({"neck_side": 20}, 2), ({"neck_rot": -20}, 2), ({"neck_flex": 25, "neck_rot": 20}, 3)])
def test_neck(inputs, expected):
    assert _neutral(**inputs)["neck"] == expected


@pytest.mark.parametrize("inputs, expected", [
    ({}, 1), ({"trunk_flex": 10}, 2), ({"trunk_flex": -10}, 2), ({"trunk_flex": 30}, 3),
    ({"trunk_flex": -25}, 3), ({"trunk_flex": 70}, 4), ({"trunk_flex": 30, "trunk_side": 10}, 4),
    ({"trunk_rot": 10}, 2), ({"trunk_flex": 70, "trunk_rot": -10}, 5)])
def test_trunk(inputs, expected):
    assert _neutral(**inputs)["trunk"] == expected


@pytest.mark.parametrize("knee, expected", [(0, 1), (20, 1), (45, 2), (70, 3)])
def test_legs_on_both_feet(knee, expected):
    assert _neutral(r_knee=knee)["legs"] == expected
    assert _neutral(l_knee=knee)["legs"] == expected


@pytest.mark.parametrize("flexion, abduction, raise_, expected", [
    (0, 0, 0, 1), (30, 0, 0, 2), (-30, 0, 0, 2), (60, 0, 0, 3), (100, 0, 0, 4),
    (60, 20, 0, 4), (100, 20, 0, 5), (100, 20, 0.03, 6), (0, 0, 0.03, 2)])
def test_upper_arm(flexion, abduction, raise_, expected):
    assert _neutral(r_sh_flex=flexion, r_sh_abd=abduction, r_raise=raise_)["upper_arm"] == expected
    assert _neutral(l_sh_flex=flexion, l_sh_abd=abduction, l_raise=raise_)["upper_arm"] == expected


@pytest.mark.parametrize("elbow, expected", [(80, 1), (60, 1), (100, 1), (30, 2), (120, 2)])
def test_lower_arm(elbow, expected):
    assert _neutral(r_elbow=elbow)["lower_arm"] == expected


@pytest.mark.parametrize("flexion, deviation, expected", [
    (0, 0, 1), (10, 10, 1), (20, 0, 2), (-20, 0, 2), (0, -20, 2), (20, 20, 3)])
def test_wrist(flexion, deviation, expected):
    assert _neutral(l_wr_flex=flexion, l_wr_dev=deviation)["wrist"] == expected


def test_the_tables_are_the_published_ones():
    assert TABLE_A.shape == (3, 5, 4) and TABLE_B.shape == (6, 2, 3) and TABLE_C.shape == (12, 12)
    for table in (TABLE_A, TABLE_B, TABLE_C):     # a worse posture never scores lower
        for axis in range(table.ndim):
            assert (np.diff(table, axis=axis) >= 0).all()
    # Corners and a few cells, read off the sheet.
    assert (TABLE_A[0, 0, 0], TABLE_A[2, 4, 3], TABLE_A[1, 2, 1], TABLE_A[2, 0, 0]) == (1, 9, 5, 3)
    assert (TABLE_B[0, 0, 0], TABLE_B[5, 1, 2], TABLE_B[3, 1, 2], TABLE_B[2, 0, 0]) == (1, 9, 7, 3)
    assert (TABLE_C[0, 0], TABLE_C[11, 11], TABLE_C[5, 0], TABLE_C[0, 11], TABLE_C[7, 4]) == (1, 12, 6, 7, 10)


def test_scores_and_risk_levels():
    assert _neutral() == {"neck": 1, "trunk": 1, "legs": 1, "upper_arm": 1, "lower_arm": 1,
                          "wrist": 1, "score_a": 1, "score_b": 1, "reba": 1, "risk": 0}
    worst = _neutral(neck_flex=30, neck_side=20, trunk_flex=70, trunk_side=10, r_knee=90,
                     r_sh_flex=120, r_sh_abd=30, r_raise=0.05, r_elbow=20, r_wr_flex=30, r_wr_dev=30)
    assert (worst["score_a"], worst["score_b"], worst["reba"]) == (9, 9, 11)
    assert RISK_NAMES[worst["risk"]] == "very high"
    medium = _neutral(trunk_flex=30, r_sh_flex=60)          # A 2, B 3
    assert (medium["score_a"], medium["score_b"], medium["reba"]) == (2, 3, 2)
    assert RISK_NAMES[medium["risk"]] == "low"


def test_a_missing_input_scores_nothing():
    out = score({**{k: [0.0] for k in ("neck_flex", "neck_side", "neck_rot", "trunk_flex",
                                       "trunk_side", "trunk_rot", "r_knee", "l_knee", "r_sh_flex",
                                       "l_sh_flex", "r_sh_abd", "l_sh_abd", "r_raise", "l_raise",
                                       "r_elbow", "l_elbow", "r_wr_flex", "l_wr_flex", "r_wr_dev")},
                 "l_wr_dev": [np.nan]})
    assert all(np.isnan(v[0]) for v in out.values())


# ---- From joint angles and landmarks: the neutral posture ----

#: A person standing, metres: x forward, y left, z up.
STANDING = {"RASI": (0.05, -0.12, 1.0), "LASI": (0.05, 0.12, 1.0), "RPSI": (-0.08, -0.05, 1.02),
            "LPSI": (-0.08, 0.05, 1.02), "C7": (-0.05, 0.0, 1.5), "RSHO": (0.0, -0.18, 1.45),
            "LSHO": (0.0, 0.18, 1.45)}
PELVIS = np.mean([STANDING[m] for m in ("RASI", "LASI", "RPSI", "LPSI")], axis=0)


def _trial(n, lean=0.0, **angles):
    """``n`` frames: the person standing, the model's angles at zero but for
    ``angles`` (degrees, a value or one per frame), the trunk leaning forward by
    ``lean`` degrees (a value or one per frame) about the pelvis."""
    joints = {column: np.zeros(n) for column in ANGLES.values()}
    for key, value in angles.items():
        joints[ANGLES[key]] = np.radians(np.broadcast_to(value, n)).copy()
    lean = np.broadcast_to(lean, n)
    landmarks = {}
    for name, point in STANDING.items():
        point = np.asarray(point)
        if name in ("C7", "RSHO", "LSHO"):
            tilt = Rotation.from_euler("y", lean, degrees=True)
            landmarks[name] = PELVIS + tilt.apply(point - PELVIS)
        else:
            landmarks[name] = np.tile(point, (n, 1))
    return joints, landmarks


def test_the_neutral_frames_are_not_scored():
    joints, landmarks = _trial(NEUTRAL + 5)
    out = trial(joints, landmarks, FS)
    assert np.isnan(out["reba"][:NEUTRAL]).all()
    assert (out["reba"][NEUTRAL:] == 1).all()


def test_an_offset_of_the_model_held_in_the_neutral_posture_does_not_score():
    """The model's zeros are not anatomical: cervical flexion and elbow flexion
    held from the start are the person's neutral."""
    joints, landmarks = _trial(NEUTRAL + 5, neck_flex=22, r_elbow=37, l_elbow=37)
    out = trial(joints, landmarks, FS)
    assert (out["neck"][NEUTRAL:] == 1).all()


@pytest.mark.parametrize("lean, expected", [(0, 1), (10, 2), (30, 3), (-30, 3), (70, 4)])
def test_the_trunk_scores_its_inclination_from_the_neutral_posture(lean, expected):
    lean_after = np.r_[np.zeros(NEUTRAL), np.full(5, lean)]
    out = trial(*_trial(NEUTRAL + 5, lean=lean_after), FS)
    assert (out["trunk"][NEUTRAL:] == expected).all()


def test_the_scores_do_not_depend_on_the_world_frame():
    lean = np.r_[np.zeros(NEUTRAL), np.linspace(-40, 80, 30)]
    joints, landmarks = _trial(len(lean), lean=lean)
    rotation, shift = Rotation.from_euler("xyz", (100, -30, 50), degrees=True), np.array([2, -1, 3])
    moved = {name: rotation.apply(p) + shift for name, p in landmarks.items()}
    a, b = trial(joints, landmarks, FS), trial(joints, moved, FS)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


@pytest.mark.parametrize("flexion, abduction, expected", [(30, 0, 2), (60, 20, 4), (100, 20, 5)])
def test_both_descriptions_of_a_raised_arm_score_the_same(flexion, abduction, expected):
    for f, a in ((flexion, abduction), (flexion - 180, 180 - abduction), (flexion + 180, 180 - abduction)):
        after = lambda v: np.r_[np.zeros(NEUTRAL), np.full(3, v)]
        out = trial(*_trial(NEUTRAL + 3, r_sh_flex=after(f), r_sh_abd=after(a)), FS)
        assert (out["upper_arm"][NEUTRAL:] == expected).all(), (f, a)


def test_an_arm_abducted_above_the_shoulder_is_above_shoulder_level():
    after = np.r_[np.zeros(NEUTRAL), np.full(3, 120)]
    out = trial(*_trial(NEUTRAL + 3, r_sh_abd=after), FS)
    assert (out["upper_arm"][NEUTRAL:] == 5).all()


def test_a_trial_too_short_for_a_neutral_posture_scores_nothing():
    out = trial(*_trial(NEUTRAL - 1), FS)
    assert np.isnan(out["reba"]).all()


# ---- Frame by frame ----

def _varied(n, seed=0):
    rng = np.random.default_rng(seed)
    angles = {key: np.r_[np.zeros(NEUTRAL), rng.uniform(-100, 120, n - NEUTRAL)] for key in ANGLES}
    lean = np.r_[np.zeros(NEUTRAL), rng.uniform(-40, 90, n - NEUTRAL)]
    return _trial(n, lean=lean, **angles)


def _frame_by_frame(joints, landmarks, calibrations=(0,)):
    names = list(settings.joint_angles_names)
    marker_names = list(settings.marker_names)
    reba = PostureReba(names, marker_names, FS)
    out = []
    for f in range(len(landmarks["C7"])):
        q = np.zeros(len(names))
        for column, values in joints.items():
            q[names.index(column)] = values[f]
        markers = np.zeros((len(marker_names), 3))
        for name, values in landmarks.items():
            markers[marker_names.index(name)] = values[f]
        out.append(reba(q, markers, f in calibrations))
    return out


def test_frame_by_frame_is_the_trial_score():
    joints, landmarks = _varied(NEUTRAL + 60)
    landmarks["C7"][5] = np.nan          # not part of the neutral posture
    landmarks["C7"][NEUTRAL + 10] = np.nan
    whole = trial(joints, landmarks, FS)
    frames = _frame_by_frame(joints, landmarks)
    assert frames[:NEUTRAL + 1] == [None] * (NEUTRAL + 1)   # one frame of the window was NaN
    assert all(v is None for v in frames[NEUTRAL + 10].values())
    for f, row in enumerate(frames):
        if row is None:
            assert np.isnan(whole["reba"][f])
            continue
        for key, value in row.items():
            expected = whole[key][f]
            if key == "risk":
                assert value == (RISK_NAMES[int(expected)] if np.isfinite(expected) else None)
            else:
                assert value == (int(expected) if np.isfinite(expected) else None)
    assert len({row["risk"] for row in frames if row and row["risk"]}) >= 3


def test_a_calibration_starts_a_new_neutral_posture():
    n = 3 * NEUTRAL
    neck = np.r_[np.zeros(NEUTRAL + 5), np.full(n - NEUTRAL - 5, 30)]
    joints, landmarks = _trial(n, neck_flex=neck)
    frames = _frame_by_frame(joints, landmarks, calibrations=(0, NEUTRAL + 5))
    assert frames[NEUTRAL]["neck"] == 1
    assert frames[NEUTRAL + 5: 2 * NEUTRAL + 5] == [None] * NEUTRAL
    assert all(row["neck"] == 1 for row in frames[2 * NEUTRAL + 5:])   # 30 deg is the new neutral


def test_the_settings_name_everything_reba_reads():
    assert PostureReba(settings.joint_angles_names, settings.marker_names, FS).missing == []


def test_without_a_landmark_nothing_is_scored():
    names = [m for m in settings.marker_names if m != "C7"]
    reba = PostureReba(settings.joint_angles_names, names, FS)
    assert reba.missing == ["C7"]
    assert reba(np.zeros(len(settings.joint_angles_names)), np.zeros((len(names), 3)), True) is None


def test_a_configuration_of_the_wrong_length_is_refused():
    reba = PostureReba(settings.joint_angles_names, settings.marker_names, FS)
    with pytest.raises(ValueError, match="joint names"):
        reba(np.zeros(3), np.zeros((len(settings.marker_names), 3)), True)

