"""Posture REBA from RT-COSMIK's joint angles and landmarks.

Implements the Rapid Entire Body Assessment (Hignett & McAtamney, Applied
Ergonomics 31(2), 2000), frame by frame (:class:`PostureReba`, which every run
uses) or over a whole trial (:func:`trial`, for evaluation). Tables A, B and C
are the published tables. Ported from the paper's scorer (``reba_posture.py``
on the tii-resubmission branch), adapted to the full model. A video pipeline
does not observe everything REBA asks for, and the model's joint angles are not
anatomical angles, so the inputs need care:

* **Posture only.** Load/force (step 5), coupling (step 11) and activity (step
  14) count as zero: nothing in the data measures them. The result is a posture
  REBA, and should be called that.
* **Legs assume bilateral support** (there is no foot-contact estimate). Knee
  flexion adds +1 for 30-60 deg and +2 beyond 60; the more flexed knee counts.
* **Angles are relative to the person's neutral posture**: the median of every
  input over the first :data:`NEUTRAL_SECONDS` of tracked frames from a
  calibration, for which the person stands still (docs/overview.md). The
  model's joint zeros are not anatomical zeros: on the COMFI mocap, cervical
  flexion has a median of +22 deg during overhead work, and elbow flexion never
  falls below about 37 deg. Those frames are not scored.
* **Trunk flexion is inclination**, of the pelvis-centre-to-C7 axis from its
  direction in the neutral posture, signed forward in the person's own sagittal
  plane. REBA scores how far the trunk leans, not the pelvis-trunk joint angle;
  the two differ whenever the pelvis tilts, as in lifting and squatting. Taking
  the neutral axis as up makes it independent of the world frame's orientation.
* **Trunk side bending and twist** add the lumbar and thoracic lateral bending,
  and read the thoracic axial rotation.
* **Wrists** score from flexion-extension, +1 for radial-ulnar deviation;
  pronation-supination, about 40 deg off against mocap, is not read as twist.
* **Shoulder angles describe the arm's direction.** A raised arm has two
  descriptions in the model's three shoulder angles; flexion and abduction are
  read in the one with abduction within 90 deg, and an arm above the horizontal
  scores as above shoulder level.
* **Thresholds REBA leaves unspecified** ("twisted or side-bent", "abducted",
  "shoulder raised", "deviated") are those of the paper: 15 deg for the neck,
  5 deg for the trunk, 15 deg of shoulder abduction, a shoulder-to-ASIS distance
  25 mm above neutral; 15 deg of wrist deviation.
"""
import numpy as np

TABLE_A = np.array([  # [neck, trunk, legs]
    [[1, 2, 3, 4], [2, 3, 4, 5], [2, 4, 5, 6], [3, 5, 6, 7], [4, 6, 7, 8]],
    [[1, 2, 3, 4], [3, 4, 5, 6], [4, 5, 6, 7], [5, 6, 7, 8], [6, 7, 8, 9]],
    [[3, 3, 5, 6], [4, 5, 6, 7], [5, 6, 7, 8], [6, 7, 8, 9], [7, 8, 9, 9]],
])
TABLE_B = np.array([  # [upper arm, lower arm, wrist]
    [[1, 2, 2], [1, 2, 3]], [[1, 2, 3], [2, 3, 4]], [[3, 4, 5], [4, 5, 5]],
    [[4, 5, 5], [5, 6, 7]], [[6, 7, 8], [7, 8, 8]], [[7, 8, 8], [8, 9, 9]],
])
TABLE_C = np.array([  # [score A, score B]
    [1, 1, 1, 2, 3, 3, 4, 5, 6, 7, 7, 7], [1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 7, 8],
    [2, 3, 3, 3, 4, 5, 6, 7, 7, 8, 8, 8], [3, 4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9],
    [4, 4, 4, 5, 6, 7, 8, 8, 9, 9, 9, 9], [6, 6, 6, 7, 8, 8, 9, 9, 10, 10, 10, 10],
    [7, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11, 11], [8, 8, 8, 9, 10, 10, 10, 10, 10, 11, 11, 11],
    [9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12], [10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 12],
    [11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12], [12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12],
])

#: REBA action levels: 1 negligible, 2-3 low, 4-7 medium, 8-10 high, 11+ very high.
RISK_EDGES = (1, 3, 7, 10)
RISK_NAMES = ("negligible", "low", "medium", "high", "very high")

NECK_TWIST_DEG, TRUNK_TWIST_DEG = 15.0, 5.0
ABDUCTION_DEG, SHOULDER_RAISE_M = 15.0, 0.025
WRIST_FLEXION_DEG, WRIST_DEVIATION_DEG = 15.0, 15.0

#: The neutral posture: the first this many seconds of tracked frames from a
#: calibration. On the COMFI mocap no trial starts moving before 0.75 s (median
#: 1.7 s), and the neutral of a trial's first 0.5 s agrees with the one from its
#: separate static trial to -0.4 (SD 1.3) deg of trunk inclination.
NEUTRAL_SECONDS = 0.5

#: What a score holds, in order: the columns of ``reba.csv``.
COLUMNS = ("neck", "trunk", "legs", "upper_arm", "lower_arm", "wrist",
           "score_a", "score_b", "reba", "risk")

#: The joint angles REBA reads, by the model's joint angle names.
ANGLES = {
    "neck_flex": "Cervical_Flexion_Extension[rad]",
    "neck_side": "Cervical_Lateral_Bending[rad]",
    "neck_rot": "Cervical_Internal_External_Rotation[rad]",
    "lumbar_side": "Lumbar_Lateral_Bending[rad]",
    "thoracic_side": "Thoracic_Lateral_Bending[rad]",
    "trunk_rot": "Thoracic_Internal_External_Rotation[rad]",
    "r_knee": "Right_Knee_Flexion_Extension[rad]",
    "l_knee": "Left_Knee_Flexion_Extension[rad]",
    "r_sh_flex": "Right_Shoulder_Flexion_Extension[rad]",
    "l_sh_flex": "Left_Shoulder_Flexion_Extension[rad]",
    "r_sh_abd": "Right_Shoulder_Abduction_Adduction[rad]",
    "l_sh_abd": "Left_Shoulder_Abduction_Adduction[rad]",
    "r_elbow": "Right_Elbow_Flexion_Extension[rad]",
    "l_elbow": "Left_Elbow_Flexion_Extension[rad]",
    "r_wr_flex": "Right_Wrist_Flexion_Extension[rad]",
    "l_wr_flex": "Left_Wrist_Flexion_Extension[rad]",
    "r_wr_dev": "Right_Wrist_Radial_Ulnar_Deviation[rad]",
    "l_wr_dev": "Left_Wrist_Radial_Ulnar_Deviation[rad]",
}
#: The landmarks REBA reads: the trunk axis and forward direction, the shoulder raise.
LANDMARKS = ("RASI", "LASI", "RPSI", "LPSI", "C7", "RSHO", "LSHO")


def _wrap(degrees):
    return (degrees + 180.0) % 360.0 - 180.0


def _arm_direction(flexion, abduction):
    """Shoulder flexion and abduction with abduction within 90 deg, whichever
    of the two descriptions of the posture was stored."""
    abduction = _wrap(abduction)
    other = np.abs(abduction) > 90
    return (np.where(other, _wrap(flexion + 180), flexion),
            np.where(other, _wrap(180 - abduction), abduction))


def _raw(joints, landmarks):
    """Per-frame inputs before the neutral posture: angles in degrees, the trunk
    axis and the pelvis's forward direction (N, 3), the shoulder-to-ASIS
    distances in metres."""
    out = {key: np.degrees(np.asarray(joints[column], dtype=float))
           for key, column in ANGLES.items()}
    out["trunk_side"] = out.pop("lumbar_side") + out.pop("thoracic_side")
    for side in "rl":
        out[f"{side}_sh_flex"], out[f"{side}_sh_abd"] = _arm_direction(
            out[f"{side}_sh_flex"], out[f"{side}_sh_abd"])
    point = {name: np.asarray(landmarks[name], dtype=float).reshape(-1, 3) for name in LANDMARKS}
    asis, psis = (point["RASI"] + point["LASI"]) / 2, (point["RPSI"] + point["LPSI"]) / 2
    out["axis"] = point["C7"] - (asis + psis) / 2
    out["forward"] = asis - psis
    out["r_raise"] = np.linalg.norm(point["RSHO"] - point["RASI"], axis=1)
    out["l_raise"] = np.linalg.norm(point["LSHO"] - point["LASI"], axis=1)
    return out


def _finite(raw):
    """Frames whose every input is finite."""
    return np.all([np.isfinite(v).reshape(len(v), -1).all(1) for v in raw.values()], axis=0)


def _neutral(raw):
    """The neutral posture of the frames given: the median of every input; up
    is the median direction of the trunk axis."""
    neutral = {key: float(np.median(v)) for key, v in raw.items() if v.ndim == 1}
    axis = raw["axis"] / np.linalg.norm(raw["axis"], axis=1, keepdims=True)
    up = np.median(axis, axis=0)
    neutral["up"] = up / np.linalg.norm(up)
    return neutral


def score(x):
    """REBA of postures given relative to the neutral one.

    Args:
        x: per frame, in degrees from neutral, ``neck_flex``, ``neck_side``,
            ``neck_rot``, ``trunk_flex`` (forward positive), ``trunk_side``,
            ``trunk_rot``, ``r_knee`` and ``l_knee`` (flexion), ``r_sh_flex``,
            ``l_sh_flex``, ``r_sh_abd``, ``l_sh_abd``, ``r_elbow``, ``l_elbow``,
            ``r_wr_flex``, ``l_wr_flex``, ``r_wr_dev``, ``l_wr_dev``; and in
            metres above neutral, ``r_raise`` and ``l_raise`` (shoulder to ASIS).

    Returns:
        Each of :data:`COLUMNS` as a float array, ``risk`` an index of
        :data:`RISK_NAMES`; NaN where an input is not finite.
    """
    x = {key: np.atleast_1d(np.asarray(v, dtype=float)) for key, v in x.items()}
    neck = np.where((x["neck_flex"] > 20) | (x["neck_flex"] < 0), 2, 1)
    neck = neck + ((np.abs(x["neck_side"]) > NECK_TWIST_DEG)
                   | (np.abs(x["neck_rot"]) > NECK_TWIST_DEG))

    t = x["trunk_flex"]
    trunk = np.select([np.abs(t) <= 5, (t > -20) & (t < 20), ((t >= 20) & (t < 60)) | (t <= -20)],
                      [1, 2, 3], default=4)
    trunk = trunk + ((np.abs(x["trunk_side"]) > TRUNK_TWIST_DEG)
                     | (np.abs(x["trunk_rot"]) > TRUNK_TWIST_DEG))

    knee = np.maximum(x["r_knee"], x["l_knee"])
    legs = 1 + np.select([knee > 60, knee > 30], [2, 1], default=0)

    def upper(flex, abd, raise_):
        base = np.select([np.abs(flex) > 90, np.abs(flex) <= 20, flex <= 45], [4, 1, 2], default=3)
        return np.clip(base + (abd > ABDUCTION_DEG) + (raise_ > SHOULDER_RAISE_M), 1, 6)
    upper_arm = np.maximum(upper(x["r_sh_flex"], x["r_sh_abd"], x["r_raise"]),
                           upper(x["l_sh_flex"], x["l_sh_abd"], x["l_raise"]))

    def lower(elbow):
        return np.where((elbow >= 60) & (elbow <= 100), 1, 2)
    lower_arm = np.maximum(lower(x["r_elbow"]), lower(x["l_elbow"]))

    def wrist_of(flex, dev):
        return 1 + (np.abs(flex) > WRIST_FLEXION_DEG) + (np.abs(dev) > WRIST_DEVIATION_DEG)
    wrist = np.maximum(wrist_of(x["r_wr_flex"], x["r_wr_dev"]),
                       wrist_of(x["l_wr_flex"], x["l_wr_dev"]))

    score_a = TABLE_A[neck - 1, trunk - 1, legs - 1]
    score_b = TABLE_B[upper_arm - 1, lower_arm - 1, wrist - 1]
    reba = TABLE_C[score_a - 1, score_b - 1]
    risk = np.digitize(reba, RISK_EDGES, right=True)
    ok = np.all([np.isfinite(v) for v in x.values()], axis=0)
    out = dict(zip(COLUMNS, (neck, trunk, legs, upper_arm, lower_arm, wrist,
                             score_a, score_b, reba, risk)))
    return {key: np.where(ok, v, np.nan) for key, v in out.items()}


def _score(raw, neutral):
    """REBA of raw inputs relative to ``neutral``."""
    up = neutral["up"]
    forward = raw["forward"] - (raw["forward"] @ up)[:, None] * up
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    x = {key: v - neutral[key] for key, v in raw.items() if v.ndim == 1}
    x["trunk_flex"] = np.degrees(np.arctan2((raw["axis"] * forward).sum(1), raw["axis"] @ up))
    return score(x)


def trial(joints, landmarks, fs):
    """Per-frame posture REBA of a whole trial, relative to its neutral posture:
    the first :data:`NEUTRAL_SECONDS` of the frames whose inputs are all
    finite, which are not scored. As :class:`PostureReba` gives frame by frame
    for one calibration, its frames being those.

    Args:
        joints: mapping from joint angle name (:data:`ANGLES`) to its values
            over the trial, in radians.
        landmarks: mapping from landmark name (:data:`LANDMARKS`) to its (N, 3)
            positions, in metres.
        fs: the frame rate, in Hz.

    Returns:
        As :func:`score`: NaN for the neutral frames, the frames with an input
        missing, and every frame of a trial with too few frames for a neutral.
    """
    raw = _raw(joints, landmarks)
    rows = np.flatnonzero(_finite(raw))
    window = rows[:_frames(fs)]
    if len(window) < _frames(fs):
        return {key: np.full(len(raw["axis"]), np.nan) for key in COLUMNS}
    out = _score(raw, _neutral({key: v[window] for key, v in raw.items()}))
    for v in out.values():
        v[:window[-1] + 1] = np.nan
    return out


def _frames(fs):
    return max(1, round(NEUTRAL_SECONDS * fs))


class PostureReba:
    """Posture REBA frame by frame, relative to the person's neutral posture:
    that of the first :data:`NEUTRAL_SECONDS` of frames from each calibration,
    which are not scored.

    Args:
        joint_names: the names of the configuration's entries, in order
            (``settings.joint_angles_names``).
        marker_names: the landmark names, in order.
        fs: the frame rate, in Hz.

    Attributes:
        missing: the joint angles and landmarks REBA reads that the names lack;
            if any, no frame is scored.
    """

    def __init__(self, joint_names, marker_names, fs):
        joint_names, marker_names = list(joint_names), list(marker_names)
        self.missing = ([c for c in ANGLES.values() if c not in joint_names]
                        + [m for m in LANDMARKS if m not in marker_names])
        self._entries = len(joint_names)
        if not self.missing:
            self._joints = {c: joint_names.index(c) for c in ANGLES.values()}
            self._landmarks = {m: marker_names.index(m) for m in LANDMARKS}
        self._window = _frames(fs)
        self._frames, self._neutral = [], None

    def __call__(self, q, markers, calibrating):
        """One tracked frame's score.

        Args:
            q: the IK configuration, one entry per joint name.
            markers: (J, 3) landmarks, one per marker name, in metres.
            calibrating: the model was calibrated on this frame: a new neutral
                posture starts.

        Returns:
            A dict of :data:`COLUMNS`, integers, ``risk`` one of
            :data:`RISK_NAMES` (each None if an input is not finite); None
            during the neutral frames, or when :attr:`missing` is not empty.

        Raises:
            ValueError: ``q`` does not have one entry per joint name.
        """
        if len(q) != self._entries:
            raise ValueError(f"q has {len(q)} entries but {self._entries} joint names are defined")
        if self.missing:
            return None
        if calibrating:
            self._frames, self._neutral = [], None
        raw = _raw({c: q[[i]] for c, i in self._joints.items()},
                   {m: markers[[i]] for m, i in self._landmarks.items()})
        if self._neutral is None:
            if _finite(raw)[0]:
                self._frames.append(raw)
            if len(self._frames) == self._window:
                self._neutral = _neutral({key: np.concatenate([f[key] for f in self._frames])
                                          for key in raw})
            return None
        out = {key: int(v[0]) if np.isfinite(v[0]) else None
               for key, v in _score(raw, self._neutral).items()}
        out["risk"] = None if out["risk"] is None else RISK_NAMES[out["risk"]]
        return out
