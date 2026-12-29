"""Load a single, import-stable settings module for multiprocessing spawn.

The spawn start method imports modules in fresh child interpreters, so the
settings module must have a canonical import path instead of an ad-hoc dynamic
loader identity.
"""

import copy
from dataclasses import MISSING, Field, dataclass, field, fields
import difflib
import importlib.util
import logging
import math
import multiprocessing
import os
from pathlib import Path
import reprlib
import sys
from types import SimpleNamespace
from types import ModuleType
from typing import Optional

LOGGER = logging.getLogger(__name__)

#: The presets: settings chosen together by ``preset``, over the defaults; a line
#: of settings.py still wins over its preset. "budget", the default, is the fastest
#: configuration, and the one that keeps up with the hands: on the sample replayed live (4 cameras at 40 fps, RTX 4500 Ada)
#: 124 frame sets per second against "standard"'s 58, and on 36 COMFI trials the
#: same joint angles (-0.05 deg on average, no trial worse by more than 0.22 deg)
#: and markers (+0.3 mm), with 15-25 % more frame-to-frame jitter. With hands,
#: it finds them from the body's forearms instead of a hand detector: about 10
#: ms less per frame with two cameras (half the hand step), the hand's views
#: agreeing about 1.3 px less, a hand NLF is unsure of in a view not looked for there.
PRESETS = {
    "standard": {"detection_trigger": "every_frame", "N": 10, "hand_boxes": "detector"},
    "budget": {"detection_trigger": "when_lost", "N": 2, "hand_boxes": "body"},
}

#: Settings that take one of a fixed set of values; any other value is refused
#: when the settings load. Fusion follows fusion.FUSION_RULES, the backend
#: and profile ik.ocp_model.SOLVER_PROFILES (tests/unit/test_config_loader.py
#: checks both); the others are compared as strings where they are read.
CHOICES = {
    "fusion": ("invvar", "mean", "median"),
    "filter_type": ("lowpass", "one_euro"),
    "ik_type": ("mhe", "sbs"),
    "mhe_backend": ("acados", "fatrop"),
    "mhe_profile": ("realtime", "accurate"),
    "ik_code": ("c", "python"),
    "fourcc": ("MJPG", "YUYV"),
    "human_gender": ("m", "f"),
    "shoulder_reseed": (False, True),
    "nlf_backend": ("torchscript", "tensorrt"),
    "detection_mode": ("per_view", "tiled"),
    "detection_trigger": ("every_frame", "when_lost"),
    "preset": tuple(PRESETS),
    "pose_estimator": ("nlf", "instanthmr"),
    "instanthmr_model": ("medium-commercial", "medium"),
    "hand_estimator": (None, "fah"),
    "hand_boxes": ("detector", "body"),
    "SAVE_VID": (False, True),
    "SAVE_CSV": (False, True),
    "record_on_start": (False, True),
    "viewer_scene": (False, True),
}

#: The settings that are a number: which ones a run can use, and what the message
#: says they must be. Most others would run to the end, wrong, or fail far from here.
NUMBERS = {
    "human_height": (lambda v: 0.5 <= v <= 2.5, "a height in metres, from 0.5 to 2.5 (1.80 for 180 cm)"),
    "human_weight": (lambda v: v > 0, "a positive number of kilograms"),
    "fs": (lambda v: v > 0, "a positive number of images per second"),
    "cutoff_freq": (lambda v: v > 0, "a positive frequency in hertz"),
    "one_euro_min_cutoff": (lambda v: v > 0, "a positive frequency in hertz"),
    "one_euro_beta": (lambda v: v >= 0, "zero or a positive number"),
    "yolo_conf": (lambda v: 0 <= v <= 1, "a confidence from 0 to 1"),
}

#: The settings that are a whole number, and the least a run can use.
WHOLE_NUMBERS = {"width": 1, "height": 1, "order": 1, "N": 2}

#: The model's articulated joints, the names ``locked_joints`` may use, in the
#: model's order. They come from example-robot-data's human model;
#: tests/unit/test_config_loader.py checks them against it.
MODEL_JOINTS = (
    "left_hip_Z", "left_hip_X", "left_hip_Y", "left_knee_Z", "left_ankle_Z", "left_ankle_X",
    "middle_lumbar_Z", "middle_lumbar_X",
    "middle_thoracic_Z", "middle_thoracic_X", "middle_thoracic_Y",
    "left_clavicle_joint_X", "left_shoulder_Z", "left_shoulder_X", "left_shoulder_Y",
    "left_elbow_Z", "left_elbow_Y", "left_wrist_Z", "left_wrist_X",
    "middle_cervical_Z", "middle_cervical_X", "middle_cervical_Y",
    "right_clavicle_joint_X", "right_shoulder_Z", "right_shoulder_X", "right_shoulder_Y",
    "right_elbow_Z", "right_elbow_Y", "right_wrist_Z", "right_wrist_X",
    "right_hip_Z", "right_hip_X", "right_hip_Y", "right_knee_Z", "right_ankle_Z", "right_ankle_X",
)


def _guess_project_root() -> Path:
    """Best-effort root discovery for editable and source checkouts."""
    here = Path(__file__).resolve()
    for ancestor in here.parents:
        if (ancestor / "settings.py").exists() and (ancestor / "src" / "rtcosmik").exists():
            return ancestor
    for ancestor in here.parents:
        if (ancestor / "config").exists() and (ancestor / "weights").exists():
            return ancestor
    # Fallback for source tree layout: <root>/src/rtcosmik/config_loader.py
    return here.parents[2]


def _find_settings_file() -> Optional[Path]:
    """Locate the settings file: ``RTCOSMIK_SETTINGS_PATH`` when set, else the project's settings.py.

    Returns None when neither exists.

    Raises:
        FileNotFoundError: ``RTCOSMIK_SETTINGS_PATH`` is set but names no file.
    """
    env_path = os.getenv("RTCOSMIK_SETTINGS_PATH", "").strip()
    if env_path:
        candidate = Path(env_path).expanduser().resolve()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"RTCOSMIK_SETTINGS_PATH={candidate} does not point to a file")

    root = _guess_project_root()
    candidate = root / "settings.py"
    if candidate.is_file():
        return candidate
    return None


def _load_module_from_file(module_name: str, module_path: Path) -> ModuleType:
    """Import a Python module from an explicit file path.

    Raises:
        RuntimeError: the file is not a Python module, or importing it raised;
            the import's own exception is chained as the cause.
    """
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"{module_path} cannot be imported as a Python module")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise RuntimeError(f"{module_path} failed to load: {exc}") from exc
    return module


def _to_spawn_safe_settings(settings_obj):
    """Convert arbitrary settings objects to a pickle-friendly namespace."""
    data = {}
    for name in dir(settings_obj):
        if name.startswith("_"):
            continue
        try:
            value = getattr(settings_obj, name)
        except Exception:
            continue
        if callable(value):
            continue
        data[name] = value
    return SimpleNamespace(**data)


def _default_device():
    """The first GPU when PyTorch sees one, else the CPU."""
    import torch
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _value(value):
    """What a line of a settings subclass sets: a copy, so no two settings share a list."""
    if isinstance(value, Field):
        return value.default_factory() if value.default_factory is not MISSING else value.default
    return copy.deepcopy(value)


@dataclass
class DefaultSettings:
    """RT-COSMIK's settings with their defaults, the one place they are written.

    settings.py lists every setting a user may change, with what it does and
    its default, as a commented line; a line it uncomments, such as
    ``fusion = "median"``, changes that setting, with or without a type, and
    every other setting keeps its default. The settings computed from others
    (``None`` below) follow the lines they are computed from, unless a line
    sets them too. docs/configuration.md describes each setting.

    ``preset`` names a set of settings chosen together (:data:`PRESETS`): they
    replace the defaults, and the lines of settings.py replace them in turn.
    """

    preset: str = "budget"
    cosmik_path: str = field(init=False, default=None)  # computed: the checkout, root of the paths
    device: str = field(init=False, default=None)  # computed: "cuda:0" with a GPU, else "cpu"

    ### WHERE RESULTS ARE SAVED ###
    no_trial: str = "test"
    SAVE_VID: bool = True
    SAVE_CSV: bool = True
    record_on_start: bool = True
    output_dir: str = field(init=False, default=None)  # computed: <checkout>/output
    SAVE_DIR: str = field(init=False, default=None)    # computed: output_dir/<no_trial>

    ### CAMERAS ###
    fs: int = 40  # Hz
    dt: float = field(init=False, default=None)  # computed: 1 / fs
    width: int = 1280
    height: int = 720
    fourcc: str = "MJPG"
    cameras: tuple = (0, 2, 4, 6)
    worn_camera: Optional[int] = None  # a camera the person wears, beside these

    ### PERSON ###
    human_height: float = 1.80  # m
    human_weight: float = 70.0  # kg
    human_gender: str = "m"

    ### VIEWER ###
    viewer_scene: bool = True

    ### CALIBRATION ###
    cam_calib_path: str = field(init=False, default=None)  # computed: <checkout>/config/cam_params
    checkerboard_rows: int = 6  # inner corners
    checkerboard_columns: int = 7  # inner corners
    checkerboard_square_size: float = 0.108  # m
    wand_marker_size: float = 0.176  # m
    wand_tip_offset: tuple = (0.0, 0.271, 0.0)  # m
    wand_marker_id: Optional[int] = 20  # None: the only 4x4 marker in view

    ### FILTER ###
    order: int = 4
    cutoff_freq: float = 10  # Hz
    filter_type: str = "one_euro"
    one_euro_min_cutoff: float = 1.0  # Hz
    one_euro_beta: float = 5.0  # Hz per (m/s)

    ### POSE ESTIMATION ###
    cano_path: str = field(init=False, default=None)  # computed: weights/canonical_verts/smplx.npy
    nlf_path: str = field(init=False, default=None)  # computed: NLF's TorchScript model in weights/nlf
    nlf_backend: str = "tensorrt"
    nlf_engine_path: str = field(init=False, default=None)  # computed: nlf_path with .engine
    # NLF, or InstantHMR after the same detection (rtcosmik.front_end.instanthmr.estimator).
    pose_estimator: str = "nlf"
    instanthmr_model: str = "medium-commercial"
    instanthmr_dir: str = field(init=False, default=None)  # computed: weights/instanthmr
    # No hands, or "fah": FAH's 21 joints per hand beside the body (rtcosmik.hands),
    # their fingers fitted by the IK with the body. A long horizon (N) is not
    # advised with hands: the IK takes about ten times as long at 10 nodes as at
    # 2 (the budget preset's).
    hand_estimator: Optional[str] = "fah"
    fah_dir: str = field(init=False, default=None)  # computed: weights/fah
    hand_boxes: str = "detector"
    fusion: str = "invvar"
    # Benchmark engines, not checkpoints: the ranking inverts (4 cameras,
    # batch 4, 640: as .pt yolo11n 12.5 ms, yolov10n 14.9 ms; as .engine yolo11n
    # 15.7 ms, yolov10n 12.7 ms), and the pipeline loads engines.
    yolo_model: str = "yolov10n"
    yolo_path: str = field(init=False, default=None)  # computed: weights/yolo/<yolo_model>.engine
    yolo_conf: float = 0.2
    yolo_imgsz: int = 640
    detection_mode: str = "tiled"
    yolo_tiled_imgsz: tuple = (736, 1280)
    detection_trigger: str = "every_frame"

    ### INVERSE KINEMATICS ###
    ik_type: str = "mhe"
    ik_code: str = "c"
    shoulder_reseed: bool = True
    locked_joints: list = field(default_factory=list)
    restart_residual: Optional[float] = 0.020  # m
    restart_interval: float = 1.0  # s
    mhe_backend: str = "acados"
    mhe_profile: str = "realtime"
    cost_weights: list = field(default_factory=lambda: [1, 1e-3, 1e-5])
    N: int = 10
    acados_export_dir: str = None
    acados_source_dir: str = None

    ### LANDMARKS ###
    # The landmarks NLF estimates, with their SMPL-X vertices in nlf_indices.
    marker_names: list = field(default_factory=lambda: [
        "RASI", "LASI", "RPSI", "LPSI",
        "C7", "T11", "T6", "RSHO", "LSHO", "RELB", "LELB", "RMELB", "LMELB", "RWRI", "LWRI", "RMWRI", "LMWRI",
        "RTHU", "LTHU", "RMID", "LMID", "RPIN", "LPIN",
        "RKNE", "LKNE", "RMKNE", "LMKNE", "RANK", "LANK", "RMANK", "LMANK",
        "R5MHD", "L5MHD", "RTOE", "LTOE", "RHEE", "LHEE",
        "Nose", "Head", "REar", "LEar", "REye", "LEye",
    ])
    # The landmarks the inverse kinematics fits, among marker_names.
    keys_to_track_list: list = field(default_factory=lambda: [
        "RASI", "LASI", "RPSI", "LPSI",
        "C7", "T11", "T6", "RSHO", "LSHO", "RELB", "LELB", "RMELB", "LMELB", "RWRI", "LWRI", "RMWRI", "LMWRI",
        "RTHU", "LTHU", "RMID", "LMID", "RPIN", "LPIN",
        "RKNE", "LKNE", "RMKNE", "LMKNE", "RANK", "LANK", "RMANK", "LMANK",
        "R5MHD", "L5MHD", "RTOE", "LTOE", "RHEE", "LHEE",
        "Nose", "Head", "REar", "LEar", "REye", "LEye",
    ])
    nlf_indices: list = field(default_factory=lambda: [
        8421, 5727, 8371, 5677,  # pelvis
        5484, 5489, 5500, 6629, 3878, 7040, 4302, 7105, 4369, 7584, 4848, 7457, 4721,  # upper body
        8079, 5361, 7794, 5058, 8022, 5286,  # hands
        6401, 3640, 6407, 3646, 8576, 5882, 8680, 8892,  # legs
        8474, 5780, 8463, 5770, 8635, 8846,  # feet
        9120, 9002, 616, 6, 9929, 9448,  # face
    ])
    # The joint angle columns: COMFI's names, so that estimates and reference
    # motion capture compare without renaming.
    joint_angles_names: list = field(default_factory=lambda: [
        'Freeflyer_X[m]', 'Freeflyer_Y[m]', 'Freeflyer_Z[m]', 'Freeflyer_quaternion_X',
        'Freeflyer_quaternion_Y', 'Freeflyer_quaternion_Z', 'Freeflyer_quaternion_W',
        'Left_Hip_Flexion_Extension[rad]', 'Left_Hip_Abduction_Adduction[rad]',
        'Left_Hip_Internal_External_Rotation[rad]', 'Left_Knee_Flexion_Extension[rad]',
        'Left_Ankle_Plantarflexion_Dorsiflexion[rad]', 'Left_Ankle_Inversion_Eversion[rad]',
        'Lumbar_Flexion_Extension[rad]', 'Lumbar_Lateral_Bending[rad]',
        'Thoracic_Flexion_Extension[rad]', 'Thoracic_Lateral_Bending[rad]',
        'Thoracic_Internal_External_Rotation[rad]', 'Left_Clavicle_Elevation_Depression[rad]',
        'Left_Shoulder_Flexion_Extension[rad]', 'Left_Shoulder_Abduction_Adduction[rad]',
        'Left_Shoulder_Internal_External_Rotation[rad]', 'Left_Elbow_Flexion_Extension[rad]',
        'Left_Elbow_Pronation_Supination[rad]', 'Left_Wrist_Flexion_Extension[rad]',
        'Left_Wrist_Radial_Ulnar_Deviation[rad]', 'Cervical_Flexion_Extension[rad]',
        'Cervical_Lateral_Bending[rad]', 'Cervical_Internal_External_Rotation[rad]',
        'Right_Clavicle_Elevation_Depression[rad]', 'Right_Shoulder_Flexion_Extension[rad]',
        'Right_Shoulder_Abduction_Adduction[rad]',
        'Right_Shoulder_Internal_External_Rotation[rad]', 'Right_Elbow_Flexion_Extension[rad]',
        'Right_Elbow_Pronation_Supination[rad]', 'Right_Wrist_Flexion_Extension[rad]',
        'Right_Wrist_Radial_Ulnar_Deviation[rad]', 'Right_Hip_Flexion_Extension[rad]',
        'Right_Hip_Abduction_Adduction[rad]', 'Right_Hip_Internal_External_Rotation[rad]',
        'Right_Knee_Flexion_Extension[rad]', 'Right_Ankle_Plantarflexion_Dorsiflexion[rad]',
        'Right_Ankle_Inversion_Eversion[rad]',
    ])

    def __post_init__(self):
        # The lines of settings.py: a dataclass would keep the default of a line
        # written without a type, or in a subclass that is not a dataclass.
        names = {f.name for f in fields(DefaultSettings)}
        lines = {}
        for cls in reversed(type(self).__mro__):
            if cls is not DefaultSettings and issubclass(cls, DefaultSettings):
                lines.update((name, value) for name, value in vars(cls).items() if name in names)
        # The preset over the defaults, then the lines over the preset. An
        # unknown preset changes nothing here; the checks refuse it.
        preset = _value(lines["preset"]) if "preset" in lines else self.preset
        for name, value in PRESETS.get(preset, {}).items():
            setattr(self, name, copy.deepcopy(value))
        for name, value in lines.items():
            setattr(self, name, _value(value))
        # The computed settings, unless a line set them.
        if self.cosmik_path is None:
            self.cosmik_path = str(_guess_project_root())
        if self.device is None:
            self.device = _default_device()
        # str(): a value of another type is refused by the checks, by its name.
        root = Path(str(self.cosmik_path))
        if self.output_dir is None:
            self.output_dir = str(root / "output")
        if self.SAVE_DIR is None:
            self.SAVE_DIR = str(Path(str(self.output_dir)) / str(self.no_trial))
        if self.cam_calib_path is None:
            self.cam_calib_path = str(root / "config" / "cam_params")
        if self.cano_path is None:
            self.cano_path = str(root / "weights" / "canonical_verts" / "smplx.npy")
        if self.nlf_path is None:
            self.nlf_path = str(root / "weights" / "nlf" / "nlf_s_multi_0.2.2.torchscript")
        if self.nlf_engine_path is None:
            self.nlf_engine_path = str(Path(str(self.nlf_path)).with_suffix(".engine"))
        if self.instanthmr_dir is None:
            self.instanthmr_dir = str(root / "weights" / "instanthmr")
        if self.fah_dir is None:
            self.fah_dir = str(root / "weights" / "fah")
        if self.yolo_path is None:
            self.yolo_path = str(root / "weights" / "yolo" / f"{self.yolo_model}.engine")
        if self.dt is None and _is_number(self.fs) and self.fs > 0:
            self.dt = 1 / self.fs


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_whole(value, least):
    return isinstance(value, int) and not isinstance(value, bool) and value >= least


def number_problem(name, value):
    """What is wrong with the value of one of ``NUMBERS``, None when a run can use it."""
    usable, expected = NUMBERS[name]
    return None if _is_number(value) and usable(value) else f"must be {expected}; got {value!r}"


def _problems(loaded):
    """Every problem with loaded settings, one sentence each; empty when they are valid.

    The names are those of :class:`DefaultSettings`: none may be missing, and
    an unknown one, likely misspelled, would otherwise be silently ignored.
    """
    values = vars(_to_spawn_safe_settings(loaded))
    expected = vars(_to_spawn_safe_settings(DefaultSettings()))
    problems = []

    missing = sorted(set(expected) - set(values))
    if missing:
        problems.append(f"missing settings: {', '.join(missing)}")
    for name in sorted(set(values) - set(expected)):
        close = difflib.get_close_matches(name, list(expected), n=1)
        problems.append(f"unknown setting {name!r}"
                        + (f" (did you mean {close[0]!r}?)" if close else ""))

    for name, allowed in CHOICES.items():
        if name in values and values[name] not in allowed:
            problems.append(f"{name} is {values[name]!r}; expected one of {allowed}")

    for name in NUMBERS:
        problem = number_problem(name, values[name]) if name in values else None
        if problem:
            problems.append(f"{name} {problem}")
    for name, least in WHOLE_NUMBERS.items():
        if name in values and not _is_whole(values[name], least):
            problems.append(f"{name} must be a whole number, at least {least}; got {values[name]!r}")
    for name, value in values.items():
        if name.lower().endswith(("_dir", "_path")) and not (
                value is None or isinstance(value, (str, os.PathLike))):
            problems.append(f"{name} must be a path; got {value!r}")

    # Empty, the files would go to output/ itself, over another recording's.
    name = values.get("no_trial")
    if "no_trial" in values and not (isinstance(name, str) and name.strip()):
        problems.append(f"no_trial must be the name of a folder; got {name!r}")

    # A camera listed twice would count as two that agree.
    cameras = values.get("cameras")
    if "cameras" in values and not (
            isinstance(cameras, (list, tuple)) and cameras
            and all(_is_whole(camera, 0) for camera in cameras) and len(set(cameras)) == len(cameras)):
        problems.append("cameras must list the calibration ids of the cameras, each once, such as "
                        f"(0, 2); got {cameras!r}")

    weights = values.get("cost_weights")
    if "cost_weights" in values and not (
            isinstance(weights, (list, tuple)) and len(weights) == 3
            and all(_is_number(w) and w >= 0 for w in weights) and weights[0] > 0):
        problems.append("cost_weights must be 3 numbers, landmarks, state and acceleration, the first "
                        f"positive and none negative; got {weights!r}")

    # The time step follows the frame rate; the solver is generated with it.
    dt, fs = values.get("dt"), values.get("fs")
    if _is_number(dt) and _is_number(fs) and fs > 0 and not math.isclose(dt * fs, 1.0):
        problems.append(f"dt is {dt!r} but fs is {fs!r}: dt is 1/fs, set fs instead")

    # A digital filter's limit; the one-euro filter does not read cutoff_freq.
    cutoff = values.get("cutoff_freq")
    if (values.get("filter_type") == "lowpass" and _is_number(cutoff) and _is_number(fs)
            and fs > 0 and cutoff >= fs / 2):
        problems.append(f"cutoff_freq is {cutoff!r} Hz: the low-pass filter takes less than half of "
                        f"fs, {fs / 2:g} Hz")

    # apply_joint_locks refuses an unknown joint too, but only on the first frame.
    locked = values.get("locked_joints", [])
    if not isinstance(locked, (list, tuple)):
        problems.append(f"locked_joints must be a list of joint names, got {locked!r}")
    else:
        for joint in locked:
            if joint not in MODEL_JOINTS:
                close = difflib.get_close_matches(str(joint), MODEL_JOINTS, n=1)
                problems.append(f"locked_joints names a joint the model does not have: {joint!r}"
                                + (f" (did you mean {close[0]!r}?)" if close else ""))

    # Recovery after a gap. A residual written in millimetres would silently
    # never restart.
    residual = values.get("restart_residual")
    if residual is not None:
        if not _is_number(residual) or residual <= 0:
            problems.append("restart_residual must be a positive distance in metres, "
                            f"or None never to restart; got {residual!r}")
        elif residual >= 1.0:
            problems.append(f"restart_residual is {residual!r} m: it is in metres "
                            "(0.020 for 20 mm)")
    interval = values.get("restart_interval")
    if interval is not None and (not _is_number(interval) or interval < 0):
        problems.append("restart_interval must be zero or a positive number of seconds; "
                        f"got {interval!r}")

    # The detector images: their engines are built at these sizes, and the
    # detector's stride takes multiples of 32.
    size = values.get("yolo_imgsz")
    if size is not None and (isinstance(size, bool) or not isinstance(size, int)
                             or size <= 0 or size % 32):
        problems.append(f"yolo_imgsz must be a positive multiple of 32 pixels; got {size!r}")
    tiled = values.get("yolo_tiled_imgsz")
    if tiled is not None and not (
            isinstance(tiled, (list, tuple)) and len(tiled) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 and v % 32 == 0
                    for v in tiled)):
        problems.append("yolo_tiled_imgsz must be (height, width) in pixels, each a positive "
                        f"multiple of 32; got {tiled!r}")

    # The calibration checkerboard. OpenCV refuses fewer than 3 inner corners
    # each way, and a square size in millimetres would place every camera a
    # thousand times too far.
    for name in ("checkerboard_rows", "checkerboard_columns"):
        corners = values.get(name)
        if corners is not None and (isinstance(corners, bool) or not isinstance(corners, int)
                                    or corners < 3):
            problems.append(f"{name} counts the inner corners (squares - 1), at least 3; "
                            f"got {corners!r}")
    square = values.get("checkerboard_square_size")
    if square is not None:
        if not _is_number(square) or square <= 0:
            problems.append("checkerboard_square_size must be a positive length in metres; "
                            f"got {square!r}")
        elif square >= 1.0:
            problems.append(f"checkerboard_square_size is {square!r} m: it is in metres "
                            "(0.108 for 108 mm)")

    # The wand, in metres too: its marker gives the distance to every pointed
    # position, and the tip is that far from the marker.
    marker = values.get("wand_marker_size")
    if marker is not None:
        if not _is_number(marker) or marker <= 0:
            problems.append("wand_marker_size must be a positive length in metres; "
                            f"got {marker!r}")
        elif marker >= 1.0:
            problems.append(f"wand_marker_size is {marker!r} m: it is in metres "
                            "(0.176 for 176 mm)")
    tip = values.get("wand_tip_offset")
    if tip is not None:
        if not (isinstance(tip, (list, tuple)) and len(tip) == 3
                and all(_is_number(v) for v in tip)):
            problems.append("wand_tip_offset must be (x, y, z) in metres in the marker's "
                            f"frame; got {tip!r}")
        elif math.hypot(*tip) >= 2.0:
            problems.append(f"wand_tip_offset is {math.hypot(*tip):.1f} m long: it is in "
                            "metres ((0.0, 0.271, 0.0) for 271 mm)")
    marker_id = values.get("wand_marker_id")
    if marker_id is not None and not (isinstance(marker_id, int) and not isinstance(marker_id, bool)
                                      and 0 <= marker_id < 50):
        problems.append("wand_marker_id must be None or the id of the wand's marker in "
                        f"ArUco's 4x4 dictionary, 0 to 49; got {marker_id!r}")

    # A worn camera sees the hands only.
    worn = values.get("worn_camera")
    if worn is not None:
        if isinstance(worn, bool) or not isinstance(worn, int) or worn < 0:
            problems.append("worn_camera must be None or the calibration id of the camera the "
                            f"person wears; got {worn!r}")
        elif values.get("hand_estimator") is None:
            problems.append("worn_camera is for the hands: set hand_estimator = 'fah' too")

    # The landmarks are matched to their names by position (dict(zip(...))),
    # so lists that disagree would silently drop or misname landmarks.
    markers = values.get("marker_names")
    if markers is not None:
        repeated = sorted({m for m in markers if markers.count(m) > 1})
        if repeated:
            problems.append(f"marker_names repeats {', '.join(repeated)}")
        indices = values.get("nlf_indices")
        if indices is not None and len(indices) != len(markers):
            problems.append(f"nlf_indices has {len(indices)} entries but marker_names has "
                            f"{len(markers)}; NLF returns one landmark per index")
        untracked = [k for k in values.get("keys_to_track_list") or [] if k not in markers]
        if untracked:
            problems.append("keys_to_track_list names markers that are not in "
                            f"marker_names: {', '.join(untracked)}")
    # The moving-horizon OCP weights the untracked markers out: with none
    # tracked, it would silently fit nothing.
    tracked = values.get("keys_to_track_list")
    if tracked is not None and len(tracked) == 0:
        problems.append("keys_to_track_list is empty: the inverse kinematics would fit no marker")
    return problems


def _changes(loaded):
    """What the loaded settings change from the defaults, one ``name = value (default ...)`` each.

    A value the preset set says so. dt is left out, as it follows fs; lists are
    shortened to their first items.
    """
    values = vars(_to_spawn_safe_settings(loaded))
    defaults = vars(_to_spawn_safe_settings(DefaultSettings()))
    preset = PRESETS.get(values.get("preset"), {})
    short = reprlib.Repr()
    short.maxlist = short.maxtuple = 6
    short.maxstring = short.maxother = 200

    def change(name):
        note = f"default {short.repr(defaults[name])}"
        if name in preset and values[name] == preset[name]:
            note += f", set by the preset {values['preset']!r}"
        return f"{name} = {short.repr(values[name])} ({note})"

    return [change(name) for name in (f.name for f in fields(DefaultSettings))
            if name != "dt" and name in values and values[name] != defaults[name]]


def _overrule(loaded):
    """Set what runs where another setting overrules a value, and say what each
    became: InstantHMR gives no uncertainty to tell when a view loses the person
    (front_end.estimator), so its detector runs on every frame; with "when_lost",
    a view the person left would be fused as seen until the end of the run. Nor
    can it tell which hands a view sees (hands.stream.HAND_SEEN), so FAH finds
    them with its detector; with "body", it would find a hand at the end of
    every forearm, there or not."""
    overruled = []
    if loaded.pose_estimator == "instanthmr" and loaded.detection_trigger == "when_lost":
        loaded.detection_trigger = "every_frame"
        overruled.append("detection_trigger = 'every_frame', not 'when_lost': InstantHMR cannot tell "
                         "when a view loses the person")
    if (loaded.pose_estimator == "instanthmr" and loaded.hand_estimator == "fah"
            and loaded.hand_boxes == "body"):
        loaded.hand_boxes = "detector"
        overruled.append("hand_boxes = 'detector', not 'body': InstantHMR cannot tell which hands "
                         "a view sees")
    return overruled


def _with_preset(settings_class, preset):
    """``settings_class``, or a subclass whose one line names ``preset``."""
    if preset is None:
        return settings_class
    return type(settings_class.__name__, (settings_class,), {"preset": preset})


def load_settings(preset=None):
    """Load the settings from ``RTCOSMIK_SETTINGS_PATH`` when set, else from the project's settings.py.

    ``preset``, when given, replaces the file's preset, as a line of the file
    would (run_ocp_codegen.py generates the solver of every preset).

    A settings file that cannot be loaded is an error, never replaced by
    defaults. :class:`DefaultSettings` is used, with a warning, only when there
    is no settings file at all. Either way the settings are checked before they
    are returned, a value another setting overrules is replaced by what runs
    (InstantHMR's detector runs on every frame), and the main process says on
    stderr which file it loaded, which settings differ from their default, and
    what was overruled.

    Raises:
        FileNotFoundError: ``RTCOSMIK_SETTINGS_PATH`` is set but names no file.
        RuntimeError: the settings file fails to load, defines no ``Settings``
            class, or ``Settings()`` raises; the cause is chained.
        ValueError: the settings are invalid: a missing or unknown setting, a
            value outside :data:`CHOICES`, or landmark lists that disagree. The
            message lists every problem.
    """
    settings_file = _find_settings_file()
    if settings_file is None:
        LOGGER.warning("No project settings.py found; using in-file default settings.")
        loaded, source = _with_preset(DefaultSettings, preset)(), "the built-in DefaultSettings"
    else:
        settings_module = _load_module_from_file("rtcosmik_project_settings", settings_file)
        if not hasattr(settings_module, "Settings"):
            raise RuntimeError(f"{settings_file} defines no Settings class")
        try:
            project_settings = _with_preset(settings_module.Settings, preset)()
        except Exception as exc:
            raise RuntimeError(f"Settings() in {settings_file} failed: {exc}") from exc
        # Settings loaded from an explicit file path are not importable as a
        # normal module in spawned children. Normalize to a stdlib type.
        loaded, source = _to_spawn_safe_settings(project_settings), settings_file
    problems = _problems(loaded)
    if problems:
        raise ValueError(f"invalid settings in {source}:\n"
                         + "\n".join(f"  - {problem}" for problem in problems))
    overruled = _overrule(loaded)
    # Once per run: each spawned child loads the settings again as it imports
    # this module. Logging is not configured yet when the scripts import it.
    if multiprocessing.parent_process() is None:
        changes = _changes(loaded) + overruled
        print(f"RT-COSMIK settings from {source}: the defaults"
              + (", except:\n" + "\n".join(f"  {change}" for change in changes) if changes else ""),
              file=sys.stderr)
    return loaded

# Singleton instance accessible throughout the package
settings = load_settings()
