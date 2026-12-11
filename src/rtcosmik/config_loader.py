"""Load a single, import-stable settings module for multiprocessing spawn.

The spawn start method imports modules in fresh child interpreters, so the
settings module must have a canonical import path instead of an ad-hoc dynamic
loader identity.
"""

from dataclasses import dataclass, field
import difflib
import importlib.util
import logging
import math
import os
from pathlib import Path
from types import SimpleNamespace
from types import ModuleType
from typing import Optional

LOGGER = logging.getLogger(__name__)

#: Settings that take one of a fixed set of values; any other value is refused
#: when the settings load. Fusion follows triangulation.FUSION_RULES, the backend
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
}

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


@dataclass
class DefaultSettings:
    """Fallback settings, used only when there is no settings file at all.

    The defaults are those of settings.py, except ``device``;
    tests/unit/test_config_loader.py checks that they stay in step.
    """

    cosmik_path: str = field(init=False)
    # settings.py picks CUDA when available; this fallback does not import torch.
    device: str = "cpu"

    # SAVE
    no_trial: str = "test"
    SAVE_VID: bool = True
    SAVE_CSV: bool = True
    record_hotkeys: bool = False
    record_on_start: bool = True
    output_dir: str = field(init=False)  # <repo>/output
    SAVE_DIR: str = field(init=False)    # online trial directory

    # CAMERA
    fs: int = 40
    dt: float = field(init=False)
    width: int = 1280
    height: int = 720
    fourcc: str = "MJPG"
    cameras: tuple = (0, 2, 4, 6)

    # HUMAN
    human_height: float = 1.80
    human_weight: float = 70.0
    human_gender: str = "m"

    # VIEWER
    viewer_scene: bool = True

    # PATHS
    cam_calib_path: str = field(init=False)
    checkerboard_rows: int = 6
    checkerboard_columns: int = 7
    checkerboard_square_size: float = 0.108
    wand_marker_size: float = 0.176
    wand_tip_offset: tuple = (0.0, 0.271, 0.0)

    # FILTER
    order: int = 4
    cutoff_freq: float = 10
    filter_type: str = "lowpass"  # or "one_euro", which ignores order and cutoff_freq
    one_euro_min_cutoff: float = 1.0  # Hz, cutoff at rest
    one_euro_beta: float = 0.0  # Hz per (m/s), how fast the cutoff rises with speed

    # MODELS
    cano_path: str = field(init=False)
    nlf_path: str = field(init=False)
    nlf_backend: str = "tensorrt"  # the engine at nlf_engine_path; or "torchscript"
    nlf_engine_path: str = field(init=False)
    fusion: str = "invvar"  # "invvar", "mean" or "median"
    yolo_model: str = "yolov10n"
    yolo_path: str = field(init=False)
    yolo_conf: float = 0.2
    yolo_imgsz: int = 640
    detection_mode: str = "tiled"  # 2 to 4 views in one detector image; or "per_view"
    yolo_tiled_imgsz: tuple = (736, 1280)  # (height, width) of that image
    detection_trigger: str = "every_frame"  # or "when_lost": keypoint boxes between detections

    # IK
    ik_type: str = "mhe"
    ik_code: str = "c"
    shoulder_reseed: bool = False
    locked_joints: list = field(default_factory=list)  # names from MODEL_JOINTS
    restart_residual: Optional[float] = 0.020  # m; None never restarts after a gap
    restart_interval: float = 1.0  # s between two restarts
    mhe_backend: str = "acados"  # "acados" or "fatrop" (validated reference)
    mhe_profile: str = "realtime"  # "realtime" or "accurate"
    cost_weights: list = field(default_factory=lambda: [1, 1e-3, 1e-5])
    N: int = 10
    acados_export_dir: str = None  # default: <repo>/ocp
    acados_source_dir: str = None  # default: read from ACADOS_SOURCE_DIR env var

    # MARKERS
    marker_names: list = field(default_factory=lambda: [
        "RASI", "LASI", "RPSI", "LPSI",
        "C7", "T11", "T6", "RSHO", "LSHO", "RELB", "LELB", "RMELB", "LMELB", "RWRI", "LWRI", "RMWRI", "LMWRI",
        "RTHU", "LTHU", "RMID", "LMID", "RPIN", "LPIN",
        "RKNE", "LKNE", "RMKNE", "LMKNE", "RANK", "LANK", "RMANK", "LMANK",
        "R5MHD", "L5MHD", "RTOE", "LTOE", "RHEE", "LHEE",
        "Nose", "Head", "REar", "LEar", "REye", "LEye",
    ])
    keys_to_track_list: list = field(default_factory=lambda: [
        "RASI", "LASI", "RPSI", "LPSI",
        "C7", "T11", "T6", "RSHO", "LSHO", "RELB", "LELB", "RMELB", "LMELB", "RWRI", "LWRI", "RMWRI", "LMWRI",
        "RTHU", "LTHU", "RMID", "LMID", "RPIN", "LPIN",
        "RKNE", "LKNE", "RMKNE", "LMKNE", "RANK", "LANK", "RMANK", "LMANK",
        "R5MHD", "L5MHD", "RTOE", "LTOE", "RHEE", "LHEE",
        "Nose", "Head", "REar", "LEar", "REye", "LEye",
    ])
    nlf_indices: list = field(default_factory=lambda: [
        8421, 5727, 8371, 5677,
        5484, 5489, 5500, 6629, 3878, 7040, 4302, 7105, 4369, 7584, 4848, 7457, 4721,
        8079, 5361, 7794, 5058, 8022, 5286,
        6401, 3640, 6407, 3646, 8576, 5882, 8680, 8892,
        8474, 5780, 8463, 5770, 8635, 8846,
        9120, 9002, 616, 6, 9929, 9448,
    ])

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
        root = _guess_project_root()
        self.cosmik_path = str(root)
        self.output_dir = str(root / "output")
        self.SAVE_DIR = str(Path(self.output_dir) / self.no_trial)
        self.cam_calib_path = str(root / "config" / "cam_params")
        self.cano_path = str(root / "weights" / "canonical_verts" / "smplx.npy")
        self.nlf_path = str(root / "weights" / "nlf" / "nlf_s_multi_0.2.2.torchscript")
        self.nlf_engine_path = str(Path(self.nlf_path).with_suffix(".engine"))
        self.yolo_path = str(root / "weights" / "yolo" / f"{self.yolo_model}.engine")
        self.dt = 1 / self.fs


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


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


def load_settings():
    """Load the settings from ``RTCOSMIK_SETTINGS_PATH`` when set, else from the project's settings.py.

    A settings file that cannot be loaded is an error, never replaced by
    defaults. :class:`DefaultSettings` is used, with a warning, only when there
    is no settings file at all. Either way the settings are checked before they
    are returned.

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
        loaded, source = DefaultSettings(), "the built-in DefaultSettings"
    else:
        settings_module = _load_module_from_file("rtcosmik_project_settings", settings_file)
        if not hasattr(settings_module, "Settings"):
            raise RuntimeError(f"{settings_file} defines no Settings class")
        try:
            project_settings = settings_module.Settings()
        except Exception as exc:
            raise RuntimeError(f"Settings() in {settings_file} failed: {exc}") from exc
        # Settings loaded from an explicit file path are not importable as a
        # normal module in spawned children. Normalize to a stdlib type.
        loaded, source = _to_spawn_safe_settings(project_settings), settings_file
    problems = _problems(loaded)
    if problems:
        raise ValueError(f"invalid settings in {source}:\n"
                         + "\n".join(f"  - {problem}" for problem in problems))
    return loaded

# Singleton instance accessible throughout the package
settings = load_settings()
