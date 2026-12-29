"""Locating the pieces of one recorded trial on disk.

A recording is laid out the same way regardless of which study produced it::

    <dataset>/cam_params/<participant>/                      calibration
    <dataset>/videos/<participant>/<task>/camera_<i>.mp4     synchronised video
    <dataset>/metadata/<participant>.yaml                    height, weight, gender

so anything in this layout works, not one dataset in particular.
"""

import logging
from pathlib import Path
from typing import NamedTuple, Optional

from rtcosmik.calibration import Calibration
from rtcosmik.camera.cam_utils import recorded_videos
from rtcosmik.config_loader import DefaultSettings, number_problem, settings
from rtcosmik.utils.read_write_utils import read_subject_yaml

LOGGER = logging.getLogger(__name__)


# -----------------------
# Offline trial resolution
# -----------------------

# A recording is laid out the same way whether or not it comes from COMFI:
#   <dataset>/cam_params/<participant>/          calibration, see calibration.files
#   <dataset>/videos/<participant>/<task>/camera_<i>.mp4
#   <dataset>/metadata/<participant>.yaml        id, height, weight, gender
# --dataset/--participant/--task is shorthand for the three explicit paths;
# any dataset in this layout works, and the explicit flags take precedence.

def run_variant(cameras, landmarks=None):
    """Short tag naming the settings that distinguish one run from another.

    Offline results are indexed by it, so changing the IK method, the camera
    count, the pose estimator, the preset or the hands writes to a new directory instead
    of overwriting the previous run, and the variants stay directly comparable.
    The camera count and the IK are always named; the pose estimator, the
    preset and the hands only when they are not the defaults, so a default run keeps its
    name. A run replaying ``landmarks`` (a folder of landmark files, as
    ``run_pipeline.py --landmarks`` takes) is named by that folder instead of
    the estimator. The full configuration is recorded in each run's
    run_info.json; only the discriminating knobs go in the name.
    """
    parts = [f"{len(cameras)}cam", settings.ik_type]
    if settings.ik_type == "mhe":
        parts.append(settings.mhe_backend)
    if landmarks:
        parts.append(f"landmarks-{Path(landmarks).name}")
    elif settings.pose_estimator != DefaultSettings.pose_estimator:
        parts.append(settings.pose_estimator)
    if settings.preset != DefaultSettings.preset:
        parts.append(settings.preset)
    if settings.hand_estimator != DefaultSettings.hand_estimator:
        parts.append("nohands" if settings.hand_estimator is None else "hands")
    return "_".join(parts)


class Trial(NamedTuple):
    """One offline trial, ready to run."""

    #: The rig's calibration; ``calibration.cameras`` is the order the cameras run in.
    calibration: Calibration
    #: One video per camera, in the order of ``calibration.cameras``.
    videos: list
    #: The subject's YAML (height, weight, gender), or None.
    subject: Optional[Path]
    #: Where the run's results go.
    out_dir: Path


def load_trial(args):
    """The trial the arguments of :func:`add_trial_arguments` select.

    Its calibration is loaded with :meth:`Calibration.load`, which moves the
    first camera with a world pose to the front: the videos, given in the order
    of ``args.cameras``, come back in the calibration's order, each with its own
    camera.

    Raises:
        ValueError: the videos and ``args.cameras`` differ in number, or the
            arguments name no trial.
        FileNotFoundError: the trial directory or one of its videos is missing,
            or a calibration file is.
    """
    cam_params, videos, subject, out_dir = _trial_paths(args)
    if len(videos) != len(args.cameras):
        raise ValueError(
            f"{len(videos)} videos but {len(args.cameras)} cameras requested; "
            "pass --cameras matching the videos, in the same order"
        )
    calibration = Calibration.load(cam_params, args.cameras)
    by_camera = dict(zip(args.cameras, videos))
    return Trial(calibration, [by_camera[c] for c in calibration.cameras], subject, out_dir)


def _trial_paths(args):
    """Calibration folder, videos (in ``args.cameras`` order), subject and output folder."""
    cam_params = args.cam_params
    trial_dir = args.trial_dir
    subject = args.subject
    out_dir = args.out

    if args.dataset:
        if not (args.participant and args.task):
            raise ValueError("--dataset requires both --participant and --task")
        root = Path(args.dataset)
        cam_params = cam_params or root / "cam_params" / args.participant
        trial_dir = trial_dir or root / "videos" / args.participant / args.task
        subject = subject or root / "metadata" / f"{args.participant}.yaml"
        out_dir = out_dir or (Path(settings.output_dir) / args.participant
                              / args.task / run_variant(args.cameras, getattr(args, "landmarks", None)))
    elif not args.videos:
        if not trial_dir:
            raise ValueError("Offline mode needs --dataset, --trial-dir or --videos")
        out_dir = out_dir or (Path(settings.output_dir) / Path(trial_dir).name
                              / run_variant(args.cameras, getattr(args, "landmarks", None)))

    if args.videos:
        video_paths = [Path(v) for v in args.videos]
        out_dir = out_dir or (Path(settings.output_dir) / settings.no_trial
                              / run_variant(args.cameras, getattr(args, "landmarks", None)))
    else:
        trial_dir = Path(trial_dir)
        if not trial_dir.is_dir():
            raise FileNotFoundError(f"Trial directory does not exist: {trial_dir}")
        video_paths = [Path(path) for path in recorded_videos(trial_dir, args.cameras)]

    if cam_params is None:
        raise ValueError("Offline mode needs --cam-params (or --dataset)")

    return Path(cam_params), video_paths, (Path(subject) if subject else None), Path(out_dir)


def load_subject(subject_path):
    """Read subject anthropometry, falling back to the configured defaults."""
    if subject_path is None:
        LOGGER.warning(
            "No --subject given; using settings defaults (h=%.2f m, m=%.1f kg, %s)",
            settings.human_height, settings.human_weight, settings.human_gender,
        )
        return settings.human_height, settings.human_weight, settings.human_gender

    _, height, weight, gender = read_subject_yaml(subject_path)
    for key, value in (("height", height), ("weight", weight)):
        problem = number_problem(f"human_{key}", value)
        if problem:
            raise ValueError(f"{subject_path}: {key} {problem}")

    # The model's anthropometric regressions test `gender == 'm'`, so a spelled
    # out "male" would silently select the female scaling for every subject.
    normalized = str(gender).strip().lower()[:1]
    if normalized not in ("m", "f"):
        raise ValueError(f"Unrecognised gender {gender!r} in {subject_path}")

    LOGGER.info(
        "Subject %s: height=%.2f m, weight=%.1f kg, gender=%s",
        Path(subject_path).stem, height, weight, normalized,
    )
    return height, weight, normalized

def add_trial_arguments(parser, cameras_default=None):
    """Add the flags that select one offline trial.

    Shared by every offline entry point so they accept the same arguments.
    """
    parser.add_argument("--dataset", type=str, default=None,
                        help="Dataset root; shorthand for --cam-params/--trial-dir/--subject")
    parser.add_argument("--participant", type=str, default=None,
                        help="Participant id within --dataset")
    parser.add_argument("--task", type=str, default=None, help="Task name within --dataset")

    parser.add_argument("--cam-params", type=str, default=None,
                        help="Calibration directory (intrinsics/ and extrinsics/)")
    parser.add_argument("--trial-dir", type=str, default=None,
                        help="Directory holding camera_<i>.mp4 (or .mkv) for one trial")
    parser.add_argument("--subject", type=str, default=None,
                        help="Subject YAML with height, weight and gender")
    parser.add_argument("--videos", nargs="*", default=None,
                        help="Explicit video list, ordered to match --cameras")

    if cameras_default is None:
        cameras_default = list(settings.cameras)
    parser.add_argument("--cameras", type=int, nargs="+", default=cameras_default,
                        help="Camera ids to use; the first with a world pose is the reference")
    parser.add_argument("--out", type=str, default=None,
                        help="Output directory for the CSV files")
    return parser


TRIAL_CLI_EPILOG = (
    "Offline example (dataset in the standard layout):\n"
    "  %(prog)s --dataset /path/to/COMFI --participant 1012 --task Lifting\n"
    "Explicit paths work with any dataset in the same format:\n"
    "  %(prog)s --cam-params CAL/S03 --trial-dir VID/S03/Lifting --subject META/S03.yaml"
)
