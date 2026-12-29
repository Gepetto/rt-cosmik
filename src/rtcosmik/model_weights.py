"""Resolving model artefacts on disk for the running configuration.

Settings name a model generically; which file is actually loaded can depend on
the runtime setup. The detector is the case in point: TensorRT engines are
exported non-dynamic, so an engine only accepts the exact batch size it was
built for. ``scripts/bash/fetch_models.sh`` builds one engine per supported
camera count, named ``<stem>_b<N><suffix>``, and this module picks the one
matching the cameras in use. Tiled detection (``settings.detection_mode``) has
one more engine, for one image of ``settings.yolo_tiled_imgsz`` holding every
view: ``<stem>_tiled_<height>x<width><suffix>``.

:func:`estimator_arguments` gathers, for every entry point that builds a pose
estimator (:func:`estimator_class`), what the settings say it loads: the
detection mode and its detector engine, and the model's files (NLF's backend
and files, or InstantHMR's).

Kept next to config_loader rather than under front_end/ because it resolves
detector weights as well as the estimators', and is used by the pipeline as
well.
"""

import logging
from pathlib import Path

LOGGER = logging.getLogger(__name__)

#: The camera counts detected tiled; the others are detected one view at a time.
#: Up to four 1280 x 720 views, a 736 x 1280 detector image keeps each view at the
#: scale per-view detection gives it (640 x 360); five or six get 0.34 of their
#: width, and on the sample the person was then missed in 0.56 % of the views.
#: A single view is per-view detection already.
TILED_CAMERAS = (2, 3, 4)


def engine_path_for(base_path, num_cameras):
    """Return the per-camera-count engine path derived from a base path."""
    base = Path(base_path)
    return base.with_name(f"{base.stem}_b{num_cameras}{base.suffix}")


def engine_batch_size(engine_path):
    """Read the batch size an engine was built for, or None if unrecorded."""
    meta_path = Path(f"{engine_path}.meta")
    if not meta_path.is_file():
        return None
    try:
        return int(meta_path.read_text().strip().split(",")[0])
    except (OSError, ValueError, IndexError):
        return None


def engine_image_size(engine_path):
    """Read the detector image size (pixels) an engine was built for, or None
    if unrecorded."""
    meta_path = Path(f"{engine_path}.meta")
    if not meta_path.is_file():
        return None
    try:
        return int(meta_path.read_text().strip().split(",")[1])
    except (OSError, ValueError, IndexError):
        return None


def _check_image_size(engine, imgsz):
    """Refuse an engine recorded as built for other images than ``imgsz``."""
    recorded = engine_image_size(engine)
    if imgsz is not None and recorded not in (None, imgsz):
        raise RuntimeError(
            f"{engine} was built for {recorded}-pixel detector images, but settings.yolo_imgsz "
            f"is {imgsz}. Rebuild it with: ./rtcosmik setup, or bash scripts/bash/fetch_models.sh "
            f"(it builds the engines at yolo_imgsz)")


def available_camera_counts(base_path):
    """Camera counts that have an engine built for them, sorted."""
    base = Path(base_path)
    if not base.parent.is_dir():
        return []
    counts = []
    for candidate in base.parent.glob(f"{base.stem}_b*{base.suffix}"):
        batch = engine_batch_size(candidate)
        if batch is not None:
            counts.append(batch)
    return sorted(counts)


def resolve_detector_engine(base_path, num_cameras, imgsz=None):
    """
    Pick the detector engine built for ``num_cameras`` (and for ``imgsz``-pixel
    images, ``settings.yolo_imgsz``, when its ``.meta`` records a size).

    Falls back to ``base_path`` when no per-count engine exists, so an install
    predating the per-count layout keeps working as long as its single engine
    was built for the right number of cameras.

    Raises:
        FileNotFoundError: no engine matches and the fallback is unusable.
        RuntimeError: the engine records another camera count or image size.
    """
    candidate = engine_path_for(base_path, num_cameras)
    if candidate.is_file():
        recorded = engine_batch_size(candidate)
        if recorded not in (None, num_cameras):
            raise RuntimeError(
                f"{candidate} is named for {num_cameras} camera(s) but records batch={recorded}. "
                f"Rebuild it with: BATCHES={num_cameras} bash scripts/bash/fetch_models.sh"
            )
        _check_image_size(candidate, imgsz)
        LOGGER.info("Using detector engine for %d camera(s): %s", num_cameras, candidate)
        return str(candidate)

    base = Path(base_path)
    if base.is_file():
        recorded = engine_batch_size(base)
        if recorded in (None, num_cameras):
            _check_image_size(base, imgsz)
            LOGGER.info("Using detector engine %s for %d camera(s)", base, num_cameras)
            return str(base)

    available = available_camera_counts(base_path)
    hint = (f"engines are available for {available} camera(s)"
            if available else "no per-camera-count engines were found")
    model = Path(base_path).stem
    raise FileNotFoundError(
        f"No '{model}' detector engine for {num_cameras} camera(s) ({hint}).\n"
        f"Build one with: YOLO_EXPORT_MODELS={model} BATCHES={num_cameras} "
        f"bash scripts/bash/fetch_models.sh\n"
        f"(the detector is chosen by settings.yolo_model)"
    )


def tiled_engine_path(base_path, imgsz):
    """The engine of tiled detection for a (height, width) detector image."""
    base = Path(base_path)
    return base.with_name(f"{base.stem}_tiled_{imgsz[0]}x{imgsz[1]}{base.suffix}")


def tiled_detector_engine(base_path, imgsz):
    """The engine of tiled detection, recorded as built for one image of ``imgsz``.

    Raises:
        FileNotFoundError: no such engine.
        RuntimeError: its ``.meta`` records another batch or size, or nothing.
    """
    engine = tiled_engine_path(base_path, imgsz)
    size = f"{imgsz[0]}x{imgsz[1]}"
    rebuild = ("Build it with: ./rtcosmik setup, or bash scripts/bash/fetch_models.sh "
               f"(it builds the tiled engine for yolo_tiled_imgsz = {tuple(imgsz)})")
    if not engine.is_file():
        raise FileNotFoundError(f"No detector engine for tiled detection at {size} ({engine}).\n"
                                f"{rebuild}")
    meta = Path(f"{engine}.meta")
    recorded = meta.read_text().strip() if meta.is_file() else None
    if recorded != f"1,{size}":
        raise RuntimeError(f"{engine} is named for one {size} detector image but records "
                           f"{recorded or 'nothing'} ({meta}).\n{rebuild}")
    LOGGER.info("Using detector engine for tiled detection: %s", engine)
    return str(engine)


def detection_for(settings, num_cameras):
    """The detection that runs: ``settings.detection_mode``, except that tiled
    detection takes the camera counts of :data:`TILED_CAMERAS` only; the others
    are detected per view."""
    if settings.detection_mode == "tiled" and num_cameras not in TILED_CAMERAS:
        return "per_view"
    return settings.detection_mode


def detector_engine(settings, num_cameras):
    """The detector engine for :func:`detection_for` ``num_cameras`` cameras.

    Raises:
        FileNotFoundError, RuntimeError: as :func:`resolve_detector_engine` and
            :func:`tiled_detector_engine`.
    """
    detection = detection_for(settings, num_cameras)
    if detection != settings.detection_mode:
        LOGGER.info("tiled detection takes 2 to 4 cameras: each of the %d views is detected "
                    "on its own", num_cameras)
    if detection == "tiled":
        return tiled_detector_engine(settings.yolo_path, settings.yolo_tiled_imgsz)
    return resolve_detector_engine(settings.yolo_path, num_cameras, settings.yolo_imgsz)


def estimator_arguments(settings, num_cameras, pose_estimator=None):
    """The arguments that ``settings`` give the estimator of ``pose_estimator``
    (``"nlf"`` or ``"instanthmr"``; None for ``settings.pose_estimator``) for
    ``num_cameras`` cameras: all of them but the image size and the intrinsics.

    Raises:
        FileNotFoundError, RuntimeError: no usable detector engine for this
            detection and number of cameras (:func:`detector_engine`).
    """
    detection = {"yolo_path": detector_engine(settings, num_cameras),
                 "detection": detection_for(settings, num_cameras),
                 "tiled_imgsz": tuple(settings.yolo_tiled_imgsz),
                 "trigger": settings.detection_trigger,
                 "indices": settings.nlf_indices, "conf": settings.yolo_conf,
                 "imgsz": settings.yolo_imgsz, "device": settings.device}
    if (pose_estimator or settings.pose_estimator) == "instanthmr":
        return {**detection, "instanthmr_dir": settings.instanthmr_dir,
                "instanthmr_model": settings.instanthmr_model,
                "marker_names": list(settings.marker_names)}
    return {**detection, "nlf_path": settings.nlf_path, "cano_path": settings.cano_path,
            "backend": settings.nlf_backend, "engine_path": settings.nlf_engine_path}


def estimator_class(settings, pose_estimator=None):
    """The estimator class of ``pose_estimator`` (None for
    ``settings.pose_estimator``), which :func:`estimator_arguments` gives the
    arguments of: NLF's, or InstantHMR's (the same detection,
    :class:`~rtcosmik.front_end.estimator.PoseEstimator`, another model for the
    landmarks)."""
    if (pose_estimator or settings.pose_estimator) == "instanthmr":
        from rtcosmik.front_end.instanthmr.estimator import InstantHMREstimator
        return InstantHMREstimator
    from rtcosmik.front_end.nlf.estimator import NLFEstimator
    return NLFEstimator
