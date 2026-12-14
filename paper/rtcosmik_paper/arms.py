"""Table I's runs of a trial, scored: the baseline, and NLF's recorded views in each camera configuration.

The views were estimated once per trial, on every camera, with the landmark map of
the participant's fold (fitted on the other folds' participants). A configuration
uses its cameras' views (:data:`rtcosmik_paper.comfi.CONFIGURATIONS`): NLF-3D fuses
their metric 3D landmarks, NLF-2D triangulates their pixels. The baseline reads
COMFI's RTMPose keypoints (:mod:`rtcosmik_paper.baseline`). Each run is scored
against the trial's reference (``scripts/reference.py``).
"""
import shutil
from pathlib import Path

from rtcosmik_paper import comfi
from rtcosmik_paper.landmarks import MOCAP_DROPPED, kept
from rtcosmik_paper.scoring import ROW_FIELDS, score_run

FIELDS = ["configuration", "participant", "task", "cameras", "frames"] + ROW_FIELDS + ["status"]


def run_trial(job):
    """Pool worker: every configuration of one trial. Returns one :data:`FIELDS` row per configuration.

    ``job``: ``(dataset, views_root, reference_root, out_root, participant, task,
    configurations, published, keep_landmarks, augmenter_dir)``.
    """
    (dataset, views_root, reference_root, out_root, participant, task,
     configurations, published, keep_landmarks, augmenter_dir) = job
    from rtcosmik.calibration import Calibration
    from rtcosmik.config_loader import settings
    from rtcosmik_paper import thorax
    from rtcosmik_paper.landmarks import triangulated_view, write_trial_landmarks
    from rtcosmik_paper.baseline import run_baseline
    from rtcosmik_paper.protocol import protocol
    from rtcosmik_paper.replay import replay

    formula = thorax.select(published)
    out_root = Path(out_root)
    landmark_dir = out_root / "landmarks" / participant / task
    rows = []
    views = Path(views_root) / participant / f"{task}.npz" if views_root else None
    try:
        if any(run_of(name, participant, settings)[0] != "baseline" for name in configurations):
            write_trial_landmarks(views, landmark_dir, list(settings.marker_names))
    except Exception as exc:
        status = f"{type(exc).__name__}: {exc}"[:300]
        return [dict.fromkeys(FIELDS, "") | {"configuration": name, "participant": participant,
                                             "task": task, "status": status}
                for name in configurations]
    reference = Path(reference_root) / participant / task
    landmarks = kept(settings.marker_names, MOCAP_DROPPED)
    kind = comfi.views_kind(views) if views is not None else None
    for name in configurations:
        reconstruction, cameras, run_settings = run_of(name, participant, settings)
        row = dict.fromkeys(FIELDS, "") | {"configuration": name, "participant": participant,
                                           "task": task, "cameras": "-".join(map(str, cameras))}
        run_dir = out_root / "runs" / participant / task / name
        try:
            wanted = comfi.VIEWS_OF.get(name, comfi.TORCHSCRIPT)
            if reconstruction != "baseline" and kind != wanted:
                raise ValueError(f"the views were estimated with {kind}, {name} needs views of {wanted}")
            if reconstruction == "baseline":
                row["frames"] = run_baseline(dataset, participant, task, cameras, run_dir, settings,
                                             augmenter(augmenter_dir), formula)
            else:
                source = landmark_dir
                if reconstruction == "tri2d":
                    calibration = Calibration.load(Path(dataset) / "cam_params" / participant, cameras)
                    source = triangulated_view(views, calibration, list(settings.marker_names))
                    cameras = cameras[:1]
                with protocol(name):
                    statuses = replay(source, dataset, participant, task, cameras, run_dir, run_settings,
                                      formula)
                row["frames"] = sum(n for status, n in statuses.items() if status != "LOST")
            row.update(score_run(run_dir, reference, comfi.clock_offset(participant, task),
                                 run_settings, landmarks))
            row["status"] = "ok"
        except Exception as exc:
            row["status"] = f"{type(exc).__name__}: {exc}"[:300]
        rows.append(row)
    if not keep_landmarks:
        shutil.rmtree(landmark_dir, ignore_errors=True)
    return rows


def run_of(name, participant, settings):
    """``(reconstruction, cameras, settings)`` of a run: a configuration of Table I, or a variant of Table S1."""
    from rtcosmik_paper.variants import VARIANTS, settings_of
    if name in VARIANTS:
        return "fuse3d", [0, 2, 4, 6], settings_of(settings, name)
    return (*comfi.configuration(name, participant), settings)


_AUGMENTERS = {}


def augmenter(folder):
    """The augmenter's models, loaded once per process."""
    from rtcosmik_paper.augmenter import MODELS, Augmenter
    folder = folder or MODELS
    if folder not in _AUGMENTERS:
        _AUGMENTERS[folder] = Augmenter(folder)
    return _AUGMENTERS[folder]
