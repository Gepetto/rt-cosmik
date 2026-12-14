"""Table I's NLF-3D rows: a trial's recorded NLF views, replayed in each camera configuration and scored.

The views were estimated once per trial, on every camera, with the landmark map of
the participant's fold (fitted on the other folds' participants). A configuration
uses its cameras' views; camera 0 is always the reference. Each run is scored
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
    configurations, published, keep_landmarks)``.
    """
    (dataset, views_root, reference_root, out_root, participant, task,
     configurations, published, keep_landmarks) = job
    from rtcosmik.config_loader import settings
    from rtcosmik_paper import thorax
    from rtcosmik_paper.landmarks import write_trial_landmarks
    from rtcosmik_paper.replay import replay

    formula = thorax.select(published)
    out_root = Path(out_root)
    landmark_dir = out_root / "landmarks" / participant / task
    rows = []
    try:
        write_trial_landmarks(Path(views_root) / participant / f"{task}.npz", landmark_dir,
                              list(settings.marker_names))
    except Exception as exc:
        status = f"{type(exc).__name__}: {exc}"[:300]
        return [dict.fromkeys(FIELDS, "") | {"configuration": name, "participant": participant,
                                             "task": task, "status": status}
                for name in configurations]
    reference = Path(reference_root) / participant / task
    landmarks = kept(settings.marker_names, MOCAP_DROPPED)
    for name in configurations:
        cameras = comfi.NLF_CONFIGURATIONS[name]
        row = dict.fromkeys(FIELDS, "") | {"configuration": name, "participant": participant,
                                           "task": task, "cameras": "-".join(map(str, cameras))}
        run_dir = out_root / "runs" / participant / task / name
        try:
            statuses = replay(landmark_dir, dataset, participant, task, cameras, run_dir, settings, formula)
            row["frames"] = sum(n for status, n in statuses.items() if status != "LOST")
            row.update(score_run(run_dir, reference, comfi.clock_offset(participant, task),
                                 settings, landmarks))
            row["status"] = "ok"
        except Exception as exc:
            row["status"] = f"{type(exc).__name__}: {exc}"[:300]
        rows.append(row)
    if not keep_landmarks:
        shutil.rmtree(landmark_dir, ignore_errors=True)
    return rows
