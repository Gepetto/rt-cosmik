"""The fusion rules under lost views and outliers, by replay of the recorded views (Section S-II).

Each trial's recorded NLF views are replayed through the toolbox's fusion, filter and
moving-horizon IK under each fusion rule, clean and perturbed:

``mask``     every view is dropped, independently, for stretches of frames (mean
             ``STRETCH_S``), a share ``level`` of the time.
``outlier``  in one view per trial, one limb is displaced by ``level`` metres in a random
             direction, for stretches of frames (``OUTLIER_RATE`` of the time). Its
             uncertainty is left as recorded: the outlier is not announced.

A trial's perturbation depends only on the trial and the condition, so every rule sees
the same one. The levels of ``GRID`` are run on the participants of folds 0 and 1; per
perturbation, the mildest level that raises the equal-weight mean's causal error by
``MATERIAL_DEG`` (the strongest if none does) is then run on the twelve others.

A frame no view saw is left out, as the published runs did (``rtcosmik_paper.fused``).
The published study had a fourth rule, a weighted median, which the toolbox no longer
has; its published scores are in ``paper/results/robustness``.
"""
import json
import logging
from collections import OrderedDict
from pathlib import Path

import numpy as np

from rtcosmik_paper import comfi
from rtcosmik_paper import fusion_validation as fv
from rtcosmik_paper import statistics as st

RULES = ("mean", "invvar", "median")
ROBOT_TASKS = ("RobotPolishing", "RobotWelding")
FS = 40.0
VALIDATION = comfi.FOLDS[0] + comfi.FOLDS[1]
STRETCH_S = 1.0
OUTLIER_RATE = 0.2
MATERIAL_DEG = 0.5
BASELINE = "mean"
#: condition -> (perturbation, level), mildest first within a perturbation
GRID = OrderedDict([("clean", (None, 0.0)),
                    ("mask10", ("mask", 0.10)), ("mask25", ("mask", 0.25)), ("mask50", ("mask", 0.50)),
                    ("out10", ("outlier", 0.10)), ("out30", ("outlier", 0.30)), ("out100", ("outlier", 1.00))])


def tag(condition, rule):
    return f"robust_{condition}_{rule}"


def perturbation(condition, participant, task, names):
    """The edit of a recording's arrays for ``condition``, the same for every rule."""
    kind, level = GRID[condition]
    if kind is None:
        return None
    length = STRETCH_S * FS

    def edit(keypoints, poses, sigma):
        rng = fv.seeded(participant, task, condition)
        if kind == "mask":
            return fv.mask_views(keypoints, poses, sigma, level, length, rng)
        return keypoints, fv.inject_outliers(poses, names, level, OUTLIER_RATE, length, rng)[0], sigma
    return edit


def replay(job):
    """Pool worker: one condition and rule on one trial, written to its run folder."""
    out_root, views_root, dataset, participant, task, condition, rule, published = job
    from rtcosmik.config_loader import settings
    from rtcosmik.filtering.iir import MarkerFilter
    from rtcosmik.pipeline.solver import HumanSolver
    from rtcosmik.saver.csv_saver import CSVSaver
    from rtcosmik_paper import thorax
    from rtcosmik_paper.fused import fused_points
    from rtcosmik_paper.landmarks import PARITY_DROPPED, kept, with_stand_ins
    from rtcosmik_paper.runs import write_run_info
    formula = thorax.select(published)
    run_dir = Path(out_root) / "runs" / participant / task / tag(condition, rule)
    info = run_dir / "run_info.json"
    if info.exists() and "solver_failures" in json.loads(info.read_text()):
        return
    names = kept(settings.marker_names, PARITY_DROPPED)
    frames = fused_points(Path(views_root) / participant / f"{task}.npz",
                          Path(dataset) / "cam_params" / participant, None, rule,
                          perturbation(condition, participant, task, names))
    marker_filter = MarkerFilter(len(names), settings)
    height, weight, gender = comfi.subject(dataset, participant)
    solver = HumanSolver(settings, gender=gender, height=height, weight=weight, logger=logging.getLogger("solve"))
    saver = CSVSaver(str(run_dir), markers_header=["Frame"] + names,
                     joint_angles_header=list(settings.joint_angles_names))
    failed, q_last = 0, None
    for frame, points in frames:
        mks = dict(zip(names, marker_filter(points)))
        try:
            q = solver.solve(with_stand_ins(mks))
            ok = np.all(np.isfinite(q))
        except Exception:
            q, ok = None, False
        if not ok:
            failed += 1
            if q_last is None:
                continue
            q = q_last
        q_last = q
        row = OrderedDict([("Frame", frame + 1)])
        for name in names:
            row.update({f"{name}_{a}": float(v) for a, v in zip("xyz", mks[name])})
        saver.save_markers(row)
        saver.save_joint_angles(OrderedDict(zip(settings.joint_angles_names, (float(v) for v in q))))
    saver.close()
    write_run_info(run_dir, settings, formula, {"participant": participant, "task": task, "fusion": rule,
                                                "condition": condition, "perturbation": list(GRID[condition])},
                   frames=len(frames), solver_failures=failed)


def score(job):
    """Pool worker: the scores of one replayed condition and rule on one trial."""
    out_root, _, _, participant, task, condition, rule, _ = job
    from rtcosmik.config_loader import settings
    from rtcosmik_paper.scoring import score_run
    row = score_run(Path(out_root) / "runs" / participant / task / tag(condition, rule),
                    Path(out_root) / "reference" / participant / task,
                    comfi.clock_offset(participant, task), settings)
    row.update({"condition": condition, "rule": rule, "participant": participant, "task": task})
    return row


def causal(rows, condition, rule, tasks=None):
    """(participant, task) -> causal error of one condition and rule."""
    return {(r["participant"], r["task"]): float(r["causal_rmse_mean"]) for r in rows
            if r["condition"] == condition and r["rule"] == rule and (tasks is None or r["task"] in tasks)}


def participant_means(values):
    people = {}
    for (participant, _), value in values.items():
        people.setdefault(participant, []).append(value)
    return np.array([np.mean(v) for v in people.values()])


def chosen_levels(rows):
    """Per perturbation, the mildest level that costs the baseline ``MATERIAL_DEG`` on ``rows``."""
    clean = participant_means(causal(rows, "clean", BASELINE)).mean()
    chosen = {}
    for condition, (kind, _) in GRID.items():
        if kind is None or kind in chosen and chosen[kind][1]:
            continue
        cost = participant_means(causal(rows, condition, BASELINE)).mean() - clean
        chosen[kind] = (condition, cost >= MATERIAL_DEG)
    return [condition for condition, _ in chosen.values()]


def table(rows, conditions, rules=RULES):
    """Markdown: causal error per condition and rule, and each rule against the baseline."""
    scopes = (("all tasks", None), ("robot tasks", ROBOT_TASKS),
              ("other tasks", tuple(t for t in comfi.TASKS if t not in ROBOT_TASKS)))
    lines = []
    for label, tasks in scopes:
        lines += ["", f"**{label}**", "", "| Condition | " + " | ".join(rules) + " |",
                  "|---|" + "---|" * len(rules)]
        for condition in conditions:
            base = causal(rows, condition, BASELINE, tasks)
            cells = []
            for rule in rules:
                mine = causal(rows, condition, rule, tasks)
                means = participant_means(mine)
                cell = f"{means.mean():.2f} ± {means.std(ddof=1):.2f}"
                if rule != BASELINE:
                    diff, _ = st.matched_differences(mine, base)
                    cell += f" ({diff.mean():+.2f}, p = {st.paired_difference(diff)['p']:.3f})"
                cells.append(cell)
            lines.append(f"| {condition} | " + " | ".join(cells) + " |")
    return lines


def effects(rows, conditions):
    """Markdown: what each perturbation did to the runs (all tasks, baseline rule)."""
    lines = ["", "| Condition | Dropped frames per trial | Solver failures | Marker error (mm) |", "|---|---|---|---|"]
    for condition in conditions:
        mine = [r for r in rows if r["condition"] == condition and r["rule"] == BASELINE]
        lines.append(f"| {condition} | {np.mean([float(r['dropped_frames']) for r in mine]):.1f} | "
                     f"{sum(int(float(r['solver_failures'])) for r in mine)} | "
                     f"{np.mean([float(r['causal_marker_mm']) for r in mine]):.1f} |")
    return lines
