"""The paper's tables, from the per-trial and per-DoF scores of its runs.

Every value is the mean (SD) over the 18 participants of each participant's mean
over trials; errors are causal (no time alignment). A results folder holds, per
run, ``<run>.csv`` (one row per trial) and ``<run>_per_dof.csv`` (one row per trial
and scored degree of freedom), as ``scripts/table1.py`` writes them and as
``paper/results/table1`` holds the published ones.
"""
import pandas as pd

#: Table I's runs, as the paper names them.
TABLE1 = {
    "mmpose_0-2-4-6": ("RTMPose+LSTM", "4"),
    "nlf2d_0-2-4-6": ("NLF-2D", "4"), "nlf2d_0-2": ("NLF-2D", "2S"), "nlf2d_0-4": ("NLF-2D", "2F"),
    "nlf_0-2-4-6": ("NLF-3D", "4"), "nlf_0-2": ("NLF-3D", "2S"), "nlf_0-4": ("NLF-3D", "2F"),
    "nlf_0": ("NLF-3D", "1"),
}
HEADLINE, BASELINE = "nlf_0-2-4-6", "mmpose_0-2-4-6"
GROUPS = {"Lower limbs": ("Hip", "Knee", "Ankle"), "Trunk": ("Lumbar", "Cervical"),
          "Upper limbs": ("Clavicle", "Shoulder", "Elbow")}
PRONATION = "Pronation"


def cell(values, digits=2):
    return f"{values.mean():.{digits}f} ({values.std(ddof=1):.{digits}f})"


def markdown(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows] + [""]


def read(results, run, per_dof=False):
    """A run's per-trial (or per-DoF) scores, participants as text."""
    return pd.read_csv(results / f"{run}{'_per_dof' if per_dof else ''}.csv", dtype={"participant": str})


def by_participant(dofs, column, mask=None, absolute=False):
    """Participant means of a per-DoF column averaged over the DoF of each trial."""
    frame = dofs if mask is None else dofs[mask]
    values = frame[column].abs() if absolute else frame[column]
    per_trial = values.groupby([frame.participant, frame.task]).mean()
    return per_trial.groupby("participant").mean()


def accuracy(results):
    """Table I: joint-angle error overall and by region, bias, SD, marker error; and the lag."""
    rows = []
    for run, (front_end, cameras) in TABLE1.items():
        dofs, trials = read(results, run, per_dof=True), read(results, run)
        row = [front_end, cameras, cell(by_participant(dofs, "causal_rmse_deg")),
               cell(by_participant(dofs, "causal_rmse_deg", ~dofs.dof.str.contains(PRONATION)))]
        for names in GROUPS.values():
            row.append(cell(by_participant(dofs, "causal_rmse_deg", dofs.dof.str.contains("|".join(names)))))
        row += [cell(by_participant(dofs, "causal_bias_deg", absolute=True)),
                cell(by_participant(dofs, "causal_sd_deg")),
                cell(trials.groupby("participant").causal_marker_mm.mean(), 1),
                f"{trials.groupby('participant').lag.mean().mean():.1f}"]
        rows.append(row)
    header = ["Front end", "Cameras", "Whole body", "Without pronation"] + list(GROUPS) + [
        "Mean abs. bias", "SD", "Markers (mm)", "Lag (frames)"]
    return markdown(header, rows)


def per_dof(results):
    """NLF-3D, four cameras, per degree of freedom: RMSE, bias and SD."""
    dofs = read(results, HEADLINE, per_dof=True)
    mean = dofs.groupby(["participant", "dof"])[
        ["causal_rmse_deg", "causal_bias_deg", "causal_sd_deg"]].mean().reset_index()
    rows = [[dof, cell(g.causal_rmse_deg), f"{g.causal_bias_deg.mean():+.2f}",
             f"{g.causal_sd_deg.mean():.2f}"] for dof, g in mean.groupby("dof", sort=False)]
    return markdown(["DoF", "RMSE", "Bias", "SD"], rows)


def per_task(results):
    """Whole-body error per task, NLF-3D and the baseline with four cameras."""
    rows = []
    for run in (HEADLINE, BASELINE):
        dofs = read(results, run, per_dof=True)
        trial = dofs.groupby(["participant", "task"]).causal_rmse_deg.mean().reset_index()
        rows.append([TABLE1[run][0]] + [cell(g.causal_rmse_deg) for _, g in trial.groupby("task")])
    return markdown(["Front end"] + sorted(trial.task.unique()), rows)


def document(results):
    """The tables, as markdown."""
    return "\n".join(
        ["# Tables of the paper (COMFI)", "",
         "Mean (SD) over the 18 participants; errors are causal (no time alignment). "
         "Produced by `paper/scripts/tables.py`.", "",
         "## Joint-angle error (deg) and marker error", ""] + accuracy(results)
        + ["## Per degree of freedom, NLF-3D, four cameras (deg)", ""] + per_dof(results)
        + ["## Per task, four cameras (deg)", ""] + per_task(results))
