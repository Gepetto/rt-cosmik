"""The paper's tables, from the per-trial and per-DoF scores of its runs.

Every value is the mean (SD) over the 18 participants of each participant's mean
over trials; errors are causal (no time alignment). A results folder holds, per
run, ``<run>.csv`` (one row per trial) and ``<run>_per_dof.csv`` (one row per trial
and scored degree of freedom), as ``scripts/table1.py`` writes them and as
``paper/results/table1`` holds the published ones.
"""
from pathlib import Path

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


#: Table S1: label -> runs (one, or a range over several).
TABLE_S1 = [
    ("Proposed (N = 7, 1-euro filter)", ["nlf_0-2-4-6"]),
    ("Per-frame inverse kinematics", ["sbs_fc"]),
    ("N = 1 to 20", ["n1_acados_rti", "mhe_N3_1e", "mhe_N5_1e", "nlf_0-2-4-6", "mhe_N10_1e",
                     "mhe_N15_1e", "mhe_N20_1e"]),
    ("No filter", ["mhe_N7_nofilter"]),
    ("5 Hz Butterworth filter", ["mhe_N7_o4c5"]),
    ("w_x = 1e-4", ["std_N7_ws1e-4_fc"]),
    ("w_x = 1e-2", ["std_N7_ws1e-2_fc"]),
    ("w_u = 1e-6 or 1e-4", ["mhe_N7_1e_wu1e-6", "mhe_N7_1e_wu1e-4"]),
    ("Inverse-variance weights", ["fusion_invvar"]),
]


def table_s1(results, published=()):
    """Table S1: whole-body error and jitter of each variant; the runs a row ranges over, and where they come from.

    RMSE: mean (SD) over participants of their mean over trials; jitter: mean over
    trials of the median absolute change of the scored angles between frames.
    """
    from rtcosmik_paper.statistics import results_file
    rows = []
    for label, runs in TABLE_S1:
        rmse, jitter, sources = [], [], []
        for run in runs:
            path, is_published = results_file(run, results, published)
            if path is None:
                rmse, sources = None, [f"{run}: missing"]
                break
            trials = pd.read_csv(path, dtype={"participant": str})
            trials = trials[trials.get("status", "ok") == "ok"] if "status" in trials else trials
            people = trials.groupby("participant").causal_rmse_mean.mean()
            rmse.append(people)
            jitter.append(trials.jitter_deg.mean())
            sources.append(f"{run}{' (published)' if is_published else ''}")
        if rmse is None:
            rows.append([label, "-", "-", "; ".join(sources)])
        elif len(rmse) == 1:
            rows.append([label, cell(rmse[0]), f"{jitter[0]:.3f}", "; ".join(sources)])
        else:
            means = [r.mean() for r in rmse]
            rows.append([label, f"{min(means):.2f}-{max(means):.2f}", f"{min(jitter):.3f}-{max(jitter):.3f}",
                         "; ".join(sources)])
    return markdown(["Variant", "RMSE (deg)", "Jitter (deg)", "Runs"], rows)


#: Table S8: (cameras, Fast SAM 3D Body's run, NLF-3D's run on the cameras Table I uses).
TABLE_S8 = [("Two facing", "fastsam_2-4", "nlf_0-4"), ("Two, same support", "fastsam_4-6", "nlf_0-2"),
            ("One", "fastsam_2", "nlf_0")]


def table_s8(results, published=()):
    """Table S8: Fast SAM 3D Body and NLF-3D with the same fusion, filter and IK, by region; pronation; markers."""
    from rtcosmik_paper.statistics import results_file
    rows = []
    for cameras, *runs in TABLE_S8:
        for run, front_end in zip(runs, ("Fast SAM 3D Body", "NLF-3D")):
            trials_path, is_published = results_file(run, results, published)
            dofs_path, _ = results_file(f"{run}_per_dof", results, published)
            dofs = pd.read_csv(dofs_path, dtype={"participant": str})
            trials = pd.read_csv(trials_path, dtype={"participant": str})
            row = [cameras, front_end + (" (published)" if is_published else ""),
                   cell(by_participant(dofs, "causal_rmse_deg"))]
            row += [cell(by_participant(dofs, "causal_rmse_deg", dofs.dof.str.contains("|".join(names))), 1)
                    for names in GROUPS.values()]
            row += [f"{by_participant(dofs, 'causal_rmse_deg', dofs.dof.str.contains(PRONATION)).mean():.1f}",
                    f"{trials.groupby('participant').causal_marker_mm.mean().mean():.0f}"]
            rows.append(row)
    return markdown(["Cameras", "Front end", "Whole body"] + list(GROUPS) + ["Pronation", "Markers (mm)"], rows)


def other_networks(results, published=()):
    """NLF-3D with four cameras from views estimated with TensorRT, per view and tiled, against TorchScript's.

    Per trial, the whole-body error's difference from the TorchScript run; its largest
    absolute value and its mean.
    """
    from rtcosmik_paper.statistics import results_file
    path, _ = results_file(HEADLINE, results, published)
    base = pd.read_csv(path, dtype={"participant": str}).set_index(["participant", "task"]).causal_rmse_mean
    rows = []
    for run, label in (("h_trt_1e", "TensorRT"), ("h_trt_tiled_1e", "TensorRT, tiled detection")):
        path, is_published = results_file(run, results, published)
        if path is None:
            continue
        other = pd.read_csv(path, dtype={"participant": str}).set_index(["participant", "task"]).causal_rmse_mean
        d = (other - base).dropna()
        worst = d.abs().idxmax()
        rows.append([label + (" (published)" if is_published else ""), len(d), f"{d.abs().max():.3f}",
                     " ".join(worst), f"{d.mean():+.3f}"])
    return markdown(["Networks", "Trials", "Largest difference (deg)", "On", "Mean difference (deg)"], rows)


def one_euro_choice(results, published=()):
    """The One-Euro filter's setting chosen in each fold, on the fold's fitting participants.

    Among the 20 settings of the grid, those whose jitter does not exceed the 5 Hz
    Butterworth filter's, the one with the lowest causal error; each a mean over the
    participants of the other folds (each participant's mean over trials).
    """
    from rtcosmik_paper import comfi
    from rtcosmik_paper.statistics import results_file
    from rtcosmik_paper.variants import ONE_EURO_GRID

    def table(run):
        path, _ = results_file(run, results, published)
        trials = pd.read_csv(path, dtype={"participant": str})
        return trials.groupby("participant")[["causal_rmse_mean", "jitter_deg"]].mean()

    grid = {name: table(name) for name in ONE_EURO_GRID}
    butterworth = table("mhe_N7_o4c5")
    rows = []
    for fold, members in enumerate(comfi.FOLDS):
        fit = [p for p in butterworth.index if p not in members]
        limit = butterworth.loc[fit, "jitter_deg"].mean()
        allowed = {name: t for name, t in grid.items() if t.loc[fit, "jitter_deg"].mean() <= limit}
        best = min(allowed, key=lambda name: allowed[name].loc[fit, "causal_rmse_mean"].mean())
        c, b = ONE_EURO_GRID[best]
        rows.append([fold, ", ".join(members), f"{c:g} Hz, beta {b:g}",
                     f"{allowed[best].loc[fit, 'causal_rmse_mean'].mean():.3f}",
                     f"{allowed[best].loc[fit, 'jitter_deg'].mean():.4f}", f"{limit:.4f}"])
    return markdown(["Fold", "Participants", "Setting chosen", "Error on the fitting participants (deg)",
                     "Its jitter (deg)", "Butterworth's jitter (deg)"], rows)


def reba_tests(root):
    """Wilcoxon signed-rank tests of NLF-3D against RTMPose+LSTM on participant means."""
    from rtcosmik_paper.statistics import paired_difference
    rows = []
    whole, peak = {}, {}
    for arm in (HEADLINE, BASELINE):
        people = pd.read_csv(root / arm / "participants.csv")
        whole[arm] = people[(people.pairing == "causal") & (people.task == "all")
                            & (people.angles == "neutral_own")].set_index("participant")
        chosen = pd.read_csv(root / arm / "representative.csv")
        chosen = chosen[(chosen.selection == "peak") & (chosen.angles == "neutral_own")]
        peak[arm] = (chosen.est_reba - chosen.ref_reba).abs().groupby(chosen.participant).mean()
    for label, a, b in (("MAE over whole trials", whole[HEADLINE].reba_mae, whole[BASELINE].reba_mae),
                        ("Weighted kappa", whole[HEADLINE].risk_kappa, whole[BASELINE].risk_kappa),
                        ("MAE at the peak posture", peak[HEADLINE], peak[BASELINE])):
        a, b = a.align(b, join="inner")
        rows.append([label, f"{a.mean():.2f}", f"{b.mean():.2f}", f"{paired_difference((a - b).to_numpy())['p']:.2g}"])
    return markdown(["Quantity (own neutral posture)", "NLF-3D", "RTMPose+LSTM", "p"], rows)


def reba(root):
    """Posture-only REBA over whole trials (Table S5's REBA columns), its tests, and at the peak posture (Table S7)."""
    rows, peaks = [], []
    for arm, (front_end, cameras) in TABLE1.items():
        folder = root / arm
        if not folder.is_dir():
            continue
        people = pd.read_csv(folder / "participants.csv")
        people = people[(people.pairing == "causal") & (people.task == "all")]
        for angles, g in people.groupby("angles", sort=False):
            rows.append([front_end, cameras, angles, cell(g.reba_mae), cell(g.risk_agree_pct, 1),
                         cell(g.risk_kappa), cell(g.high_under_pct.dropna(), 1)])
        chosen = pd.read_csv(folder / "representative.csv")
        chosen = chosen[(chosen.selection == "peak") & (chosen.angles == "neutral_own")]
        chosen = chosen.assign(error=(chosen.est_reba - chosen.ref_reba).abs(),
                               same=100.0 * (chosen.est_risk == chosen.ref_risk))
        for task, g in list(chosen.groupby("task")) + [("All tasks", chosen)]:
            peaks.append([front_end, cameras, task, len(g), cell(g.ref_reba), cell(g.est_reba),
                          cell(g.error), f"{g.same.mean():.1f}"])
    tests = reba_tests(root)
    return (tests, markdown(["Front end", "Cameras", "Angles", "MAE (points)", "Same risk level (%)",
                             "Weighted kappa", "High-risk frames rated lower (%)"], rows),
            markdown(["Front end", "Cameras", "Task", "Postures", "Reference score",
                      "Estimated score", "MAE (points)", "Same risk level (%)"], peaks))


def confusion(root, run=HEADLINE):
    """Table S6: shares of each reference risk level that the estimate rates at each level (%)."""
    from rtcosmik_paper.reba_posture import RISK_NAMES
    table = pd.read_csv(root / run / "confusion.csv")
    table = table[(table.pairing == "causal") & (table.angles == "neutral_own")]
    rows = []
    for level in RISK_NAMES:
        mine = table[table.reference == level].set_index("estimate")
        if mine.frames.sum():
            rows.append([level] + [f"{mine.share_of_reference_pct[name]:.1f}" for name in RISK_NAMES])
    return markdown(["Reference \\ estimate"] + list(RISK_NAMES), rows)


def hand(root):
    """The hand to end-effector distance (Table S5's distance columns), all robot trials pooled."""
    pooled = pd.read_csv(root / "pooled.csv")
    pooled = pooled[pooled.task == "all"]
    rows = []
    for arm, (front_end, cameras) in TABLE1.items():
        for _, r in pooled[pooled.arm == arm].iterrows():
            rows.append([front_end, cameras, r.hand, r.trials, f"{r.ref_mean_mm:.0f}",
                         f"{r.causal_bias_mm:+.1f}", f"{r.causal_sd_mm:.1f}",
                         f"{r.causal_rmse_mm:.1f}", f"{r.causal_over_p95_mm:.0f}",
                         f"{r.causal_over_p99_mm:.0f}", f"{r.causal_300mm_missed_pct:.2f}",
                         f"{r.causal_300mm_false_alarm_pct:.2f}",
                         f"{r.causal_105mm_missed_pct:.0f}"])
    return markdown(["Front end", "Cameras", "Hand", "Trials", "Reference distance (mm)",
                     "Bias (mm)", "SD (mm)", "RMSE (mm)", "Overstated by, 95th pct. (mm)",
                     "99th pct. (mm)", "Missed at 300 mm (%)", "False alarms at 300 mm (%)",
                     "Missed at 105 mm (%)"], rows)


def document(results, published=(), reba_root=None, hand_root=None):
    """The tables, as markdown; the REBA and distance tables when their folders are given."""
    applications = []
    if reba_root is not None and Path(reba_root).is_dir():
        tests, agreement, peaks = reba(Path(reba_root))
        applications += (["## Posture-only REBA over whole trials", ""] + agreement
                         + ["## Posture-only REBA, NLF-3D against RTMPose+LSTM, four cameras (not corrected)", ""]
                         + tests
                         + ["## Posture-only REBA at the peak posture picked on the estimate "
                            "(own neutral posture)", ""] + peaks
                         + ["## Table S6: risk levels, NLF-3D, four cameras, against the reference "
                            "(own neutral posture, % of each reference level)", ""] + confusion(Path(reba_root)))
    if hand_root is not None and Path(hand_root).is_dir():
        applications += ["## Hand to end effector on the robot tasks, all trials pooled", ""] + hand(Path(hand_root))
    return "\n".join(
        ["# Tables of the paper (COMFI)", "",
         "Mean (SD) over the 18 participants; errors are causal (no time alignment). "
         "Produced by `paper/scripts/tables.py`.", "",
         "## Joint-angle error (deg) and marker error", ""] + accuracy(results)
        + ["## Per degree of freedom, NLF-3D, four cameras (deg)", ""] + per_dof(results)
        + ["## Per task, four cameras (deg)", ""] + per_task(results)
        + ["## Table S1: variants of the proposed setting, NLF-3D, four cameras", ""] + table_s1(results, published)
        + ["## NLF with TensorRT, per view and with tiled detection, against TorchScript (NLF-3D, four cameras)", ""]
        + other_networks(results, published)
        + ["## The One-Euro filter's setting, chosen per fold", ""] + one_euro_choice(results, published)
        + ["## Table S8: Fast SAM 3D Body and NLF-3D, same fusion, filter and IK", ""] + table_s8(results, published)
        + applications)
