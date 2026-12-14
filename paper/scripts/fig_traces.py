#!/usr/bin/env python3
"""Fig. 5: joint-angle traces of one participant on the six tasks.

Two degrees of freedom per task (``rtcosmik_paper.figure_style.TRACE_DOFS``), the
reference against the three front ends with four cameras, without time alignment, on
the 15 s of each trial where the reference's first degree of freedom varies most. The
participant is the one whose advantage of NLF-3D over RTMPose+LSTM on those degrees of
freedom is closest to the median, summed over the tasks (per-DoF scores of
``scripts/table1.py``, or the published ones). Needs that participant's runs
(``scripts/table1.py``) and reference (``scripts/reference.py``).

    python3 paper/scripts/fig_traces.py [--out output/paper] [--per-dof paper/results/table1]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtcosmik_paper import PAPER, REPO  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rtcosmik_paper import figure_style as fs  # noqa: E402

ARMS = {"nlf": "nlf_0-2-4-6", "mmpose": "mmpose_0-2-4-6", "nlf2d": "nlf2d_0-2-4-6"}
TITLES = {"Lifting": "Lifting", "SideOverhead": "Overhead", "Screwing": "Screwing",
          "Polishing": "Polishing", "RobotPolishing": "Robot polishing", "RobotWelding": "Robot welding"}


def advantages(per_dof):
    """participant -> RTMPose+LSTM error minus NLF-3D error on the traced DoF, summed over tasks (deg)."""
    error = {}
    for key in ("nlf", "mmpose"):
        scores = pd.read_csv(Path(per_dof) / f"{ARMS[key]}_per_dof.csv", dtype={"participant": str})
        traced = scores[[dof in fs.TRACE_DOFS[task] for task, dof in zip(scores.task, scores.dof)]]
        error[key] = traced.groupby("participant").causal_rmse_deg.sum()
    return (error["mmpose"] - error["nlf"]).to_dict()


def series(run_dir, dofs):
    columns = [f"{d}[rad]" for d in dofs]
    frame = pd.read_csv(Path(run_dir) / "joint_angles.csv", usecols=columns)
    return np.degrees(frame[columns].to_numpy(float))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO / "output" / "paper", help="holds runs/ and reference/")
    ap.add_argument("--reference", type=Path, default=None, help="default <out>/reference")
    ap.add_argument("--per-dof", type=Path, default=PAPER / "results" / "table1",
                    help="the per-DoF scores that choose the participant (default the published ones)")
    ap.add_argument("--figure", type=Path, default=None, help="default <out>/figures/fig_traces_grid.pdf")
    args = ap.parse_args()
    plt = fs.setup()
    reference = args.reference or args.out / "reference"
    figure = args.figure or args.out / "figures" / "fig_traces_grid.pdf"
    figure.parent.mkdir(parents=True, exist_ok=True)

    gains = advantages(args.per_dof)
    median = np.median(list(gains.values()))
    participant = min(sorted(gains), key=lambda p: abs(gains[p] - median))
    samples = int(fs.TRACE_WINDOW_S * fs.FS)
    time = np.arange(samples) / fs.FS
    fig, axes = plt.subplots(2, 6, figsize=(fs.TWO_COLUMNS, 62 * fs.MM), sharex=True)
    for column, (task, dofs) in enumerate(fs.TRACE_DOFS.items()):
        data = {"reference": series(reference / participant / task, dofs)}
        data.update({key: series(args.out / "runs" / participant / task / run, dofs) for key, run in ARMS.items()})
        length = min(len(v) for v in data.values())
        starts = range(0, max(1, length - samples), int(fs.FS / 4))
        start = max(starts, key=lambda s: np.nanstd(data["reference"][s:s + samples, 0]))
        for row, dof in enumerate(dofs):
            ax = axes[row, column]
            drawn = []
            for key in ("nlf2d", "mmpose", "nlf", "reference"):
                y = data[key][start:start + samples, row]
                style = {k: v for k, v in fs.STYLE[key].items() if k != "label"}
                ax.plot(time[:len(y)], y, zorder=3 if key == "reference" else 2, **style)
                drawn.append(y)
            low, high = fs.nice_limits(np.concatenate(drawn))
            fs.extreme_ticks(ax, "y", low, high, decimals=0)
            fs.extreme_ticks(ax, "x", 0.0, fs.TRACE_WINDOW_S, decimals=0, labels=(row == 1))
            ax.set_title(fs.dof_label(dof, lines=1) if row else f"{TITLES[task]}\n{fs.dof_label(dof, lines=1)}",
                         fontsize=5.5, pad=2)
        axes[1, column].set_xlabel("Time (s)")
    fig.subplots_adjust(left=0.035, right=0.995, bottom=0.13, top=0.80, hspace=0.32, wspace=0.50)
    fs.legend_above(fig, ["reference", "nlf", "mmpose", "nlf2d"], 0.90)
    fig.savefig(figure, metadata={"CreationDate": None})
    fig.savefig(figure.with_suffix(".png"))
    print(f"participant {participant}, advantage {gains[participant]:.1f} deg (median {median:.1f}); "
          f"written to {figure}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
