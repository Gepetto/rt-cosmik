"""The figures' house style: one horizontal and one vertical axis per panel, no frame or grid.

Every axis names its quantity and unit; ticks only at the two extreme values, with the
same decimals; a legend on one line above the panels, no frame; the reference a thick
black line, the front ends in fixed colours and line styles, so they stay apart in
grayscale and for colour-blind readers. Widths: 181 mm for two columns; fonts 8 pt
(Liberation Sans, the metric twin of Arial).
"""
import numpy as np

MM = 1 / 25.4
TWO_COLUMNS = 181 * MM
FS = 40.0
TRACE_WINDOW_S = 15.0     # seconds of a trial shown in the trace figure

#: Colour and line of each front end, the same in every figure and rendering.
#: Colours from Paul Tol's and Okabe-Ito's colour-blind-safe sets, chosen so
#: that every pair stays >= 14 apart (OKLab x 100) for normal vision and under
#: protan, deutan and tritan simulation; the line style is the second cue, and
#: the proposed pipeline is the only mid-dark colour, so it also stands out in
#: grayscale.
STYLE = {
    "reference": dict(color="#000000", lw=1.6, ls="-", label="Reference"),
    "nlf": dict(color="#117733", lw=1.0, ls="-", label="NLF-3D"),
    "mmpose": dict(color="#E69F00", lw=1.0, ls=(0, (4, 1.5)), label="RTMPose+LSTM"),
    "nlf2d": dict(color="#56B4E9", lw=1.0, ls=(0, (5, 1.5, 1, 1.5)), label="NLF-2D"),
    "fastsam": dict(color="#B0579A", lw=1.0, ls=(0, (1, 1.2)), label="FastSAM-3D"),
}

#: The two DoFs traced for each task, a sagittal one on top and a non-sagittal
#: one below. The figures illustrate the result of the tables -- NLF-3D more
#: accurate than RTMPose+LSTM -- so each DoF is one on which NLF-3D has the lower
#: RMSE, averaged over the task, for most participants (per_dof, 4 cameras;
#: the share is in the comment), varied across tasks. They are illustrations,
#: not a random sample: the per-DoF figure gives the complete picture.
TRACE_DOFS = {
    "Lifting": ("Left_Knee_Flexion_Extension",                       # 94 %
                "Left_Hip_Internal_External_Rotation"),              # 100 %
    "SideOverhead": ("Left_Shoulder_Flexion_Extension",              # 94 %
                     "Left_Shoulder_Internal_External_Rotation"),    # 89 %
    "Screwing": ("Lumbar_Flexion_Extension",                         # 94 %
                 "Right_Shoulder_Abduction_Adduction"),              # 89 %
    "Polishing": ("Right_Hip_Flexion_Extension",                     # 100 %
                  "Lumbar_Lateral_Bending"),                         # 94 %
    "RobotPolishing": ("Right_Shoulder_Flexion_Extension",           # 78 %
                       "Left_Hip_Internal_External_Rotation"),       # 89 %
    "RobotWelding": ("Left_Ankle_Plantarflexion_Dorsiflexion",       # 94 %
                     "Cervical_Internal_External_Rotation"),         # 89 %
}
DOF_LABELS = {"Knee_Flexion_Extension": ("knee", "flex./ext."),
              "Ankle_Plantarflexion_Dorsiflexion": ("ankle", "plant./dorsiflex."),
              "Lumbar_Lateral_Bending": ("lumbar", "lat. bending"),
              "Cervical_Internal_External_Rotation": ("cervical", "rotation"),
              "Hip_Flexion_Extension": ("hip", "flex./ext."),
              "Hip_Internal_External_Rotation": ("hip", "int./ext. rot."),
              "Lumbar_Flexion_Extension": ("lumbar", "flex./ext."),
              "Cervical_Flexion_Extension": ("cervical", "flex./ext."),
              "Cervical_Lateral_Bending": ("cervical", "lat. bending"),
              "Shoulder_Flexion_Extension": ("shoulder", "flex./ext."),
              "Shoulder_Abduction_Adduction": ("shoulder", "abd./add."),
              "Shoulder_Internal_External_Rotation": ("shoulder", "int./ext. rot."),
              "Elbow_Flexion_Extension": ("elbow", "flex./ext."),
              "Elbow_Pronation_Supination": ("elbow", "pron./sup.")}


def dof_label(dof, lines=1):
    """'R. knee flex./ext. (°)' (midline joints carry no side), or on two lines:
    joint, then motion and unit."""
    side, rest = dof.split("_", 1)
    if side in ("Right", "Left"):
        joint, motion = DOF_LABELS[rest]
        joint = f"{side[0]}. {joint}"
    else:
        joint, motion = DOF_LABELS[dof]
        joint = joint.capitalize()
    return joint + ("\n" if lines == 2 else " ") + f"{motion} (\u00b0)"

def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for path in font_manager.findSystemFonts():      # matplotlib's cache may predate them
        if "Liberation" in path:
            font_manager.fontManager.addfont(path)
    plt.rcParams.update({
        "font.family": "Liberation Sans", "font.size": 8, "axes.labelsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.labelpad": 2,
        "savefig.dpi": 200, "figure.dpi": 100,
    })
    return plt


def nice_limits(values, step=None):
    """Axis limits rounded outwards to a step that suits the range."""
    lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    if step is None:
        span = max(hi - lo, 1e-9)
        step = next(s for s in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if span / s <= 12)
    return step * np.floor(lo / step), step * np.ceil(hi / step)


def extreme_ticks(ax, axis, lo, hi, decimals=1, labels=True):
    """Limits and ticks at the two extremes only, with the same decimals."""
    ticks = [lo, hi]
    text = [f"{v:.{decimals}f}" for v in ticks] if labels else ["", ""]
    if axis == "x":
        ax.set_xlim(lo, hi)
        ax.set_xticks(ticks)
        ax.set_xticklabels(text)
    else:
        ax.set_ylim(lo, hi)
        ax.set_yticks(ticks)
        ax.set_yticklabels(text)


def legend_above(fig, keys, axes_top):
    """A horizontal legend above the panels, no frame: one line when it fits the
    figure's width, otherwise two."""
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], **{k: v for k, v in STYLE[key].items() if k != "label"}) for key in keys]
    labels = [STYLE[k]["label"] for k in keys]
    options = dict(loc="lower center", bbox_to_anchor=(0.5, axes_top), frameon=False,
                   handlelength=1.8, handletextpad=0.4, columnspacing=1.0, borderaxespad=0.0)
    legend = fig.legend(handles, labels, ncol=len(keys), **options)
    fig.canvas.draw()
    if legend.get_window_extent().width > fig.bbox.width:
        legend.remove()
        # matplotlib fills a legend column by column; reorder so it reads by rows.
        ncol = (len(keys) + 1) // 2
        order = [i for c in range(ncol) for i in (c, c + ncol) if i < len(keys)]
        legend = fig.legend([handles[i] for i in order], [labels[i] for i in order], ncol=ncol, **options)
    return legend
