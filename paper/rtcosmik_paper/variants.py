"""Table S1's variants of the proposed setting (NLF-3D, four cameras), as changes to the paper's settings.

Each variant replays the same recorded views as the proposed setting (``nlf_0-2-4-6``)
with one thing changed: the inverse kinematics (per frame, or another horizon), the
filter (none, Butterworth, or the One-Euro filter's other settings), a weight of the
moving-horizon problem, or the fusion rule. Three run under a protocol hook
(:mod:`rtcosmik_paper.protocol`). N = 1 is not among them: the toolbox's solver needs
at least two nodes, so its published scores stand. The names are those of the published
per-trial scores (``paper/results/tableS1``).
"""
from collections import OrderedDict
from types import SimpleNamespace

#: The proposed setting: the paper's (rtcosmik_paper/settings/comfi.py), unchanged.
PROPOSED = "mhe_N7_1e_c2_b15"

VARIANTS = OrderedDict([(PROPOSED, {})])
#: Per-frame inverse kinematics. The toolbox's starts from the same first-frame fit as the
#: moving horizon: the published "sbs_fc" (the published "sbs_1e" fitted its own first frame,
#: which the toolbox no longer does; the statistics read it from the published scores).
VARIANTS["sbs_fc"] = {"ik_type": "sbs"}
#: Other horizons.
VARIANTS.update((f"mhe_N{n}_1e", {"N": n}) for n in (3, 5, 10, 15, 20))
#: Butterworth low-pass filters: order and cutoff (Hz), instead of the One-Euro filter.
VARIANTS.update((f"mhe_N7_o{order}c{cutoff}", {"filter_type": "lowpass", "order": order,
                                                "cutoff_freq": float(cutoff)})
                for order, cutoff in ((4, 5), (2, 6), (2, 8), (2, 10), (4, 8), (4, 10), (4, 4), (4, 3)))
#: Weights of the moving-horizon problem: markers, state, control.
VARIANTS.update({"mhe_N7_1e_ws1e-4": {"cost_weights": [1, 1e-4, 1e-5]},
                 "mhe_N7_1e_ws1e-2": {"cost_weights": [1, 1e-2, 1e-5]},
                 "mhe_N7_1e_wu1e-6": {"cost_weights": [1, 1e-3, 1e-6]},
                 "mhe_N7_1e_wu1e-4": {"cost_weights": [1, 1e-3, 1e-4]}})
#: Run under a protocol hook (rtcosmik_paper.protocol): no filter; another state weight,
#: tracked from the first frame fitted with the proposed weights.
VARIANTS.update({"mhe_N7_nofilter": {},
                 "std_N7_ws1e-4_fc": {"cost_weights": [1, 1e-4, 1e-5]},
                 "std_N7_ws1e-2_fc": {"cost_weights": [1, 1e-2, 1e-5]}})
#: Fusion of the views weighted by NLF's uncertainty, instead of equal weights.
VARIANTS["fusion_invvar"] = {"fusion": "invvar"}
#: The One-Euro filter's grid: name -> (cutoff at rest in Hz, beta); (2, 15) is the proposed setting.
ONE_EURO_GRID = OrderedDict((f"mhe_N7_1e_c{c:g}_b{b:g}", (float(c), float(b)))
                            for c in (0.5, 1, 2, 3, 5) for b in (0.5, 2, 5, 15))
VARIANTS.update((name, {"one_euro_min_cutoff": c, "one_euro_beta": b})
                for name, (c, b) in ONE_EURO_GRID.items() if name != PROPOSED)


def settings_of(settings, name):
    """The paper's settings with variant ``name``'s changes."""
    return SimpleNamespace(**{**vars(settings), **VARIANTS[name]})
