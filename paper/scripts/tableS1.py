#!/usr/bin/env python3
"""Table S1's variants of the proposed setting (NLF-3D, four cameras), on COMFI's 108 trials, scored.

Each variant replays the recorded NLF views with one thing changed
(rtcosmik_paper.variants): per-frame inverse kinematics, another horizon N, a
Butterworth filter, another One-Euro setting, a weight of the moving-horizon
problem, or inverse-variance fusion. The proposed setting itself is Table I's
``nlf_0-2-4-6`` (``scripts/table1.py``). Needs the reference (``scripts/reference.py``).
CPU only: about 3 minutes per variant on 8 cores, plus a minute to build the solver
of each horizon.

    python3 paper/scripts/tableS1.py --dataset /path/to/COMFI --views /path/to/views [--arms mhe_N3_1e ...]

Writes like ``table1.py``; ``--compare [FOLDER]`` sets the scores beside the
published ones (``paper/results/tableS1``). ``tables.py`` then writes Table S1 and
its statistics.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import table1  # noqa: E402
from rtcosmik_paper import PAPER  # noqa: E402
from rtcosmik_paper.variants import PROPOSED, VARIANTS  # noqa: E402

if __name__ == "__main__":
    sys.exit(table1.main(default_arms=[name for name in VARIANTS if name != PROPOSED],
                         published=PAPER / "results" / "tableS1", description=__doc__))
