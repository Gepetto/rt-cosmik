"""The paper's evaluation on top of RT-COSMIK: what the published numbers need and the toolbox does not.

Paper-only: COMFI's layout and participant folds, the motion-capture reference, the
scoring, and one switch back to the formula the published numbers used for the
thoracic joint (:mod:`rtcosmik_paper.thorax`). Fusion, filter, calibration and
inverse kinematics are the toolbox's own, from ``src/rtcosmik``, unchanged.
"""
from pathlib import Path

#: The repository's root, and this folder.
REPO = Path(__file__).resolve().parents[2]
PAPER = REPO / "paper"
