"""Camera calibration: the rig's (:class:`Calibration`, loaded with
:meth:`Calibration.load`), and the tools that make one: checkerboard, wand,
and a person walking in the scene."""
from rtcosmik.calibration.rig import Calibration

__all__ = ["Calibration"]
