"""Multi-view fusion: each view's landmarks, one set of points in the world.

:class:`Fusion` is the interface: built once for the rig, called once per
frame with its :class:`~rtcosmik.front_end.views.Views`, it gives a
:class:`Fused`. :func:`triangulate_points` is the route for pose estimators
that only give 2D keypoints, under the same contract.
"""
from rtcosmik.fusion.fusion import FUSION_RULES, Fused, Fusion, triangulate_points

__all__ = ["FUSION_RULES", "Fused", "Fusion", "triangulate_points"]
