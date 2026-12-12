"""Front ends: what turns one frame set into each view's landmarks.

A front end is a callable ``frames -> (Views, timings_ms)``, built for one
calibration and handed to :class:`rtcosmik.pipeline.frame_pipeline.FramePipeline`
(docs/adr/0005): fusion, filter and inverse kinematics read nothing else from
it. :class:`Views` says what it returns, and :func:`check_views` checks it.
Two exist: NLF, the default (:class:`rtcosmik.pipeline.frame_pipeline.NLFFrontEnd`),
and landmarks an offline estimator computed beforehand
(:class:`rtcosmik.front_end.precomputed.PrecomputedFrontEnd`,
``run_pipeline.py --landmarks``). docs/howto/pose-estimator.md shows how to add
another.
"""
from rtcosmik.front_end.views import Views, check_views

__all__ = ["Views", "check_views"]
