"""Two of Table S1's variants need the toolbox to do what it has no setting for; this is how they ran.

- **No filter** (``mhe_N7_nofilter``): the fused landmarks go to the inverse
  kinematics unfiltered. The toolbox always filters; :func:`unfiltered` replaces its
  filter by a pass-through for the run.
- **Another state weight w_x** (``std_N7_ws1e-4_fc``, ``std_N7_ws1e-2_fc``): every
  variant of Table S1 starts from the same fit of the first frame, so that only the
  tracking differs. The toolbox fits the first frame with the weights it tracks
  with; :func:`first_fit_with` makes the fit use the proposed weights, and the
  tracking the variant's.

Both are context managers: what they change is put back when the run ends.
"""
from contextlib import contextmanager

import numpy as np

#: The proposed weights of the moving-horizon problem: markers, state, control.
PROPOSED_WEIGHTS = [1, 1e-3, 1e-5]


class PassThrough:
    """A filter that returns the landmarks as they come."""

    def __init__(self, marker_count, settings):
        self.marker_count = marker_count

    def __call__(self, frame):
        return np.asarray(frame)


@contextmanager
def unfiltered():
    """The toolbox's pipeline, with its filter replaced by :class:`PassThrough`."""
    from rtcosmik.pipeline import frame_pipeline
    original = frame_pipeline.MarkerFilter
    frame_pipeline.MarkerFilter = PassThrough
    try:
        yield
    finally:
        frame_pipeline.MarkerFilter = original


@contextmanager
def first_fit_with(weights=PROPOSED_WEIGHTS):
    """The toolbox's solver, fitting the first frame with ``weights`` and tracking with the settings'."""
    from rtcosmik.pipeline.solver import HumanSolver
    original = HumanSolver.calibrate

    def calibrate(self, mks_dict):
        tracking = self.settings.cost_weights
        self.settings.cost_weights = list(weights)
        try:
            return original(self, mks_dict)
        finally:
            self.settings.cost_weights = tracking

    HumanSolver.calibrate = calibrate
    try:
        yield
    finally:
        HumanSolver.calibrate = original


#: The variants that run under a protocol hook.
HOOKS = {"mhe_N7_nofilter": unfiltered, "std_N7_ws1e-4_fc": first_fit_with,
         "std_N7_ws1e-2_fc": first_fit_with}


@contextmanager
def protocol(name):
    """The hook of variant ``name``, if it has one."""
    hook = HOOKS.get(name)
    if hook is None:
        yield
    else:
        with hook():
            yield
