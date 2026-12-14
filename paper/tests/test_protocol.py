"""The protocol hooks of Table S1 change the toolbox only inside their run."""
import numpy as np


def test_unfiltered_passes_the_landmarks_through_and_puts_the_filter_back():
    from rtcosmik.pipeline import frame_pipeline
    from rtcosmik_paper.protocol import PassThrough, unfiltered
    original = frame_pipeline.MarkerFilter
    with unfiltered():
        assert frame_pipeline.MarkerFilter is PassThrough
        points = np.arange(12.0).reshape(4, 3)
        np.testing.assert_array_equal(frame_pipeline.MarkerFilter(4, None)(points), points)
    assert frame_pipeline.MarkerFilter is original


def test_first_fit_with_fits_with_the_given_weights_then_tracks_with_the_settings():
    from types import SimpleNamespace
    from rtcosmik.pipeline.solver import HumanSolver
    from rtcosmik_paper.protocol import PROPOSED_WEIGHTS, first_fit_with
    original, seen = HumanSolver.calibrate, []
    HumanSolver.calibrate = lambda self, mks: seen.append(list(self.settings.cost_weights))
    try:
        solver = HumanSolver.__new__(HumanSolver)
        solver.settings = SimpleNamespace(cost_weights=[1, 1e-2, 1e-5])
        with first_fit_with():
            solver.calibrate({})
        assert seen == [PROPOSED_WEIGHTS] and solver.settings.cost_weights == [1, 1e-2, 1e-5]
    finally:
        HumanSolver.calibrate = original
