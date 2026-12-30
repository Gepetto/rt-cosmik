"""The person's surface is put at their landmarks' distance.

NLF finds how far a person is from the points it is asked for: a person half out of
the image came 8 cm nearer by their surface than by their landmarks, and their
collision capsules stood in front of them. The landmarks are asked with the surface,
and the whole moved onto the frame's. No model is loaded here.
"""
from types import SimpleNamespace

import torch

from rtcosmik.front_end.nlf.estimator import NLFEstimator

SURFACE, LANDMARKS = 50, 7
NEARER = torch.tensor([20.0, 0.0, -85.0])      # mm


def _estimator(landmarks, asked):
    """An estimator whose last frame gave ``landmarks``, and whose surface model
    gives ``asked``, each a list of (N, points, 3), one per view."""
    estimator = NLFEstimator.__new__(NLFEstimator)
    estimator.surface_indices, estimator.Kt, estimator._surface_weights = list(range(SURFACE)), None, None
    estimator._surface_model = SimpleNamespace(estimate_poses_batched=lambda *a, **k: {
        "poses3d": asked, "poses2d": [x[..., :2] for x in asked], "uncertainties": [x[..., 0] for x in asked]})
    estimator._last_out = {"poses3d": landmarks}
    return estimator


def test_the_surface_is_at_the_landmarks_distance_view_by_view():
    torch.manual_seed(0)
    body = [torch.randn(1, SURFACE + LANDMARKS, 3) * 300 + torch.tensor([0.0, 0.0, 2000.0]) for _ in range(2)]
    landmarks = [x[:, SURFACE:].clone() for x in body]
    landmarks[0][0, 0] += 400.0                 # one it sees elsewhere this time
    nobody = torch.zeros(0, SURFACE + LANDMARKS, 3)
    out = _estimator([*landmarks, nobody[:, SURFACE:]],
                     [body[0] + NEARER, body[1] - NEARER, nobody])._surface_out(None, None)

    assert [tuple(x.shape) for x in out["poses3d"]] == [(1, SURFACE, 3), (1, SURFACE, 3), (0, SURFACE, 3)]
    for view in range(2):
        torch.testing.assert_close(out["poses3d"][view], body[view][:, :SURFACE], atol=1e-2, rtol=0)
    assert [tuple(x.shape) for x in out["poses2d"]] == [(1, SURFACE, 2), (1, SURFACE, 2), (0, SURFACE, 2)]
    assert [tuple(x.shape) for x in out["uncertainties"]] == [(1, SURFACE), (1, SURFACE), (0, SURFACE)]
