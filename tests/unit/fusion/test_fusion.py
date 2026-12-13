"""Multi-view fusion through its interface: Fusion and triangulate_points.

What may be fused (ADR-0007), how (ADR-0004), in the world frame, and what is
missing. The fusion rules were ported from tii-resubmission 9df6d09 and
0cb34a4, without the weighted median, with inverse variance as the default.
"""
import numpy as np
import pytest

from rtcosmik.front_end import Views
from rtcosmik.fusion import FUSION_RULES, Fusion, triangulate_points
from rtcosmik.pipeline.frame_pipeline import Calibration

IDENTITY = np.hstack([np.eye(3), np.zeros((3, 1))])
QUARTER = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def _rig(projections, world_R=np.eye(3), world_T=np.zeros(3), intrinsics=None):
    return Calibration(intrinsics=intrinsics, projections=np.asarray(projections),
                       world_R=world_R, world_T=world_T)


def _fuse(views, projections, rule="invvar", offline=()):
    landmarks = len(next(p for p in views.poses3d if p is not None))
    return Fusion(_rig(projections), landmarks, rule)(views, offline)


# ---- The fusion rules ----

def _two_views():
    poses = [np.array([[0.0, 0.0, 2.0]]), np.array([[0.3, 0.0, 2.0]])]
    sigma = np.array([[1.0], [3.0]])
    return Views([None, None], poses, sigma, [0, 1]), [IDENTITY, IDENTITY]


def test_views_are_fused_by_inverse_variance_by_default():
    views, projections = _two_views()
    np.testing.assert_allclose(Fusion(_rig(projections), 1)(views).points, [[0.03, 0.0, 2.0]])


def test_mean_fusion_ignores_the_uncertainties():
    np.testing.assert_allclose(_fuse(*_two_views(), rule="mean").points, [[0.15, 0.0, 2.0]])


@pytest.mark.parametrize("rule", ["mode", "wmedian", "", None])
def test_an_unknown_fusion_rule_is_refused(rule):
    with pytest.raises(ValueError, match="fusion rule"):
        Fusion(_rig([IDENTITY]), 1, rule)


def test_the_rules_and_the_default():
    from rtcosmik.config_loader import settings
    assert FUSION_RULES == ("invvar", "mean", "median") and settings.fusion == "invvar"


def _four_views(x_offsets, sigma=None):
    """One landmark at (0.2, -0.1, 2.5) m in the reference frame; view i reads it
    ``x_offsets[i]`` metres off along x. Views 1-3 are rotated and translated."""
    truth = np.array([0.2, -0.1, 2.5])
    rotations = [np.eye(3), QUARTER, QUARTER @ QUARTER, QUARTER.T]
    translations = [np.zeros(3), np.array([0.5, 0.0, 0.1]), np.array([0.0, 1.0, 0.0]),
                    np.array([-0.3, 0.2, 0.4])]
    poses, projections = [], []
    for offset, R, T in zip(x_offsets, rotations, translations):
        poses.append(None if offset is None else (R @ (truth + [offset, 0.0, 0.0]) + T)[None, :])
        projections.append(np.hstack([R, T[:, None]]))
    valid = [i for i, p in enumerate(poses) if p is not None]
    sigma = None if sigma is None else np.asarray(sigma, float)[:, None]
    return Views([None] * 4, poses, sigma, valid), projections, truth


def test_the_median_resists_an_outlier_view():
    # sigma is not read: the outlier view claims to be the most certain
    views, projections, truth = _four_views([-0.002, 0.0, 0.003, 0.5], sigma=[0.03, 0.03, 0.03, 0.01])
    # midway between the two middle readings, 0 and 3 mm
    np.testing.assert_allclose(_fuse(views, projections, "median").points,
                               [truth + [0.0015, 0.0, 0.0]], atol=1e-12)
    # the mean carries a quarter of the 0.5 m outlier
    assert abs(_fuse(views, projections, "mean").points[0, 0] - truth[0]) > 0.12


def test_the_median_ignores_missing_views():
    # view 1 saw nobody; three readings left: the middle one
    views, projections, truth = _four_views([-0.002, None, 0.003, 0.5], sigma=[0.03] * 4)
    fused = _fuse(views, projections, "median")
    np.testing.assert_allclose(fused.points, [truth + [0.003, 0.0, 0.0]], atol=1e-12)
    assert fused.views == (0, 2, 3)


def _fusion_error_mm(rule, noise_sd, reported_sd, frames=4000, landmarks=5):
    """RMS error per axis (mm) of a rule on Gaussian views of known noise."""
    rng = np.random.default_rng(10)
    truth = rng.uniform(-1.0, 1.0, (landmarks, 3)) + [0.0, 0.0, 3.0]
    sigma = np.repeat(np.asarray(reported_sd, float)[:, None], landmarks, axis=1)
    fusion = Fusion(_rig([IDENTITY] * 4), landmarks, rule)
    squared = []
    for _ in range(frames):
        poses = [truth + rng.normal(0.0, sd, truth.shape) for sd in noise_sd]
        squared.append((fusion(Views([None] * 4, poses, sigma, [0, 1, 2, 3])).points - truth) ** 2)
    return 1000.0 * np.sqrt(np.mean(squared))


def test_inverse_variance_beats_the_mean_when_sigma_is_truthful():
    noise = reported = [0.010, 0.010, 0.040, 0.040]
    # closed form: mean sqrt(2*10^2 + 2*40^2)/4 = 14.58 mm; inverse variance
    # 1/sqrt(2/10^2 + 2/40^2) = 6.86 mm
    assert _fusion_error_mm("mean", noise, reported) == pytest.approx(14.58, rel=0.03)
    assert _fusion_error_mm("invvar", noise, reported) == pytest.approx(6.86, rel=0.03)


def test_inverse_variance_does_not_beat_the_mean_when_sigma_is_uninformative():
    noise, reported = [0.020] * 4, [0.010, 0.010, 0.040, 0.040]
    # closed form: mean 20/sqrt(4) = 10 mm; weights 16, 16, 1, 1 over 34 give
    # 20*sqrt(2*16^2 + 2)/34 = 13.34 mm
    assert _fusion_error_mm("mean", noise, reported) == pytest.approx(10.0, rel=0.03)
    assert _fusion_error_mm("invvar", noise, reported) == pytest.approx(13.34, rel=0.03)


# ---- Missing, never a number (ADR-0007) ----

def _views_losing(landmark, in_views):
    """Three landmarks seen by two views; ``landmark`` is NaN in the views listed."""
    pose = np.array([[0.0, 0.0, 2.0], [0.1, 0.2, 2.1], [0.3, -0.1, 1.9]])
    poses = [pose.copy(), pose + 0.02]
    for view in in_views:
        poses[view][landmark] = np.nan
    sigma = np.array([[1.0, 2.0, 1.5], [3.0, 1.0, 2.5]])
    return Views([None, None], poses, sigma, [0, 1]), [IDENTITY, IDENTITY]


@pytest.mark.parametrize("rule", FUSION_RULES)
def test_a_landmark_no_view_saw_is_missing_not_zero(rule):
    complete = _fuse(*_views_losing(1, []), rule=rule)
    fused = _fuse(*_views_losing(1, [0, 1]), rule=rule)
    assert np.isnan(fused.points[1]).all() and fused.missing.tolist() == [False, True, False]
    np.testing.assert_array_equal(fused.points[[0, 2]], complete.points[[0, 2]])
    assert not complete.missing.any()


@pytest.mark.parametrize("rule", FUSION_RULES)
def test_a_landmark_one_view_lost_comes_from_the_others(rule):
    views, projections = _views_losing(1, [0])
    np.testing.assert_allclose(_fuse(views, projections, rule).points[1], views.poses3d[1][1],
                               rtol=0, atol=1e-12)


def test_nobody_seen_is_every_landmark_missing():
    nobody = Fusion(_rig([IDENTITY] * 2), 3)(Views([None, None], [None, None], None, []))
    assert nobody.points.shape == (3, 3) and np.isnan(nobody.points).all()
    assert nobody.missing.all() and nobody.views == () and nobody.held == ()


def test_views_giving_another_number_of_landmarks_are_refused():
    views, projections = _two_views()
    with pytest.raises(ValueError, match="landmarks"):
        Fusion(_rig(projections), 2)(views)


# ---- Which views are fused ----

def _three_seen(held=()):
    pose = np.array([[0.0, 0.0, 2.0], [0.1, 0.2, 2.1]])
    poses = [pose, pose + 0.01, pose + 0.02]
    return Views([None] * 3, poses, None, [0, 1, 2], held), [IDENTITY] * 3


def test_a_held_view_next_to_a_fresh_one_is_fused_and_reported():
    views, projections = _three_seen(held=(1,))
    fused = _fuse(views, projections, "mean")
    assert fused.views == (0, 1, 2) and fused.held == (1,)
    np.testing.assert_allclose(fused.points, views.poses3d[1])


def test_a_frame_whose_every_view_is_held_fuses_nothing():
    views, projections = _three_seen(held=(0, 1, 2))
    fused = _fuse(views, projections)
    assert fused.views == () and fused.held == (0, 1, 2) and np.isnan(fused.points).all()


def test_an_offline_camera_is_never_fused_nor_reported_held():
    views, projections = _three_seen(held=(2,))
    fused = _fuse(views, projections, "mean", offline=(2,))
    assert fused.views == (0, 1) and fused.held == ()
    np.testing.assert_allclose(fused.points, views.poses3d[0] + 0.005)


def test_held_views_left_alone_once_the_offline_ones_are_out_count_as_all_held():
    views, projections = _three_seen(held=(1,))
    fused = _fuse(views, projections, offline=(0, 2))
    assert fused.views == () and fused.held == (1,)


# ---- The world frame ----

def test_the_points_come_in_the_world_frame():
    views, projections = _two_views()
    world_R, world_T = QUARTER, np.array([1.0, -2.0, 0.5])
    world = Fusion(_rig(projections, world_R, world_T), 1)(views).points
    reference = Fusion(_rig(projections), 1)(views).points
    # The same sums as world_R @ point + world_T, point by point, to the bit.
    np.testing.assert_array_equal(world, [np.dot(world_R, point) + world_T for point in reference])


# ---- 2D keypoints: triangulate_points, under the same contract ----

K = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]])


def _keypoint_rig(cameras=3):
    projections = [np.hstack([np.eye(3), [[0.25 * i], [0.0], [0.0]]]) for i in range(cameras)]
    return _rig(projections, QUARTER, np.array([0.3, 0.0, 1.0]), intrinsics=[K] * cameras)


def _seen_from(calibration, points):
    keypoints = []
    for P in calibration.projections:
        uvw = (K @ P @ np.hstack([points, np.ones((len(points), 1))]).T).T
        keypoints.append(uvw[:, :2] / uvw[:, 2:])
    return keypoints


TRUTH = np.array([[0.10, -0.05, 3.50], [0.25, 0.12, 4.20], [-0.30, 0.18, 5.00], [0.05, -0.25, 2.80]])


def test_keypoints_are_triangulated_into_the_world_frame():
    rig = _keypoint_rig()
    fused = triangulate_points(_seen_from(rig, TRUTH), rig, [np.zeros(5)] * 3, len(TRUTH))
    np.testing.assert_allclose(fused.points, TRUTH @ QUARTER.T + [0.3, 0.0, 1.0], atol=1e-9)
    assert fused.views == (0, 1, 2) and not fused.missing.any() and fused.held == ()


def test_a_landmark_one_camera_saw_is_missing_not_a_point_on_its_ray():
    rig = _keypoint_rig(2)
    keypoints = _seen_from(rig, TRUTH)
    keypoints[1][2] = np.nan
    fused = triangulate_points(keypoints, rig, [np.zeros(5)] * 2, len(TRUTH))
    assert fused.missing.tolist() == [False, False, True, False] and np.isnan(fused.points[2]).all()
    alone = triangulate_points([keypoints[0], None], rig, [np.zeros(5)] * 2, len(TRUTH))
    assert alone.missing.all() and np.isnan(alone.points).all() and alone.views == ()


def test_nobody_seen_in_2d_is_every_landmark_missing():
    nobody = triangulate_points([None, None, None], _keypoint_rig(), [np.zeros(5)] * 3, 4)
    assert nobody.points.shape == (4, 3) and nobody.missing.all() and nobody.views == ()


def test_keypoints_of_another_number_of_landmarks_are_refused():
    rig = _keypoint_rig(2)
    with pytest.raises(ValueError, match="landmarks"):
        triangulate_points(_seen_from(rig, TRUTH), rig, [np.zeros(5)] * 2, 3)
