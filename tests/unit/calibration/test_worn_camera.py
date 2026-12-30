"""The pose of a camera a person wears, from the wand's marker lying in the scene."""
import cv2
import numpy as np
import pytest

from rtcosmik.calibration import Calibration
from rtcosmik.calibration.world_frame import marker_points
from rtcosmik.calibration.worn_camera import WornCamera, place_marker

K = np.array([[700.0, 0.0, 640.0], [0.0, 700.0, 360.0], [0.0, 0.0, 1.0]])
DISTORTION = np.array([0.05, -0.08, 0.001, -0.001, 0.02])
#: The marker as it lies: turned on a table 0.8 m high, a little tilted. Marker to world.
MARKER_R = cv2.Rodrigues(np.array([0.05, -0.03, 0.7]))[0]
MARKER_T = np.array([0.4, -0.3, 0.8])
#: Two cameras 2.7 m from it, 18 degrees apart, as in the lab.
FIXED = [np.array([0.4 + 2.2 * np.sin(a), -0.3 - 2.2 * np.cos(a), 2.3]) for a in np.radians([-9, 9])]


def looking(eye, at):
    """The (3, 4) world-to-camera pose of a camera at ``eye`` looking ``at``, upright."""
    z = (at - eye) / np.linalg.norm(at - eye)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z])
    return np.c_[R, -R @ eye]


def seen(pose, noise=0.0, rng=None, distortion=DISTORTION):
    """The marker's corners (px) in a camera at this pose."""
    world = marker_points() @ MARKER_R.T + MARKER_T
    corners = cv2.projectPoints(world, cv2.Rodrigues(pose[:, :3])[0], pose[:, 3], K, distortion)[0]
    return corners.reshape(4, 2) + (rng.normal(size=(4, 2)) * noise if noise else 0.0)


def off(pose, true):
    """How far a pose is from the true one: (degrees, metres)."""
    turn = np.linalg.norm(cv2.Rodrigues(pose[:, :3] @ true[:, :3].T)[0])
    centre = lambda p: -p[:, :3].T @ p[:, 3]
    return np.degrees(turn), np.linalg.norm(centre(pose) - centre(true))


@pytest.fixture
def rig():
    """The two fixed cameras; the reference camera's frame is not the world's."""
    poses = [np.r_[looking(eye, MARKER_T), [[0, 0, 0, 1]]] for eye in FIXED]
    to_world = np.linalg.inv(poses[0])
    return Calibration(intrinsics=[K, K], projections=np.array([(p @ to_world)[:3] for p in poses]),
                       world_R=to_world[:3, :3], world_T=to_world[:3, 3], distortions=[DISTORTION] * 2)


@pytest.fixture
def marker(rig):
    return place_marker([seen(looking(eye, MARKER_T)) for eye in FIXED], rig)


def test_the_fixed_cameras_place_the_marker(marker):
    np.testing.assert_allclose(marker.R, MARKER_R, atol=1e-5)
    np.testing.assert_allclose(marker.t, MARKER_T, atol=1e-5)
    assert marker.error_px < 1e-3


def test_a_fixed_camera_that_does_not_see_the_marker_is_left_out(rig):
    one = place_marker([None, seen(looking(FIXED[1], MARKER_T))], rig)
    np.testing.assert_allclose(one.t, MARKER_T, atol=1e-4)
    assert place_marker([None, None], rig) is None


def test_the_worn_camera_is_found_where_it_is(marker):
    rng, camera = np.random.default_rng(0), WornCamera(K, DISTORTION, fs=40)
    errors = []
    for _ in range(100):
        eye = MARKER_T + [rng.uniform(-0.4, 0.4), rng.uniform(-0.7, -0.4), rng.uniform(0.4, 0.8)]
        true = looking(eye, MARKER_T + np.r_[rng.uniform(-0.15, 0.15, 2), 0.0])
        errors.append(off(WornCamera(K, DISTORTION, fs=40).pose(seen(true), marker), true))
        found = camera.pose(seen(true, 0.3, rng), marker)
        if found is not None:
            errors[-1] += off(found, true)
    exact, noisy = np.array([e[:2] for e in errors]), np.array([e[2:] for e in errors if len(e) == 4])
    assert (exact < [0.01, 1e-4]).all()
    assert len(noisy) > 90 and (np.median(noisy, axis=0) < [0.6, 0.01]).all()


def test_no_marker_no_pose(marker):
    assert WornCamera(K, None, fs=40).pose(None, marker) is None
    assert WornCamera(K, None, fs=40).pose(seen(looking(FIXED[0], MARKER_T)), None) is None


#: A camera from which the marker is small enough for its two tilts to look the same.
FAR = looking(MARKER_T + [0.3, -3.5, 2.5], MARKER_T)


def test_a_marker_of_two_likely_tilts_gives_a_pose_only_just_after_a_sure_one(marker):
    rng = np.random.default_rng(1)
    near, small = seen(looking(MARKER_T + [0.05, -0.55, 0.4], MARKER_T)), seen(FAR, 0.4, rng)
    assert WornCamera(K, DISTORTION, fs=40).pose(small, marker) is None
    # On its way there, seen all along: the tilt nearer to the last one.
    camera, found = WornCamera(K, DISTORTION, fs=40), None
    for share in np.linspace(0, 1, 120):
        true = looking(MARKER_T + (1 - share) * np.array([0.05, -0.55, 0.4])
                       + share * np.array([0.3, -3.5, 2.5]), MARKER_T)
        found = camera.pose(seen(true, 0.4, rng), marker)
        assert found is not None and off(found, true)[0] < 15
    # Hidden for a second, the last pose no longer tells.
    camera.pose(None, marker, advance=40)
    assert camera.pose(small, marker) is None
    assert camera.pose(near, marker) is not None


def test_something_else_taken_for_the_marker_gives_no_pose(marker):
    corners = seen(looking(MARKER_T + [0.05, -0.55, 0.4], MARKER_T))
    corners[2] += 25.0          # a corner on a finger
    assert WornCamera(K, DISTORTION, fs=40).pose(corners, marker) is None


def test_a_marker_with_a_corner_under_a_hand_gives_no_pose(marker):
    # The detector then puts that corner beside: 6 px here, and the camera would be 2 cm off.
    corners = seen(looking(MARKER_T + [0.0, -0.45, 0.45], MARKER_T))
    assert WornCamera(K, DISTORTION, fs=40).pose(corners, marker) is not None
    corners[1] += [5.0, -3.5]
    assert WornCamera(K, DISTORTION, fs=40).pose(corners, marker) is None
