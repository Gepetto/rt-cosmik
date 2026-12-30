"""Segment frames do not depend on the world frame's orientation.

The frames built from one set of landmarks, and the segment positions that
scale the model, are the same whatever frame the landmarks are expressed in:
moving every landmark by a rigid motion moves every segment frame with it and
leaves the scaling unchanged. A world whose up direction is not a positive
axis (the reference camera's frame, y down, when the rig has no world pose)
used to place the thoracic joint below the pelvis.
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rtcosmik.human_model.model_utils import construct_segments_frames, get_local_segments_positions

#: One frame of the sample recording (participant 2112, RobotWelding), metres, z up.
MARKERS = {
    "RASI": (-0.1565, -0.3798, 0.9960), "LASI": (0.0752, -0.3949, 0.9920),
    "RPSI": (-0.0831, -0.2169, 1.0259), "LPSI": (0.0277, -0.2220, 1.0245),
    "C7": (-0.0278, -0.2475, 1.4642), "T11": (-0.0313, -0.2245, 1.2205),
    "T6": (-0.0277, -0.2188, 1.3329),
    "RSHO": (-0.1782, -0.3083, 1.4548), "LSHO": (0.1225, -0.3030, 1.4506),
    "RELB": (-0.2674, -0.2907, 1.1531), "LELB": (0.1933, -0.2793, 1.1346),
    "RMELB": (-0.2056, -0.2483, 1.1274), "LMELB": (0.1313, -0.2429, 1.1149),
    "RWRI": (-0.3104, -0.3437, 0.9210), "LWRI": (0.2245, -0.3311, 0.9057),
    "RMWRI": (-0.3137, -0.3117, 0.9100), "LMWRI": (0.2299, -0.3030, 0.8927),
    "RTHU": (-0.3032, -0.3826, 0.8196), "LTHU": (0.2203, -0.3760, 0.8052),
    "RMID": (-0.3156, -0.3448, 0.7869), "LMID": (0.2296, -0.3419, 0.7785),
    "RPIN": (-0.3095, -0.3069, 0.7666), "LPIN": (0.2207, -0.3081, 0.7568),
    "RKNE": (-0.1896, -0.2929, 0.5326), "LKNE": (0.1325, -0.3155, 0.5348),
    "RMKNE": (-0.0788, -0.2929, 0.5260), "LMKNE": (0.0212, -0.3035, 0.5298),
    "RANK": (-0.1906, -0.2441, 0.0861), "LANK": (0.1455, -0.2777, 0.0903),
    "RMANK": (-0.1321, -0.2710, 0.0809), "LMANK": (0.0838, -0.2945, 0.0867),
    "R5MHD": (-0.2487, -0.3713, 0.0322), "L5MHD": (0.1743, -0.4176, 0.0346),
    "RTOE": (-0.1913, -0.4399, 0.0269), "LTOE": (0.1128, -0.4697, 0.0291),
    "RHEE": (-0.1430, -0.1943, 0.0406), "LHEE": (0.1099, -0.2248, 0.0599),
    "Nose": (-0.0328, -0.4712, 1.5911), "Head": (-0.0378, -0.3042, 1.7358),
    "REar": (-0.1021, -0.3266, 1.5966), "LEar": (0.0398, -0.3283, 1.6054),
    "REye": (-0.0671, -0.4275, 1.6283), "LEye": (-0.0018, -0.4300, 1.6322),
}
MARKERS = {name: np.array(p) for name, p in MARKERS.items()}

#: Rigid motions of the world frame: up along y, -y, -z, a tilt, and arbitrary ones.
MOTIONS = {
    "45 deg about x": Rotation.from_euler("x", 45, degrees=True),
    "90 deg about x": Rotation.from_euler("x", 90, degrees=True),
    "180 deg about x": Rotation.from_euler("x", 180, degrees=True),
    "90 deg about y": Rotation.from_euler("y", 90, degrees=True),
    "90 deg about z": Rotation.from_euler("z", 90, degrees=True),
    **{f"random {k}": r for k, r in enumerate(Rotation.random(3, random_state=1))},
}


def _motion(rotation):
    motion = np.eye(4)
    motion[:3, :3] = rotation.as_matrix()
    motion[:3, 3] = (0.7, -2.1, 1.3)
    return motion


def _moved(motion):
    return {name: motion[:3, :3] @ p + motion[:3, 3] for name, p in MARKERS.items()}


@pytest.mark.parametrize("name", MOTIONS)
def test_segment_frames_move_with_the_landmarks(name):
    motion = _motion(MOTIONS[name])
    frames = construct_segments_frames(MARKERS, "m", 1.80)
    moved = construct_segments_frames(_moved(motion), "m", 1.80)
    assert len(frames) == 16 and "thorax" in frames
    for segment, frame in frames.items():
        error = np.linalg.norm(moved[segment][:3, 3] - (motion @ frame)[:3, 3])
        assert error < 1e-9, f"{segment} is {error * 1000:.1f} mm off"
        np.testing.assert_allclose(moved[segment][:3, :3], (motion @ frame)[:3, :3], atol=1e-9)


@pytest.mark.parametrize("name", MOTIONS)
def test_model_scaling_does_not_depend_on_the_world_frame(name):
    scaling = get_local_segments_positions(construct_segments_frames(MARKERS, "m", 1.80))
    moved = get_local_segments_positions(construct_segments_frames(_moved(_motion(MOTIONS[name])), "m", 1.80))
    assert scaling.keys() == moved.keys()
    for segment, position in scaling.items():
        np.testing.assert_allclose(moved[segment], position, atol=1e-9, err_msg=segment)


def _other_side(name):
    """A landmark's or a segment's name on the other side of the body."""
    for a, b in (("right_", "left_"), ("R", "L")):
        if name.startswith((a, b)):
            return b + name[len(a):] if name.startswith(a) else a + name[len(b):]
    return name


@pytest.mark.parametrize("gender", ["m", "f"])
def test_a_mirrored_person_has_mirrored_segment_frames(gender):
    """Left and right are built alike, Z to the person's right on both sides."""
    mirror = np.diag([-1.0, 1.0, 1.0])
    frames = construct_segments_frames(MARKERS, gender, 1.80)
    mirrored = construct_segments_frames(
        {_other_side(name): mirror @ p for name, p in MARKERS.items()}, gender, 1.80)

    assert len(frames) == 16
    for segment, frame in frames.items():
        other = mirrored[_other_side(segment)]
        np.testing.assert_allclose(other[:3, 3], mirror @ frame[:3, 3], atol=1e-9, err_msg=segment)
        np.testing.assert_allclose(other[:3, :3], mirror @ frame[:3, :3] @ np.diag([1, 1, -1]),
                                   atol=1e-9, err_msg=segment)
        if not segment.endswith(("lowerarm", "hand")):        # those turn with the pronation
            assert frame[:3, 2] @ (MARKERS["RASI"] - MARKERS["LASI"]) > 0, segment


def test_a_segment_without_its_parent_is_left_out():
    """Without the pelvis (its markers missing), the segments placed relative to
    it are left out rather than failing; the others are still placed."""
    poses = construct_segments_frames(MARKERS, "m", 1.80)
    complete = get_local_segments_positions(poses)
    del poses["pelvis"]
    local = get_local_segments_positions(poses)

    assert not {"thorax", "right_upperleg", "left_upperleg"} & set(local)
    assert set(local) == set(complete) - {"thorax", "right_upperleg", "left_upperleg"}
    for segment, position in local.items():
        assert np.array_equal(position, complete[segment]), segment
