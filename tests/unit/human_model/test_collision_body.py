"""The collision body fitted to a person's surface.

A capsule is recovered from points on its surface; capsules placed on the model's
limbs are recovered from points on them over several postures, and the vote over
postures gives each point to its own bone; the table of surface points gives
every capsule points.
"""
from pathlib import Path

import numpy as np
import pinocchio as pin
import pytest

from rtcosmik.config_loader import settings
from rtcosmik.human_model.collision_body import (
    LAYOUT, MIN_POINTS, CollisionBody, fit_capsule, fit_collision_body, surface_points, vote)
from rtcosmik.ik import ocp_model

RNG = np.random.default_rng(0)


def _on_capsule(start, end, radius, count, ends=True, noise=0.002):
    """Points on a capsule's surface, uniform over its area (``ends``: the
    hemispheres too), moved by ``noise`` metres."""
    axis = end - start
    length = np.linalg.norm(axis)
    u = axis / length
    e1 = np.cross(u, [1.0, 0, 0] if abs(u[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    sides, caps = 2 * np.pi * radius * length, 4 * np.pi * radius ** 2 if ends else 0.0
    on_side = RNG.random(count) < sides / (sides + caps)
    out = np.empty((count, 3))
    theta = RNG.uniform(0, 2 * np.pi, count)
    ring = np.cos(theta)[:, None] * e1 + np.sin(theta)[:, None] * e2
    along = RNG.uniform(0, 1, count)
    out[on_side] = start + along[on_side, None] * axis + radius * ring[on_side]
    direction = RNG.normal(size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    tip = np.where((direction @ u > 0)[:, None], end, start)
    out[~on_side] = tip[~on_side] + radius * direction[~on_side]
    return out + RNG.normal(scale=noise, size=out.shape)


def test_a_capsule_is_recovered_from_its_surface():
    start, end, radius = np.array([0.1, 0.0, 0.9]), np.array([0.15, 0.05, 1.25]), 0.06
    a, b, r = fit_capsule(_on_capsule(start, end, radius, 3000), start + [0.02, 0, 0.03],
                          end - [0.03, 0.01, 0.0])

    # The points on the rounded ends, nearer the axis's line than the radius,
    # pull it in by a few millimetres at most.
    assert -0.003 < r - radius < 0.0005
    # The ends from the points' 2nd and 98th percentile along the axis: a few
    # millimetres inside the true ones.
    assert np.linalg.norm(a - start) < 0.012 and np.linalg.norm(b - end) < 0.012


def test_a_flat_hands_capsule_is_no_larger_than_the_hand():
    # Points on the back of a flat hand only, 18 x 8 cm, curved as a ball of 5 m
    # is: that ball fits them best, and in a recording a hand was given it.
    across, along = RNG.uniform(-0.04, 0.04, 400), RNG.uniform(0.0, 0.18, 400)
    points = np.stack([across, along, 0.015 - across ** 2 / 10.0], axis=1)
    points += RNG.normal(scale=0.0005, size=points.shape)
    a, b, r = fit_capsule(points, np.zeros(3), np.array([0.0, 0.1, 0.0]))

    assert r < 0.05
    middle = points.mean(axis=0)
    assert max(np.linalg.norm(end - middle) + r for end in (a, b)) < 0.15


def test_the_capsules_and_their_order():
    # Robots read the right arm by its ids, 0 to 2.
    assert [bone.name for bone in LAYOUT] == [
        "right_upperarm", "right_lowerarm", "right_hand", "left_upperarm", "left_lowerarm", "left_hand",
        "trunk", "head", "right_upperleg", "right_lowerleg", "right_foot",
        "left_upperleg", "left_lowerleg", "left_foot"]


def test_capsules_on_the_limbs_are_recovered_over_postures():
    model = ocp_model.build_structural_model(settings)
    data = model.createData()
    limbs = [bone for bone in LAYOUT if bone.name.endswith(("arm", "leg"))]
    radii = {bone.name: RNG.uniform(0.03, 0.09) for bone in limbs}

    def bone_ends(bone):
        point = lambda weights: sum(w * data.oMf[model.getFrameId(n)].translation for n, w in weights.items())
        return point(bone.start), point(bone.end)

    samples = []
    for _ in range(20):
        q = pin.neutral(model)
        q[7:] = RNG.uniform(-0.4, 0.4, model.nq - 7)
        pin.framesForwardKinematics(model, data, q)
        # The middle of each limb's capsule: away from the joints, where
        # neighbouring capsules overlap.
        points = []
        for bone in limbs:
            a, b = bone_ends(bone)
            points.append(_on_capsule(a + 0.2 * (b - a), a + 0.8 * (b - a), radii[bone.name], 60, ends=False))
        samples.append((q, np.concatenate(points)))
    owner = np.repeat(np.arange(len(limbs)), 60)

    # Over the postures, each point is nearest its own bone.
    assert np.array_equal(vote(model, samples, layout=limbs).argmax(axis=1), owner)
    body = fit_collision_body(model, samples, owner, layout=limbs)

    assert [c.name for c in body.capsules] == [bone.name for bone in limbs]
    pin.framesForwardKinematics(model, data, samples[0][0])
    for capsule, (a, b), bone in zip(body.capsules, body.ends(data), limbs):
        assert abs(capsule.radius - radii[bone.name]) < 0.003, capsule.name
        # On the bone's line: the middle of the fitted axis.
        true_a, true_b = bone_ends(bone)
        middle = (a + b) / 2
        u = (true_b - true_a) / np.linalg.norm(true_b - true_a)
        off = (middle - true_a) - ((middle - true_a) @ u) * u
        assert np.linalg.norm(off) < 0.005, capsule.name


def test_the_body_follows_its_segments():
    model = ocp_model.build_structural_model(settings)
    data = model.createData()
    capsule = fit_capsule(_on_capsule(np.zeros(3), np.array([0, -0.3, 0]), 0.05, 500), np.zeros(3),
                          np.array([0, -0.3, 0]))
    from rtcosmik.human_model.collision_body import Capsule
    body = CollisionBody(model, [Capsule("right_upperarm", "right_upperarm", *capsule)])
    q = pin.neutral(model)
    q[7:] = RNG.uniform(-0.5, 0.5, model.nq - 7)
    pin.framesForwardKinematics(model, data, q)
    (a, b), = body.ends(data)
    M = data.oMf[model.getFrameId("right_upperarm")]

    assert np.allclose(a, M.act(capsule[0])) and np.allclose(b, M.act(capsule[1]))


def test_a_frame_the_model_lacks_is_refused():
    model = ocp_model.build_structural_model(settings)
    from rtcosmik.human_model.collision_body import Bone
    with pytest.raises(ValueError, match="nowhere"):
        fit_collision_body(model, [(pin.neutral(model), np.zeros((5, 3)))], np.zeros(5, int),
                           layout=[Bone("x", "nowhere", {"nowhere": 1.0}, {"Head": 1.0})])


def test_every_capsule_has_its_surface_points():
    vertices, owner = surface_points()

    assert len(set(vertices)) == len(vertices) == len(owner)
    counts = np.bincount(owner, minlength=len(LAYOUT))
    # Fitted on 20 samples: MIN_POINTS each would be few; every capsule has more.
    assert counts.min() >= MIN_POINTS, dict(zip([b.name for b in LAYOUT], counts))


@pytest.mark.skipif(not Path(settings.cano_path).is_file(), reason="needs the SMPL-X template "
                    "(scripts/bash/fetch_models.sh)")
def test_the_surface_points_are_vertices_of_the_template():
    vertices, _ = surface_points()

    assert 0 <= min(vertices) and max(vertices) < len(np.load(settings.cano_path))
