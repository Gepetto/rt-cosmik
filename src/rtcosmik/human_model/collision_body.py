"""The person's collision body: capsules fitted to their own surface.

Each capsule moves with one segment of the person's calibrated model: its axis
runs between two points fixed on that segment, and it has a radius. Once the
model is calibrated, the pose estimator locates points of the SMPL-X template's
surface on the person over a few frames
(:class:`~rtcosmik.pipeline.frame_pipeline.FramePipeline` samples them), and
each capsule's axis and radius are fitted to its points, its
ends following their extent along the axis. Which capsule a point belongs to is
fixed (:func:`surface_points`, from :mod:`~rtcosmik.human_model.surface_table`):
a template vertex lies on the same segment for everyone, and deciding it from
the few frames after calibration gave a person's hips and thighs to their
forearms and hands when their arms rested against their body. A capsule is the
shape robot collision checkers take (two hemispheres on a cylinder): ``radius``,
and the straight part between ``start`` and ``end``.

Measured on COMFI, the capsules fitted over 2 s after calibration
lie about 19 mm (RMS) from the surface points over the rest of the trial,
against about 26 mm for the bridge's former fixed capsules.
"""
from typing import NamedTuple

import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares

#: The fewest surface points a capsule is fitted to.
MIN_POINTS = 10


class Bone(NamedTuple):
    """Where a capsule starts from: the segment it moves with (a frame of the
    model) and its bone's two ends, each a weighted sum of frames' origins,
    ``{frame: weight}``. The points nearest the bone are fitted."""
    name: str
    frame: str
    start: dict
    end: dict


def _side(side, s):
    """One side's limbs: upper arm, forearm, hand; then thigh, shank, foot."""
    arm = (
        Bone(f"{side}_upperarm", f"{side}_upperarm", {f"{side}_upperarm": 1.0}, {f"{side}_lowerarm": 1.0}),
        Bone(f"{side}_lowerarm", f"{side}_lowerarm", {f"{side}_lowerarm": 1.0}, {f"{side}_hand": 1.0}),
        Bone(f"{side}_hand", f"{side}_hand", {f"{side}_hand": 1.0}, {f"{s}MID": 0.5, f"{s}PIN": 0.5}),
    )
    leg = (
        Bone(f"{side}_upperleg", f"{side}_upperleg", {f"{side}_upperleg": 1.0}, {f"{side}_lowerleg": 1.0}),
        Bone(f"{side}_lowerleg", f"{side}_lowerleg", {f"{side}_lowerleg": 1.0}, {f"{side}_foot": 1.0}),
        Bone(f"{side}_foot", f"{side}_foot", {f"{s}HEE": 1.0}, {f"{s}TOE": 0.5, f"{s}5MHD": 0.5}),
    )
    return arm, leg


def _trunk(side, sign):
    """A trunk half: the thorax and the abdomen, 30 % of the half shoulder (or
    hip) width to that side of the spine; and the shoulder, from the base of the
    neck to the shoulder joint."""
    shoulders = {"right_upperarm": 0.15 * sign, "left_upperarm": -0.15 * sign}
    hips = {"right_upperleg": 0.15 * sign, "left_upperleg": -0.15 * sign}
    return (
        Bone(f"{side}_shoulder", "middle_thorax", {"middle_head": 1.0}, {f"{side}_upperarm": 1.0}),
        Bone(f"middle_thorax_{side}", "middle_thorax", {"middle_thorax": 1.0, **shoulders},
             {"middle_head": 1.0, **shoulders}),
        Bone(f"middle_abdomen_{side}", "middle_abdomen", {"middle_abdomen": 1.0, **hips},
             {"middle_thorax": 1.0, **shoulders}),
    )


_RIGHT_ARM, _RIGHT_LEG = _side("right", "R")
_LEFT_ARM, _LEFT_LEG = _side("left", "L")
_RIGHT_TRUNK, _LEFT_TRUNK = _trunk("right", 1.0), _trunk("left", -1.0)
#: The capsules, in order: the right arm first (upper arm, forearm, hand), as
#: the bridge has always published them; then the left arm, the shoulders, the
#: trunk's halves, the pelvis, the head and the legs. 20 in all.
LAYOUT = (
    *_RIGHT_ARM, *_LEFT_ARM,
    _RIGHT_TRUNK[0], _LEFT_TRUNK[0], _RIGHT_TRUNK[1], _LEFT_TRUNK[1], _RIGHT_TRUNK[2], _LEFT_TRUNK[2],
    Bone("middle_pelvis", "middle_pelvis", {"left_upperleg": 1.0}, {"right_upperleg": 1.0}),
    Bone("head", "middle_head", {"middle_head": 1.0}, {"Head": 1.0}),
    *_RIGHT_LEG, *_LEFT_LEG,
)


class Capsule(NamedTuple):
    """A fitted capsule: the segment it moves with, the ends of its axis in that
    segment's frame (metres) and its radius."""
    name: str
    frame: str
    start: np.ndarray
    end: np.ndarray
    radius: float


class CollisionBody:
    """Capsules placed on a model: :meth:`ends` gives where they are.

    Raises:
        ValueError: a capsule's frame is not in ``model``.
    """

    def __init__(self, model, capsules):
        for capsule in capsules:
            if not model.existFrame(capsule.frame):
                raise ValueError(f"the collision body needs a frame {capsule.frame!r}, "
                                 "which the model does not have")
        self.capsules = tuple(capsules)
        self._frame_ids = [model.getFrameId(capsule.frame) for capsule in self.capsules]

    def ends(self, data):
        """The capsules' ends in the world, from ``data``'s frame placements
        (pinocchio.updateFramePlacements): a list of (start, end) pairs."""
        return [(data.oMf[i].act(c.start), data.oMf[i].act(c.end))
                for i, c in zip(self._frame_ids, self.capsules)]


def surface_points(layout=LAYOUT):
    """The SMPL-X template vertices NLF locates for the person's surface, and the
    capsule each belongs to: ``(vertices, owner)``, ``owner[i]`` the index in
    ``layout`` of vertex ``vertices[i]``'s capsule (:mod:`surface_table`)."""
    # Here, not at import: scripts/python/eval/derive_surface_table.py writes it.
    from rtcosmik.human_model import surface_table
    vertices, owner = [], []
    for k, bone in enumerate(layout):
        ids = surface_table.SURFACE[bone.name]
        vertices.extend(ids)
        owner.extend([k] * len(ids))
    return vertices, np.array(owner)


def segment_distance(points, a, b):
    """Each point's distance to the segment from ``a`` to ``b``."""
    ab = b - a
    t = np.clip((points - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(points - (a + t[:, None] * ab), axis=1)


def fit_capsule(points, start, end):
    """The capsule of ``points`` on a body's surface, from the bone ``start``,
    ``end``: ``(start, end, radius)``.

    The axis (free to tilt and to shift from the bone) and the radius minimise a
    robust (soft L1, 1 cm) sum of the points' distances to a cylinder; the ends
    follow the points' extent along the axis (2nd to 98th percentile), less the
    radius, so that the hemispheres reach the farthest points. Fitting the ends
    with the rest ran them away: a point on the side of a capsule's end is
    always nearer a longer one. The points on the hemispheres, nearer the axis's
    line than the radius, pull the radius in a little: 2 mm for a 6 cm capsule
    sampled evenly.
    """
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    centre, u0 = (start + end) / 2, (end - start) / np.linalg.norm(end - start)
    e1 = np.cross(u0, [1.0, 0.0, 0.0] if abs(u0[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u0, e1)

    def axis(x):
        u = u0 + x[2] * e1 + x[3] * e2
        return centre + x[0] * e1 + x[1] * e2, u / np.linalg.norm(u)

    def residual(x):
        c, u = axis(x)
        d = points - c
        return np.linalg.norm(d - np.outer(d @ u, u), axis=1) - x[4]

    d = points - centre
    r0 = float(np.median(np.linalg.norm(d - np.outer(d @ u0, u0), axis=1)))
    x = least_squares(residual, [0.0, 0.0, 0.0, 0.0, r0], loss="soft_l1", f_scale=0.01).x
    c, u = axis(x)
    radius = abs(float(x[4]))
    along = (points - c) @ u
    lo, hi = np.percentile(along, 2) + radius, np.percentile(along, 98) - radius
    if lo > hi:   # shorter than its diameter: a sphere
        lo = hi = (lo + hi) / 2
    return c + lo * u, c + hi * u, radius


def _bones(model, layout):
    for bone in layout:
        for name in (bone.frame, *bone.start, *bone.end):
            if not model.existFrame(name):
                raise ValueError(f"the collision body needs a frame {name!r}, "
                                 "which the model does not have")
    data = model.createData()

    def place(q):
        pin.framesForwardKinematics(model, data, pin.normalize(model, np.asarray(q, dtype=float)))

    def point(weights):
        return sum(w * data.oMf[model.getFrameId(name)].translation for name, w in weights.items())

    return data, place, point


def vote(model, samples, layout=LAYOUT):
    """How often each point is nearest each capsule's bone over ``samples`` (see
    :func:`fit_collision_body`): a (P, len(layout)) count. Over a person moving,
    it gives each point its capsule (``scripts/python/eval/derive_surface_table.py``).

    Raises:
        ValueError: a frame of ``layout`` is not in ``model``.
    """
    data, place, point = _bones(model, layout)
    votes = np.zeros((len(samples[0][1]), len(layout)), int)
    for q, points in samples:
        place(q)
        seen = np.isfinite(points).all(axis=1)
        distance = np.stack([segment_distance(points[seen], point(b.start), point(b.end)) for b in layout],
                            axis=1)
        votes[np.where(seen)[0], distance.argmin(axis=1)] += 1
    return votes


def fit_collision_body(model, samples, owner, layout=LAYOUT):
    """The collision body of the person ``model`` is calibrated on.

    Args:
        model: the calibrated pinocchio model.
        samples: ``(q, points)`` pairs, a configuration and the surface points
            (P, 3) in the world at that configuration, NaN where none was seen;
            the same P points, in the same order, in every pair.
        owner: (P,) the index in ``layout`` of each point's capsule
            (:func:`surface_points`).
        layout: the capsules' :class:`Bone`, in order.

    Raises:
        ValueError: a frame of ``layout`` is not in ``model``, or a capsule has
            fewer than :data:`MIN_POINTS` points.
    """
    data, place, point = _bones(model, layout)
    owner = np.asarray(owner)
    capsules = []
    for k, bone in enumerate(layout):
        frame_id = model.getFrameId(bone.frame)
        local = []
        for q, points in samples:
            place(q)
            M = data.oMf[frame_id]
            mine = points[(owner == k) & np.isfinite(points).all(axis=1)]
            local.append((mine - M.translation) @ M.rotation)
        local = np.concatenate(local)
        if len(local) < MIN_POINTS:
            raise ValueError(f"{len(local)} surface points on the capsule {bone.name}; "
                             f"it needs {MIN_POINTS}")
        M = data.oMf[frame_id]   # the bone is fixed on its segment: any placement
        start, end, radius = fit_capsule(local, M.actInv(point(bone.start)), M.actInv(point(bone.end)))
        capsules.append(Capsule(bone.name, bone.frame, start, end, radius))
    return CollisionBody(model, capsules)
