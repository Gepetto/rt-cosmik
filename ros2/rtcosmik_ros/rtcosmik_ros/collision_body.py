"""The person's collision body: capsules that move with the segments of the model.

Each capsule is fixed on one segment of the person's scaled model. Its axis runs
between two points of that segment and it has a radius: the robot keeps clear
of every point closer to the axis than the radius. The points are placed once,
from the scaled model, so every frame costs one transform per capsule.
"""
from dataclasses import dataclass

import numpy as np
import pinocchio as pin

ORIGIN = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class Capsule:
    """One capsule of the body.

    Attributes:
        name: its name, and its pose topic: /rtcosmik/collision_pose/<name>.
        frame: the segment it moves with, a frame of the model.
        ends: the two ends of its axis. Each is a frame of the model on the
            same segment (its origin), several (their mean), or a point in
            ``frame``'s coordinates, in metres.
        radius: in metres.
        scale: the axis's length as a fraction of the ends' distance, about
            their middle.
    """
    name: str
    frame: str
    ends: tuple
    radius: float
    scale: float = 1.0


BODY = (
    # The upper body, as first tuned for the experiments: the arms span 95 % of
    # their joints' distance; the hands, thorax and head have fixed lengths.
    Capsule('right_upperarm', 'right_upperarm', ('right_upperarm', 'right_lowerarm'), 0.045, 0.95),
    Capsule('right_lowerarm', 'right_lowerarm', ('right_lowerarm', 'right_hand'), 0.035, 0.95),
    Capsule('right_hand', 'right_hand', (ORIGIN, (0.0, -0.12, 0.0)), 0.03),
    Capsule('left_upperarm', 'left_upperarm', ('left_upperarm', 'left_lowerarm'), 0.045, 0.95),
    Capsule('left_lowerarm', 'left_lowerarm', ('left_lowerarm', 'left_hand'), 0.035, 0.95),
    Capsule('left_hand', 'left_hand', (ORIGIN, (0.0, -0.12, 0.0)), 0.03),
    Capsule('middle_thorax', 'middle_thorax', (ORIGIN, (0.0, -0.40, 0.0)), 0.12),
    # A second capsule on the thorax, for its shape.
    Capsule('middle_thorax_2', 'middle_thorax', (ORIGIN, (0.0, 0.24, 0.0)), 0.14),
    Capsule('head', 'middle_head', (ORIGIN, (0.0, 0.25, 0.0)), 0.09),
    # The lower body, between joints and landmarks of the scaled model: the radii
    # hold the pelvis, knee, ankle and foot landmarks (docs/howto/ros2.md).
    Capsule('middle_pelvis', 'middle_pelvis', ('left_upperleg', 'right_upperleg'), 0.14),
    Capsule('right_upperleg', 'right_upperleg', ('right_upperleg', 'right_lowerleg'), 0.08),
    Capsule('right_lowerleg', 'right_lowerleg', ('right_lowerleg', 'right_foot'), 0.06),
    Capsule('right_foot', 'right_foot', ('RHEE', ('RTOE', 'R5MHD')), 0.05),
    Capsule('left_upperleg', 'left_upperleg', ('left_upperleg', 'left_lowerleg'), 0.08),
    Capsule('left_lowerleg', 'left_lowerleg', ('left_lowerleg', 'left_foot'), 0.06),
    Capsule('left_foot', 'left_foot', ('LHEE', ('LTOE', 'L5MHD')), 0.05),
)


class CollisionBody:
    """The capsules of ``body`` placed on a scaled model.

    Raises:
        ValueError: a capsule names a frame the model does not have.
    """

    def __init__(self, model, body=BODY):
        self.capsules = body
        data = model.createData()
        pin.framesForwardKinematics(model, data, pin.neutral(model))

        def frame_id(name):
            if not model.existFrame(name):
                raise ValueError(f'the collision body needs a frame {name!r}, '
                                 'which the model does not have')
            return model.getFrameId(name)

        def point(end, on):
            if isinstance(end, str):
                return on.actInv(data.oMf[frame_id(end)].translation)
            if isinstance(end[0], str):
                return np.mean([point(name, on) for name in end], axis=0)
            return np.asarray(end, dtype=float)

        self._frame_ids = []
        self._ends = []
        for capsule in body:
            self._frame_ids.append(frame_id(capsule.frame))
            on = data.oMf[self._frame_ids[-1]]
            start, end = (point(e, on) for e in capsule.ends)
            middle, half = (start + end) / 2, capsule.scale * (end - start) / 2
            self._ends.append((middle - half, middle + half))

    def ends(self, data):
        """The capsules' ends in the world, from ``data``'s frame placements
        (pinocchio.updateFramePlacements): a list of (start, end) pairs."""
        return [(data.oMf[i].act(a), data.oMf[i].act(b))
                for i, (a, b) in zip(self._frame_ids, self._ends)]
