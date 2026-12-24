"""The body, moved onto the hands the cameras see.

The pose estimator puts a person where each view alone says they are, and its
depth is a guess: the fused body stands a few centimetres to a decimetre beside
the person. A hand that several views see is where their rays meet.
:class:`BodyPlacement` keeps how far each fused wrist is from its hand and moves
the landmarks by it, before anything else reads them.
"""
import cv2
import numpy as np

from rtcosmik.hands.stream import _side_landmarks, _turn
from rtcosmik.human_model.hand_chain import _MIRROR, _palm_frame

#: From the hand estimator's wrist to the midpoint of the body's two wrist
#: landmarks, in the right hand's frame (X palmar, Y proximal, Z radial; the
#: left hand's is its mirror image), m. Measured on OakInk2's four tuning people.
WRIST_LANDMARKS = np.array([-0.021, 0.009, 0.0])
#: How far the fused body usually is from the person (m, one sigma an axis), and
#: how long that lasts (s): a side whose hand is no longer seen goes back to the
#: fused body with this time constant.
OFFSET = 0.08
MEMORY = 3.0
#: How well a view places a hand's wrist in its image (px, one sigma).
WRIST_PX = 3.0
#: Past this many sigmas from what was expected, an observation counts less.
OUTLIER = 3.0
#: A view whose hand is turned this far (deg) from the other views' counts a
#: quarter. FAH draws a hand in any box it is given: behind an object, one of any
#: orientation, with a score of 0.9 and more. On a lab recording, the two views'
#: hands were 73 deg apart (median) where the robot hid one, 7-11 deg elsewhere.
TURNED = 25.0


class BodyPlacement:
    """How far to move the fused landmarks for the body to be on its hands.

    One offset a side, from the fused wrist to where the hand says it is: a
    Kalman filter, each frame's observation counting in each direction for what
    the views tell of it. Cameras close to one another tell where a hand is
    sideways and little of its depth, and so move the body. A hand fewer than
    two views see tells nothing. The body goes with the mean of the two sides'
    offsets, a wrist and its hand with their side's, an elbow with half of each.

    On people not used to choose the constants, the hands went from 58 to 38 mm
    from COMFI's motion capture (four cameras), from 84 to 37 mm with two cameras
    15 deg apart, and from 91 to 27 mm from OakInk2's; the 36 joint angles
    changed by less than 0.2 deg on COMFI (docs/adr/0009).

    Args:
        calibration: the rig's :class:`~rtcosmik.calibration.Calibration`.
        marker_names: the body landmarks, in order.
        fs: the cameras' frame rate.
    """

    def __init__(self, calibration, marker_names, fs):
        self._fs = fs
        self._wrists = _side_landmarks(marker_names)
        self._cameras = [self._camera(calibration, c) for c in range(calibration.num_cameras)]
        # What each landmark takes of the right side's offset and of the left's.
        self._shares = np.full((len(marker_names), 2), 0.5)
        elbows = _side_landmarks(marker_names, "elbow", ("ELB", "MELB"))
        hands = _side_landmarks(marker_names, "hand", ("THU", "MID", "PIN"))
        for side, own in enumerate(np.eye(2)):
            self._shares[self._wrists[side] + hands[side]] = own
            self._shares[elbows[side]] = (own + 0.5) / 2
        self._offsets = np.zeros((2, 3))
        self._covariances = np.tile(OFFSET ** 2 * np.eye(3), (2, 1, 1))

    @staticmethod
    def _camera(calibration, c):
        """Camera ``c``: its K, its distortion, its turn from the world and its projection."""
        world_R = np.asarray(calibration.world_R, dtype=float).reshape(3, 3)
        world_T = np.asarray(calibration.world_T, dtype=float).reshape(3)
        K = np.asarray(calibration.intrinsics[c], dtype=float)
        P = np.asarray(calibration.projections[c], dtype=float)
        R = P[:, :3] @ world_R.T
        distortion = (np.zeros(5) if calibration.distortions is None
                      else np.asarray(calibration.distortions[c], dtype=float))
        return K, distortion, R, K @ np.c_[R, P[:, 3] - R @ world_T]

    def __call__(self, seen, fused_points, advance=1, calibration=None):
        """The move of each landmark, (J, 3) in the world frame.

        Args:
            seen: per camera, the hands it saw, ``{side: hand}``, 0 right, 1 left.
            fused_points: the fused body landmarks, (J, 3) in the world frame.
            advance: the camera frames since the previous call.
            calibration: the cameras of ``seen`` when a worn one was added to
                the rig's (:meth:`~rtcosmik.calibration.Calibration.with_camera`),
                where it is in this frame.
        """
        fused_points = np.asarray(fused_points, dtype=float)
        cameras = self._cameras + [self._camera(calibration, c)
                                   for c in range(len(self._cameras), len(seen))]
        for side in range(2):
            views = [(cameras[c], hands[side]) for c, hands in enumerate(seen) if side in hands]
            wrist = fused_points[self._wrists[side]].mean(axis=0)
            self._forget(side, advance)
            if len(views) >= 2 and np.isfinite(wrist).all():
                position, covariance = self._locate(views, side)
                self._correct(side, position - wrist, covariance)
        return self._shares @ self._offsets

    def _forget(self, side, advance):
        """``advance`` camera frames without news of the ``side`` offset."""
        kept = np.exp(-advance / (self._fs * MEMORY))
        self._offsets[side] *= kept
        self._covariances[side] = (kept ** 2 * self._covariances[side]
                                   + (1 - kept ** 2) * OFFSET ** 2 * np.eye(3))

    def _correct(self, side, offset, covariance):
        """The ``side`` offset, observed at ``offset`` with this ``covariance``."""
        prior = self._covariances[side]
        surprise = offset - self._offsets[side]
        sigmas = np.sqrt(surprise @ np.linalg.solve(prior + covariance, surprise))
        covariance = covariance * max(1.0, sigmas / OUTLIER) ** 2
        gain = prior @ np.linalg.inv(prior + covariance)
        self._offsets[side] += gain @ surprise
        self._covariances[side] = (np.eye(3) - gain) @ prior

    @staticmethod
    def _locate(views, side):
        """Where the hand two or more ``views`` (``(camera, hand)``) saw puts the
        midpoint of the body's two wrist landmarks, and how surely: a (3,)
        position in the world and its (3, 3) covariance."""
        shapes, pixels, projections = [], [], []
        for (K, distortion, R, projection), hand in views:
            joints = np.asarray(hand["joints3d"], dtype=float)
            shapes.append((joints - joints[0]) @ R)
            pixels.append(cv2.undistortPoints(
                np.asarray(hand["joints2d"][0], dtype=float).reshape(1, 1, 2), K, distortion, P=K)[0, 0])
            projections.append(projection)
        turned = np.zeros((len(views), len(views)))
        for i in range(len(views)):
            for j in range(i):
                turned[i, j] = turned[j, i] = _turn(shapes[i], shapes[j])
        turned = np.array([np.median(np.delete(row, i)) for i, row in enumerate(turned)])
        weights = 1.0 / (1.0 + (turned / TURNED) ** 2) ** 2

        # The point nearest the views' rays (DLT), each view by its weight.
        rows = np.vstack([np.sqrt(w) * (np.outer(pixel, P[2]) - P[:2]) / np.linalg.norm(P[2, :3])
                          for w, pixel, P in zip(weights, pixels, projections)])
        point = np.linalg.svd(rows)[2][-1]
        point = point[:3] / point[3]
        information, errors = np.zeros((3, 3)), []
        for w, pixel, P in zip(weights, pixels, projections):
            u, v, depth = P @ np.append(point, 1.0)
            image = np.array([u, v]) / depth
            errors.append(np.linalg.norm(image - pixel))
            slope = (P[:2, :3] - np.outer(image, P[2, :3])) / depth
            information += w * slope.T @ slope
        error = np.average(errors, weights=weights)
        covariance = np.linalg.inv(information + 1e-6 * np.eye(3)) * (WRIST_PX ** 2 + error ** 2)

        mirror = _MIRROR if side else np.eye(3)
        palm = np.average(shapes, axis=0, weights=weights) @ mirror
        frame = mirror @ _palm_frame(palm[5], palm[9], palm[17]) @ mirror
        return point + frame @ WRIST_LANDMARKS, covariance


def surface_shift(shift, marker_names, capsules):
    """What :class:`BodyPlacement`'s ``shift`` moves the person's surface by:
    (C, 3), a row per capsule of the collision body (``capsules``, their names;
    :data:`~rtcosmik.human_model.collision_body.LAYOUT`). A hand goes with its
    wrist, a forearm and an upper arm with their two ends, the rest with the body.
    """
    arms = {"hand": ("WRI",), "lowerarm": ("ELB", "WRI"), "upperarm": ("ELB", None)}
    index = {name: i for i, name in enumerate(marker_names)}
    body = (shift[index["RWRI"]] + shift[index["LWRI"]]) / 2
    moves = []
    for capsule in capsules:
        side, _, segment = capsule.partition("_")
        ends = arms.get(segment, (None,))
        moves.append(np.mean([body if end is None else shift[index[side[0].upper() + end]]
                              for end in ends], axis=0))
    return np.array(moves)
