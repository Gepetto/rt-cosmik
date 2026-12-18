"""The tracked person's hands, from a hand estimator run on each camera's image.

:class:`HandStream` takes the hands an estimator (FAH) finds in each view and
makes them the tracked person's right and left hands in the world frame: 21
joints each (:data:`HAND_MARKERS`), with how many views saw each hand and how
well those views agree. :class:`HandFilter` low-passes them as the body's
landmarks are, in step with them.
"""
from typing import NamedTuple

import cv2
import numpy as np

from rtcosmik.filtering.iir import MarkerFilter
from rtcosmik.fusion import triangulate_points

#: The hand estimator's 21 joints per hand, in its (OpenPose) order: the wrist,
#: then each digit from the palm (1) to the tip (4); the right hand, then the left.
FINGERS = ("THUMB", "INDEX", "MIDDLE", "RING", "PINKY")
HAND_MARKERS = tuple(name for side in "RL" for name in
                     [f"{side}HAND_WRIST"] + [f"{side}{finger}{k}" for finger in FINGERS
                                              for k in range(1, 5)])
JOINTS = 21
#: How far a hand's wrist may be from the tracked person's wrist in an image, in
#: the hand's own box sizes, to be theirs: farther, it is someone else's.
SIDE_GATE = 2.0


class Hands(NamedTuple):
    """One frame's hands.

    ``points``: (42, 3) in the world frame, the right hand's 21 joints then the
    left's (:data:`HAND_MARKERS`), NaN for a hand no view saw. ``views``: (2,)
    how many views saw the right and the left hand. ``err_px``: (2,) the mean
    distance, in pixels, between where those views saw each hand's joints and
    where its triangulated joints land in them; NaN for a hand fewer than two
    views saw.
    """
    points: np.ndarray
    views: np.ndarray
    err_px: np.ndarray


def _wrist_landmarks(marker_names):
    """Each side's (right, left) two wrist landmarks, as indices into
    ``marker_names``: a hand's wrist is their midpoint.

    Raises:
        ValueError: ``marker_names`` lacks one; the error names it.
    """
    wrists = [[side + name for name in ("WRI", "MWRI")] for side in "RL"]
    lacking = [name for pair in wrists for name in pair if name not in marker_names]
    if lacking:
        raise ValueError(f"hands need the wrist landmarks {sum(wrists, [])}; "
                         f"marker_names lacks {', '.join(lacking)}")
    return [[list(marker_names).index(name) for name in pair] for pair in wrists]


class HandStream:
    """The tracked person's hands, frame by frame.

    Args:
        calibration: the rig's :class:`~rtcosmik.calibration.Calibration`.
        marker_names: the body landmarks the front end gives, in order.
        estimator: a callable ``(image, K) -> hands`` for one camera's image
            and intrinsics, each hand a mapping with ``is_right``, ``score``,
            ``bbox`` (x0, y0, x1, y1 px), ``joints2d`` (21, 2) px in the image
            and ``joints3d`` (21, 3) m in the camera's frame, as FAH gives them.
    """

    def __init__(self, calibration, marker_names, estimator):
        self.calibration = calibration
        self.estimator = estimator
        cameras = calibration.num_cameras
        self._distortions = (calibration.distortions if calibration.distortions is not None
                             else [np.zeros(5)] * cameras)
        self._wrists = _wrist_landmarks(marker_names)

    def __call__(self, frames, views, fused_points, offline=()):
        """The :class:`Hands` of one frame set.

        Args:
            frames: one image per camera, in calibration order.
            views: the front end's :class:`~rtcosmik.front_end.views.Views` of them.
            fused_points: the fused body landmarks, (J, 3) in the world frame.
            offline: the cameras that gave no image.
        """
        cameras = self.calibration.num_cameras
        seen = [{} for _ in range(cameras)]
        for c in range(cameras):
            # A view that did not see the person has no wrist to tell whose
            # hands it sees: they may be someone else's. Not run at all.
            if c in offline or views.keypoints[c] is None:
                continue
            hands = self.estimator(frames[c], self.calibration.intrinsics[c])
            seen[c] = self._sides(c, hands, views.keypoints[c])
        points = np.full((2 * JOINTS, 3), np.nan)
        counts = np.zeros(2, dtype=int)
        err_px = np.full(2, np.nan)
        for side in range(2):
            observed = {c: seen[c][side] for c in range(cameras) if side in seen[c]}
            counts[side] = len(observed)
            if len(observed) >= 2:
                joints, err_px[side] = self._triangulate(observed)
            elif observed:
                joints = self._anchor(*observed.items(), fused_points[self._wrists[side]])
            else:
                continue
            points[side * JOINTS:(side + 1) * JOINTS] = joints
        return Hands(points, counts, err_px)

    def _sides(self, camera, hands, body):
        """Camera ``camera``'s hands, each given to the side of the nearest body
        wrist in its image (``body``: the front end's (J, 2) pixels), one hand
        per side: ``{side: hand}``, 0 right, 1 left. A hand farther than
        :data:`SIDE_GATE` of its box sizes from both wrists is someone else's.
        The estimator's own side only breaks ties."""
        if not hands:
            return {}
        K = np.asarray(self.calibration.intrinsics[camera], dtype=float)
        # The front end's pixels are on the ideal pinhole: so are these.
        wrists = cv2.undistortPoints(
            np.array([hand["joints2d"][0] for hand in hands], dtype=float).reshape(-1, 1, 2), K,
            np.asarray(self._distortions[camera], dtype=float), P=K)[:, 0, :]
        body = np.asarray(body, dtype=float)
        pairs = []
        for i, (hand, wrist) in enumerate(zip(hands, wrists)):
            size = max(hand["bbox"][2] - hand["bbox"][0], hand["bbox"][3] - hand["bbox"][1], 1.0)
            for side in range(2):
                distance = np.linalg.norm(wrist - body[self._wrists[side]].mean(axis=0)) / size
                tie = 1e-3 * (bool(hand["is_right"]) != (side == 0))
                pairs.append((distance + tie, i, side))
        sides, taken = {}, set()
        for cost, i, side in sorted(pairs):
            if side not in sides and i not in taken and cost <= SIDE_GATE:
                sides[side] = hands[i]
                taken.add(i)
        return sides

    def _anchor(self, seen, body_wrist):
        """A hand one view saw, ``(camera, hand)``: the estimator's 3D shape of
        it, from its wrist, turned from that camera into the world and placed at
        the body's wrist (the midpoint of ``body_wrist``, the side's two fused
        wrist landmarks): FAH's own depth of a hand this small in the image
        reads about a fifth too close; the body's wrist does not. NaN when the
        body's wrist was not fused."""
        camera, hand = seen
        calibration = self.calibration
        to_world = (np.asarray(calibration.world_R, dtype=float).reshape(3, 3)
                    @ np.asarray(calibration.projections[camera], dtype=float)[:, :3].T)
        joints = np.asarray(hand["joints3d"], dtype=float)
        return np.asarray(body_wrist, dtype=float).mean(axis=0) + (joints - joints[0]) @ to_world.T

    def _triangulate(self, observed):
        """One hand's joints from the views that saw it, in the world frame, and
        their mean reprojection error in those views, through each camera's lens."""
        cameras = self.calibration.num_cameras
        keypoints = [np.asarray(observed[c]["joints2d"], dtype=float) if c in observed else None
                     for c in range(cameras)]
        # Each view weighted by the estimator's confidence in that hand.
        sigma = np.full((cameras, JOINTS), np.nan)
        for c, hand in observed.items():
            sigma[c] = 1.0 / max(float(hand["score"]), 1e-3)
        joints = triangulate_points(keypoints, self.calibration, self._distortions, JOINTS,
                                    uncertainties=sigma).points
        errors = [np.linalg.norm(self._project(c, joints) - keypoints[c], axis=1).mean()
                  for c in observed]
        return joints, float(np.mean(errors))

    def _project(self, camera, world):
        """Where ``world`` points land in ``camera``'s image, through its lens."""
        calibration = self.calibration
        reference = (world - np.asarray(calibration.world_T).reshape(3)) @ np.asarray(
            calibration.world_R).reshape(3, 3)
        P = np.asarray(calibration.projections[camera])
        pixels, _ = cv2.projectPoints(reference @ P[:, :3].T + P[:, 3], np.zeros(3), np.zeros(3),
                                      np.asarray(calibration.intrinsics[camera], dtype=float),
                                      np.asarray(self._distortions[camera], dtype=float))
        return pixels[:, 0, :]


class HandFilter:
    """The hands, low-passed as the body's landmarks are, and in step with them.

    The body's landmarks go through a :class:`~rtcosmik.filtering.iir.MarkerFilter`
    before they are written, drawn and fitted, and lag the person by its delay:
    hands that did not would lead the body. Each hand is placed at its side's
    filtered wrist (the midpoint of the two filtered wrist landmarks), plus its
    own offset from the fused wrist through a filter of the same settings,
    started on the frame the hand is seen again. The low-pass filter being
    linear, that is the hand filtered as the body is, and a hand seen again is
    in step with the body from its first frame back.

    Args:
        marker_names: the body landmarks, in order, the wrists among them.
        settings: the filter's settings, the body's.
    """

    def __init__(self, marker_names, settings):
        self._wrists = _wrist_landmarks(marker_names)
        self._settings = settings
        self.restart()

    def restart(self):
        """Forget the hands' past, as when the body's filter restarts."""
        self._filters = [None, None]

    def __call__(self, hands, fused, markers):
        """One frame's :class:`Hands`, their points low-passed.

        Args:
            hands: the frame's hands, as :class:`HandStream` gives them.
            fused: (J, 3) the frame's fused landmarks.
            markers: (J, 3) the same, filtered: the body the hands go with.
        """
        points = np.array(hands.points, dtype=float)
        for side, wrist in enumerate(self._wrists):
            joints = points[side * JOINTS:(side + 1) * JOINTS]
            if not np.isfinite(joints).all():          # unseen: starts again when seen
                self._filters[side] = None
                continue
            if self._filters[side] is None:
                self._filters[side] = MarkerFilter(JOINTS, self._settings)
            joints[:] = markers[wrist].mean(axis=0) + self._filters[side](joints - fused[wrist].mean(axis=0))
        return hands._replace(points=points)
