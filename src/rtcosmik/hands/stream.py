"""The tracked person's hands, from a hand estimator run on each camera's image.

:class:`HandStream` takes the hands an estimator (FAH) finds in each view and
makes them the tracked person's right and left hands in the world frame: 21
joints each (:data:`HAND_MARKERS`), with how many views saw each hand and how
well those views agree. :class:`HandFilter` low-passes them as the body's
landmarks are, in step with them.
"""
import copy
import logging
from typing import NamedTuple, Optional

import cv2
import numpy as np

from rtcosmik.filtering.iir import MarkerFilter
from rtcosmik.hands.touch import NO_TOUCH, TouchDetector

LOGGER = logging.getLogger(__name__)

#: The hand estimator's 21 joints per hand, in its (OpenPose) order: the wrist,
#: then each digit from the palm (1) to the tip (4); the right hand, then the left.
FINGERS = ("THUMB", "INDEX", "MIDDLE", "RING", "PINKY")
HAND_MARKERS = tuple(name for side in "RL" for name in
                     [f"{side}HAND_WRIST"] + [f"{side}{finger}{k}" for finger in FINGERS
                                              for k in range(1, 5)])
JOINTS = 21
#: How much more the hands' One-Euro cutoff rises with speed than the body's
#: (``one_euro_beta``): a finger travels little, so slowly even when it bends fast. Of a
#: finger to and fro three times a second it keeps 85 %, against 75 % at the body's and
#: 41 % each joint on its own (a lab recording). What the hand trembles by does not count
#: (:data:`~rtcosmik.filtering.one_euro.TREMBLE_WEIGHT`).
HAND_BETA = 2.0
#: The joints a hand's length is measured along: the wrist, the middle finger's.
_LENGTH = [0, 9, 10, 11, 12]
#: How far a hand's wrist may be from the tracked person's wrist, to be theirs:
#: farther, it is someone else's. In a fixed camera's image, in the hand's own box
#: sizes; for a worn camera, in space, in the hand's own lengths.
SIDE_GATE = 2.0
#: The most uncertainty NLF may give a hand in a view (m, the mean of its THU,
#: MID and PIN landmarks there) for the estimator to be given its forearm: a
#: view NLF is less sure of does not see the hand (hidden, out of the image),
#: and FAH, given the box at the end of the forearm, would find one there all
#: the same. Measured on a lab recording of two cameras (1603 frames): set on its
#: first half (0.127) to keep 95 % of the hands FAH's detector found there, it
#: kept all of those of the second half and left out 63 % of the forearms
#: whose hand the detector did not find.
HAND_SEEN = 0.125
#: Nearer than this (m), that limit grows as the distance shrinks, as NLF's
#: uncertainty does. On a lab recording of two cameras 1.1-3 m away (1901 frames),
#: the hands both views saw nearer than 1.4 m were kept 44 % of the time without it.
HAND_SEEN_FROM = 2.5
#: A view whose hand is turned this far (deg) from the others counts a quarter in
#: the hand's shape: FAH finds a hand in any box it is given, and where something
#: hides it, one turned any way, as sure of it as of a good one.
TURNED = 15.0
#: The hand of the previous frames is one of those others: with two views, it
#: tells which is wrong. It also counts itself, this much of a view, and so stays
#: a moment when no view agrees with it. Forgotten with this time constant (s).
PAST_SHARE = 0.1
PAST = 0.3


class Hands(NamedTuple):
    """One frame's hands.

    ``points``: (42, 3) in the world frame, the right hand's 21 joints then the
    left's (:data:`HAND_MARKERS`), NaN for a hand no view saw. ``views``: (2,)
    how many views saw the right and the left hand. ``err_px``: (2,) the mean
    distance, in pixels, between where those views saw each hand's joints and
    where its joints land in them; NaN for a hand fewer than two views saw.
    ``shift``: (J, 3) what to add to the fused body landmarks for the body to be
    on these hands (:class:`~rtcosmik.hands.placement.BodyPlacement`), None to
    leave them. ``in_worn``: every hand found in the worn camera's image, its (21, 2)
    joints there (px). ``touches``: which finger the right and the left thumb touch
    (:class:`~rtcosmik.hands.touch.Touch`), told from the worn camera's image only.
    """
    points: np.ndarray
    views: np.ndarray
    err_px: np.ndarray
    shift: Optional[np.ndarray] = None
    in_worn: tuple = ()
    touches: tuple = (NO_TOUCH, NO_TOUCH)


def _side_landmarks(marker_names, joint="wrist", suffixes=("WRI", "MWRI")):
    """Each side's (right, left) landmarks of ``joint``, as indices into
    ``marker_names``: a wrist or an elbow is the midpoint of its two.

    Raises:
        ValueError: ``marker_names`` lacks one; the error names it.
    """
    pairs = [[side + name for name in suffixes] for side in "RL"]
    lacking = [name for pair in pairs for name in pair if name not in marker_names]
    if lacking:
        raise ValueError(f"hands need the {joint} landmarks {sum(pairs, [])}; "
                         f"marker_names lacks {', '.join(lacking)}")
    return [[list(marker_names).index(name) for name in pair] for pair in pairs]


def _turn(a, b):
    """The rotation (deg) between two sets of the same points, (n, 3)."""
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    U, _, Vt = np.linalg.svd(a.T @ b)
    rotation = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return np.degrees(np.arccos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)))


def _other_reading(hand):
    """``hand`` read as the other side's: from one image, a right hand facing
    the camera looks like a left hand facing away, and the estimator may take
    one for the other. The same joints in the image, each on its ray from the
    camera, their depths reflected about the wrist's: the hand turned the other
    way round. Measured on COMFI (6 trials, 4 cameras): FAH took 23 % of the
    hands for the other one, their pronation then 98-127 deg (median) from the
    mocap's; read so, 18-23 deg, as FAH run again with the right side (22-27)."""
    joints = np.asarray(hand["joints3d"], dtype=float)
    depth = 2 * joints[0, 2] - joints[:, 2]
    return dict(hand, is_right=not bool(hand["is_right"]),
                joints3d=np.c_[joints[:, :2] / joints[:, 2:] * depth[:, None], depth])


#: How well the estimator tells how far a hand is (one sigma, as a share of that
#: distance): 0.95 to 1.02 of it, give or take 4 %, at 0.3 to 1.8 m on OakInk2's
#: eight people. A centimetre from a worn camera, a decimetre from a fixed one.
OWN_DEPTH = 0.04
#: And how well the body tells it, once on its hands (m, one sigma).
BODY_DEPTH = 0.03


class HandStream:
    """The tracked person's hands, frame by frame.

    Args:
        calibration: the rig's :class:`~rtcosmik.calibration.Calibration`.
        marker_names: the body landmarks the front end gives, in order.
        estimator: a callable ``(image, K, arms) -> hands`` for one camera's
            image and intrinsics, each hand a mapping with ``is_right``,
            ``score``, ``bbox`` (x0, y0, x1, y1 px), ``joints2d`` (21, 2) px in
            the image and ``joints3d`` (21, 3) m in the camera's frame, as FAH
            gives them; in some of a worn camera's images also ``contact_score``, how surely
            the hand is on an object (0 to 1). ``arms``: the person's forearms in that image, where it
            may look for the hands: per side (right, then left) a mapping with
            ``is_right``, ``wrist`` and ``elbow`` (px in the image as the lens
            bent it; the midpoints of the two landmarks of each) and ``length``
            (px, what it would measure held across the view at the wrist's
            distance: pointing at the camera, it is short in the image, its hand
            is not); a forearm
            whose hand NLF is unsure of in that view (:data:`HAND_SEEN`) is left
            out. A front end without uncertainties leaves none out. None for a
            worn camera's image: the estimator then looks for the hands itself.
        placement: a callable ``(seen, fused_points, advance, calibration) -> shift``, as
            :class:`~rtcosmik.hands.placement.BodyPlacement` is: moves the body
            onto the hands (``Hands.shift``), which are then placed at the
            wrists of the moved body. None: the body stays.
        fs: the cameras' frame rate.
        length: the person's hand, from the wrist to the middle finger's tip
            joint after joint (m): a hand the estimator draws smaller is given
            that size. None: the estimator's size.
    """

    def __init__(self, calibration, marker_names, estimator, placement=None, fs=40.0, length=None):
        self._rig = calibration
        self._use(calibration)
        self.estimator = estimator
        self.placement = placement
        # The body's last move, the mean of its landmarks': one hand found then
        # helps find the other in a worn camera's image.
        self._moved = 0.0
        self._wrists = _side_landmarks(marker_names)
        self._elbows = _side_landmarks(marker_names, "elbow", ("ELB", "MELB"))
        self._hands = _side_landmarks(marker_names, "hand", ("THU", "MID", "PIN"))
        self._said_no_images = False
        self._fs = fs
        self._length = length
        # Each side's last hand, its trust and how recent it is (_shape).
        self._past = [None, None]
        self._touches = [TouchDetector(), TouchDetector()]

    def _use(self, calibration):
        """The cameras of the frame in hand: the rig's, and the worn one if any."""
        self.calibration = calibration
        self._distortions = (calibration.distortions if calibration.distortions is not None
                             else [np.zeros(5)] * calibration.num_cameras)

    def __call__(self, frames, views, fused_points, offline=(), advance=1, worn=None,
                 locate=None):
        """The :class:`Hands` of one frame set.

        Args:
            frames: one image per camera, in calibration order; None when the
                landmarks come without images (replayed from files): no camera
                then sees a hand.
            views: the front end's :class:`~rtcosmik.front_end.views.Views` of them.
            fused_points: the fused body landmarks, (J, 3) in the world frame.
            offline: the cameras that gave no image.
            advance: the camera frames since the previous call.
            worn: the image of a camera the person wears, with its pose
                (:class:`~rtcosmik.calibration.worn_camera.WornView`), or None:
                one more view of the hands. It sees no body: the fused one, where
                it lands in that image, tells whose hands are there and which.
            locate: a function that gives ``worn`` with its pose, called once the hands are
                found in all the images: the camera can be located meanwhile. None:
                ``worn`` has it, and without one its image is not looked at.
        """
        cameras = self._rig.num_cameras
        if frames is None:
            if not self._said_no_images:
                LOGGER.warning("[HANDS] the frames come without images: no hands are estimated")
                self._said_no_images = True
            offline = range(cameras)
        seen = [{} for _ in range(cameras)]
        for c in range(cameras):
            # A view that did not see the person has no wrist to tell whose
            # hands it sees: they may be someone else's. Not run at all.
            if c in offline or views.keypoints[c] is None:
                continue
            hands = self.estimator(frames[c], self.calibration.intrinsics[c], self._arms(
                c, views.keypoints[c], views.poses3d[c],
                None if views.uncertainties is None else views.uncertainties[c]))
            seen[c] = self._sides(hands, self._apart(c, hands, views.keypoints[c]))
        in_worn = ()
        if worn is not None and (worn.pose is not None or locate is not None):
            hands = self.estimator(worn.image, worn.camera_matrix, None)
            in_worn = tuple(hand["joints2d"] for hand in hands)
            worn = worn if locate is None else locate()
        if worn is None or worn.pose is None:
            self._use(self._rig)
        else:
            self._use(self._rig.with_camera(worn.camera_matrix, worn.dist_coeffs, worn.pose))
            seen.append(self._sides(hands, self._apart_in_space(cameras, hands,
                                                                fused_points + self._moved)))
            cameras += 1
        shift = None
        if self.placement is not None:
            shift = self.placement(seen, fused_points, advance, self.calibration)
            self._moved = shift.mean(axis=0)
            fused_points = fused_points + shift
        faded = np.exp(-advance / (self._fs * PAST))
        self._past = [past and (past[0], past[1] * faded, past[2] * faded) for past in self._past]
        points = np.full((2 * JOINTS, 3), np.nan)
        counts = np.zeros(2, dtype=int)
        err_px = np.full(2, np.nan)
        worn_sides = seen[self._rig.num_cameras] if cameras > self._rig.num_cameras else {}
        touches = tuple(touch(worn_sides.get(side), advance / self._fs)
                        for side, touch in enumerate(self._touches))
        for side in range(2):
            observed = {c: seen[c][side] for c in range(cameras) if side in seen[c]}
            counts[side] = len(observed)
            if not observed:
                continue
            weights, shape = self._shape(side, observed)
            joints = self._place(observed, weights, fused_points[self._wrists[side]]) + shape
            if len(observed) >= 2:
                err_px[side] = np.mean([np.linalg.norm(self._project(c, joints) - np.asarray(
                    hand["joints2d"], dtype=float), axis=1).mean() for c, hand in observed.items()])
            points[side * JOINTS:(side + 1) * JOINTS] = joints
        return Hands(points, counts, err_px, shift, in_worn, touches)

    def _arms(self, camera, body, pose, uncertainty=None):
        """The forearms in camera ``camera``'s image (``body``: the front end's
        (J, 2) pixels, on the ideal pinhole; ``pose``: its (J, 3) landmarks in
        that camera's frame, m), through its lens, of the hands
        that view sees (``uncertainty``: the front end's (J,) of it; None: all
        of them): see :class:`HandStream`'s ``estimator``."""
        body = np.asarray(body, dtype=float)
        K = np.asarray(self.calibration.intrinsics[camera], dtype=float)
        ends = np.array([body[landmarks].mean(axis=0) for side in range(2)
                         for landmarks in (self._wrists[side], self._elbows[side])])
        rays = np.c_[(ends - K[:2, 2]) / [K[0, 0], K[1, 1]], np.ones(len(ends))]
        pixels, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K,
                                      np.asarray(self._distortions[camera], dtype=float))
        pixels = pixels[:, 0, :]
        pose = np.asarray(pose, dtype=float)
        arms = []
        for side in range(2):
            wrist, elbow = (pose[pair[side]].mean(axis=0) for pair in (self._wrists, self._elbows))
            if uncertainty is not None:
                unsure = np.asarray(uncertainty, dtype=float)[self._hands[side]].mean()
                if unsure > HAND_SEEN * max(1.0, HAND_SEEN_FROM / np.linalg.norm(wrist)):
                    continue
            length = (K[0, 0] + K[1, 1]) / 2 * np.linalg.norm(wrist - elbow) / wrist[2]
            arms.append({"is_right": side == 0, "wrist": pixels[2 * side],
                         "elbow": pixels[2 * side + 1], "length": length})
        return arms

    def _apart(self, camera, hands, body):
        """How far each hand of ``camera``'s image is from the body's two wrists there
        (``body``: the front end's (J, 2) pixels), in the hand's own box sizes: (n, 2)."""
        if not hands:
            return np.empty((0, 2))
        K = np.asarray(self.calibration.intrinsics[camera], dtype=float)
        # The front end's pixels are on the ideal pinhole: so are these.
        wrists = cv2.undistortPoints(
            np.array([hand["joints2d"][0] for hand in hands], dtype=float).reshape(-1, 1, 2), K,
            np.asarray(self._distortions[camera], dtype=float), P=K)[:, 0, :]
        body = np.asarray(body, dtype=float)
        sizes = [max(hand["bbox"][2] - hand["bbox"][0], hand["bbox"][3] - hand["bbox"][1], 1.0)
                 for hand in hands]
        return np.array([[np.linalg.norm(wrist - body[own].mean(axis=0)) / size for own in self._wrists]
                         for wrist, size in zip(wrists, sizes)])

    def _apart_in_space(self, camera, hands, points):
        """The same for the worn ``camera``, which has the hands within reach: in space,
        where the estimator puts them, in the hand's own lengths. In its image, a body
        placed a decimetre off (``points``, in the world) has its wrists anywhere."""
        if not hands:
            return np.empty((0, 2))
        joints = [np.asarray(hand["joints3d"], dtype=float) for hand in hands]
        wrists = self._to_world(camera, np.array([hand[0] for hand in joints]))
        lengths = [np.linalg.norm(np.diff(hand[_LENGTH], axis=0), axis=1).sum() for hand in joints]
        apart = np.array([[np.linalg.norm(wrist - points[own].mean(axis=0)) / length for own in self._wrists]
                          for wrist, length in zip(wrists, lengths)])
        return np.where(np.isfinite(apart), apart, np.inf)          # a wrist not known

    def _sides(self, hands, apart):
        """A camera's hands, each given to the side of the nearest body wrist (``apart``: how
        far each is from the right and the left one, in its own sizes), one hand
        per side: ``{side: hand}``, 0 right, 1 left. A hand farther than
        :data:`SIDE_GATE` from both wrists is someone else's.
        The estimator's own side only breaks ties; a hand it took for the other
        one is read as the hand of its wrist (:func:`_other_reading`)."""
        pairs = [(distance + 1e-3 * (bool(hands[i]["is_right"]) != (side == 0)), i, side)
                 for i, distances in enumerate(apart) for side, distance in enumerate(distances)]
        sides, taken = {}, set()
        for cost, i, side in sorted(pairs):
            if side not in sides and i not in taken and cost <= SIDE_GATE:
                same = bool(hands[i]["is_right"]) == (side == 0)
                sides[side] = hands[i] if same else _other_reading(hands[i])
                taken.add(i)
        return sides

    def _shape(self, side, observed):
        """The ``side`` hand the views in ``observed`` (``{camera: hand}``) saw:
        what each view weighs, and the hand's 21 joints from its wrist, turned
        into the world.

        The shape is the estimator's, each view's averaged by its weight: the
        estimator's score, less the smaller it sees the hand, and less the more
        its hand is turned (:data:`TURNED`) from the other views' and from the last frames' (the median of these
        turns). Those last frames count too (:data:`PAST_SHARE`), as far as they
        are to be trusted: as the views agreed with them, fading (:data:`PAST`).

        It is no smaller than the person's (``length``). The estimator draws a
        small, distant hand too small: 15 cm long on COMFI and on a lab
        recording, where the person's height gives 16 to 18; given that length,
        the lab recording's is 2.6 px from where the views saw it, for 4.2 px.
        It draws a larger one as long as it is, within 4 % (OakInk2, SHOW3D),
        nearer than the height tells on OakInk2: that one keeps its size.
        """
        world_R = np.asarray(self.calibration.world_R, dtype=float).reshape(3, 3)
        shapes = []
        for camera, hand in observed.items():
            joints = np.asarray(hand["joints3d"], dtype=float)
            to_camera = np.asarray(self.calibration.projections[camera], dtype=float)[:, :3] @ world_R.T
            shapes.append((joints - joints[0]) @ to_camera)
        last, trust, recent = self._past[side] or (None, 0.0, 0.0)
        agreement = []
        for i, shape in enumerate(shapes):
            others = shapes[:i] + shapes[i + 1:] + ([last] if recent > 0.05 else [])
            turned = np.median([_turn(shape, other) for other in others]) if others else 0.0
            agreement.append(1.0 / (1.0 + (turned / TURNED) ** 2) ** 2)
        weights = [max(float(hand["score"]), 1e-3) * k for hand, k in zip(observed.values(), agreement)]
        # A camera that sees the hand larger tells more of it: the largest counts one.
        scales = [float(np.asarray(self.calibration.intrinsics[camera])[0, 0]) / hand["joints3d"][0][2]
                  for camera, hand in observed.items()]
        weights = [weight * scale / max(scales) for weight, scale in zip(weights, scales)]
        if last is None:
            # A first hand is trusted once the next frame agrees with it.
            shape, trust = np.average(shapes, axis=0, weights=weights), 0.0
        else:
            shape = np.average(shapes + [last], axis=0, weights=weights + [PAST_SHARE * trust])
            trust = max(trust, *agreement)
        self._past[side] = (shape, trust, 1.0)
        if self._length is not None:
            own = np.linalg.norm(np.diff(shape[_LENGTH], axis=0), axis=1).sum()
            shape = shape * max(1.0, self._length / own)
        return weights, shape

    def _place(self, observed, weights, body_wrist):
        """Where the wrist of a hand the views in ``observed`` saw is, in the world.

        Where those views saw it in their images, at the body's depth: in each
        camera, on the ray through the estimator's wrist, as deep as the body's
        wrist (the midpoint of ``body_wrist``, the side's two fused wrist
        landmarks); averaged by their ``weights`` (:meth:`_shape`). In a worn
        camera, the estimator's own depth counts more: it is within a centimetre
        or two there (:data:`OWN_DEPTH`), and as many of the body's would open or
        close the hand in its image. The estimator's depth of a hand far away is
        off by a decimetre, and joints two views triangulate move in depth along their
        epipolar lines, unseen in how well the views agree: the fingers
        stretched. NaN when the body's wrist was not fused.
        """
        body = np.asarray(body_wrist, dtype=float).mean(axis=0)
        wrists = []
        for camera, hand in observed.items():
            ray = cv2.undistortPoints(
                np.asarray(hand["joints2d"][0], dtype=float).reshape(1, 1, 2),
                np.asarray(self.calibration.intrinsics[camera], dtype=float),
                np.asarray(self._distortions[camera], dtype=float))[0, 0]
            depth = self._in_camera(camera, body[None])[0, 2]
            if camera >= self._rig.num_cameras:
                own = float(hand["joints3d"][0][2])
                trust = BODY_DEPTH ** 2 / (BODY_DEPTH ** 2 + (OWN_DEPTH * own) ** 2)
                depth = (1 - trust) * depth + trust * own
            wrists.append(self._to_world(camera, np.append(ray, 1.0)[None] * depth)[0])
        return np.average(wrists, axis=0, weights=weights)

    def _in_camera(self, camera, world):
        """``world`` points in ``camera``'s frame."""
        calibration = self.calibration
        reference = (world - np.asarray(calibration.world_T).reshape(3)) @ np.asarray(
            calibration.world_R).reshape(3, 3)
        P = np.asarray(calibration.projections[camera])
        return reference @ P[:, :3].T + P[:, 3]

    def _to_world(self, camera, points):
        """``camera``-frame ``points`` in the world."""
        calibration = self.calibration
        P = np.asarray(calibration.projections[camera], dtype=float)
        reference = (points - P[:, 3]) @ P[:, :3]
        return reference @ np.asarray(calibration.world_R, dtype=float).reshape(3, 3).T + np.asarray(
            calibration.world_T, dtype=float).reshape(3)

    def _project(self, camera, world):
        """Where ``world`` points land in ``camera``'s image, through its lens."""
        pixels, _ = cv2.projectPoints(self._in_camera(camera, world), np.zeros(3), np.zeros(3),
                                      np.asarray(self.calibration.intrinsics[camera], dtype=float),
                                      np.asarray(self._distortions[camera], dtype=float))
        return pixels[:, 0, :]


class HandFilter:
    """The hands, low-passed as the body's landmarks are, and in step with them.

    The body's landmarks go through a :class:`~rtcosmik.filtering.iir.MarkerFilter`
    before they are written, drawn and fitted, and lag the person by its delay:
    hands that did not would lead the body. Each hand is placed at its side's
    filtered wrist (the midpoint of the two filtered wrist landmarks), plus its
    own offset from the fused wrist through a filter of the same settings,
    started on the frame the hand is seen again. With the Butterworth filter,
    linear, that is the hand filtered as the body is; the One-Euro filter (the
    default) smooths the offset, slower than the body, harder, and all of a hand's
    joints alike, by the fastest (:data:`HAND_BETA`): a finger keeps up when it
    moves fast. Either way a hand seen again is in step with the body from its first
    frame back.

    Args:
        marker_names: the body landmarks, in order, the wrists among them.
        settings: the filter's settings, the body's.
    """

    def __init__(self, marker_names, settings):
        self._wrists = _side_landmarks(marker_names)
        self._settings = copy.copy(settings)
        if settings.filter_type == "one_euro":
            self._settings.one_euro_beta = HAND_BETA * settings.one_euro_beta
        self.restart()

    def restart(self):
        """Forget the hands' past, as when the body's filter restarts."""
        self._filters = [None, None]

    def __call__(self, hands, fused, markers, advance=1):
        """One frame's :class:`Hands`, their points low-passed.

        Args:
            hands: the frame's hands, as :class:`HandStream` gives them.
            fused: (J, 3) the frame's fused landmarks.
            markers: (J, 3) the same, filtered: the body the hands go with.
            advance: the camera frames since the previous call, as the body's
                filter takes them (:class:`~rtcosmik.filtering.iir.MarkerFilter`).
        """
        points = np.array(hands.points, dtype=float)
        for side, wrist in enumerate(self._wrists):
            joints = points[side * JOINTS:(side + 1) * JOINTS]
            if not np.isfinite(joints).all():          # unseen: starts again when seen
                self._filters[side] = None
                continue
            if self._filters[side] is None:
                self._filters[side] = MarkerFilter(JOINTS, self._settings, together=True)
            joints[:] = markers[wrist].mean(axis=0) + self._filters[side](
                joints - fused[wrist].mean(axis=0), advance)
        return hands._replace(points=points)
