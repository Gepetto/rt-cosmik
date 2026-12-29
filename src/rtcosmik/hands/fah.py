"""FAH (github.com/noahcao/FAH) as the hand stream's estimator: FAH-S, on its
TensorRT engines, one camera's image at a time.

FAH is imported only when an estimator is built: the rest of the package runs
without it.
"""
import os
from contextlib import nullcontext

import numpy as np

#: FAH's model: the small one, which keeps up with the body (about 5 ms per
#: 1280 x 720 image on its TensorRT engines).
MODEL = "fah-s"
#: The size FAH's hand detector runs at, which its engine is built for.
DETECTOR_SIZE = 640
#: In a worn camera's images, FAH's detector runs once in this many at least; between,
#: each hand's box is where FAH expects it from the image before. Measured on four
#: OakInk2 people, a camera on the head: 4, 10 and 40 give the same hands (18 mm off
#: the motion capture, median) as the detector on every image, in 3.2 ms for 5.8.
DETECT_EVERY = 10
#: FAH's contact head, which tells a hand holding something, runs once in this many
#: of a worn camera's images: 3 ms each time, for an answer smoothed over 0.2 s.
CONTACT_EVERY = 4
#: The smallest box (px a side, in the image) FAH is given from a forearm.
MIN_BOX = 8


class FAHEstimator:
    """FAH-S's hands in one camera's image: ``estimator(image, K, arms) -> hands``.

    ``image`` is the camera's BGR image, as it came (not undistorted), ``K``
    its intrinsics and ``arms`` the person's forearms in it, as
    :class:`~rtcosmik.hands.stream.HandStream` gives them. Each hand is FAH's: a
    dict with ``is_right``, ``score``, ``bbox``, ``joints2d`` (21, 2) px in the
    image and ``joints3d`` (21, 3) m in the camera's frame, as the stream reads it;
    in some of a worn camera's images (:data:`CONTACT_EVERY`) also ``contact_score``,
    how surely it is on an object.

    Args:
        fah_dir: FAH's files (``settings.fah_dir``, scripts/bash/fetch_fah.sh),
            laid out as FAH's own home (``FAH_HOME``): ``weights/`` (``fah-s/``,
            ``shared/``, the first with its contact head, ``contact.pt``) with the
            TensorRT engines built for this GPU in
            ``weights/trt/``, and ``sam-3d-body-dinov3/``; MANO (``mano/``)
            is used when there, not needed.
        boxes: where FAH looks for the hands (``settings.hand_boxes``):
            ``"detector"``, its hand detector, and ``arms`` are not used; or
            ``"body"``, a box at the end of each forearm, by FAH's own rule from
            a body (``fah.body.wrist_rois``: a square centred 0.35 forearm
            beyond the wrist, 0.75 forearm wide), without the detector. FAH
            checks each box's side as it checks its detector's, but finds a
            hand in any box, there or not: the stream gives it only the
            forearms whose hand NLF is sure of. The fingertips are not
            stretched to the detector's outline of the hand, which there is
            none of.

    An image given without forearms (``arms`` None) is a worn camera's, there being
    one at most: its hands are followed from image to image, and sought with the
    detector when two are not (:data:`DETECT_EVERY`). Not on the forearms, seen from
    their end: on OakInk2's eight people the hand in their box was right in 68 %
    of the images, for 90 % with the detector.

    Raises:
        RuntimeError: FAH is not installed.
        FileNotFoundError: a TensorRT engine is missing: FAH would run without
            it, several times slower; or the contact head is.
    """

    def __init__(self, fah_dir, boxes="detector"):
        try:
            import fah
        except ImportError as error:
            raise RuntimeError("hand_estimator = 'fah' needs FAH (github.com/noahcao/FAH), "
                               "which is not installed") from error
        weights = os.path.join(fah_dir, "weights")
        engines = os.path.join(weights, "trt")
        for engine in (f"{MODEL}-pose-fp16.engine", f"detector-{DETECTOR_SIZE}-fp16.engine"):
            if not os.path.isfile(os.path.join(engines, engine)):
                raise FileNotFoundError(f"FAH's TensorRT engine {engine} is not in {engines}: "
                                        f"scripts/bash/fetch_fah.sh builds it on this GPU")
        contact = os.path.join(weights, MODEL, "contact.pt")
        if not os.path.isfile(contact):
            raise FileNotFoundError(f"FAH's contact head {contact} is missing: "
                                    f"scripts/bash/fetch_fah.sh fetches it")
        mano = os.path.join(fah_dir, "mano")
        # Image mode: no state from one call to the next, so one model serves
        # every camera. Joints only: no mesh, nor FAH's MANO head.
        self._model = fah.load(MODEL, mode="image", weights=weights,
                               sam3d=os.path.join(fah_dir, "sam-3d-body-dinov3"),
                               trt_dir=engines, det_size=DETECTOR_SIZE, mesh="none",
                               mano_head=False, mano_dir=mano if os.path.isdir(mano) else None,
                               contact=True)
        self._contact = _Contact(self._model.method.est)
        self._worn_images = 0
        self._followed = _Followed(self._model.method.detector)
        self._forearms = None
        if boxes == "body":
            from fah.body import wrist_rois
            self._wrist_rois = wrist_rois
            # FAH reads its boxes from its schedule instead of its detector when
            # it has one (bench/methods/fah.py, FAHMethod._verified, at the pinned
            # commit): the boxes of the call in hand.
            self._forearms = _Boxes()
            self._model.method.schedule = self._forearms

    def __call__(self, image, K, arms=()):
        method = self._model.method
        if arms is None:
            # FAH keeps the hands of the last image it saw, a fixed camera's here.
            method.schedule, method.prev = self._followed, self._followed.hands
            with self._contact if self._worn_images % CONTACT_EVERY == 0 else nullcontext():
                hands = self._model(image, K)
            self._worn_images += 1
            self._followed.hands = method.prev
            return hands
        method.schedule = self._forearms
        if self._forearms is None:
            return self._model(image, K)
        rois = self._wrist_rois(arms, hw=image.shape[:2])
        # A forearm pointing out of the image leaves its box (nearly) empty.
        inside = np.minimum(rois[:, 2] - rois[:, 0], rois[:, 3] - rois[:, 1]) >= MIN_BOX
        if not inside.any():
            return []
        self._forearms.boxes = rois[inside]
        self._forearms.is_right = np.array([bool(arm["is_right"]) for arm in arms])[inside]
        return self._model(image, K)


class _Contact:
    """FAH's contact head, run only within ``with``. FAH replays its network from GPU
    graphs that hold what ran when they were recorded: one set with it, one without.

    Args:
        estimator: FAH's (``fah.estimator.HandEstimator``, at the pinned commit).
    """

    def __init__(self, estimator):
        self._estimator, self._head = estimator, estimator.model.keypoint_head
        self._with = estimator.graphed
        self._without = type(self._with)(estimator._forward)
        mano = os.path.join(os.environ.get("MANO_DIR", "data/mano"), "MANO_RIGHT.pkl")
        if not os.path.isfile(mano):
            # FAH also tells which fingers are in contact, by MANO's: not used here, any will do.
            estimator.contact_groups = np.arange(self._head.n_vert) % 6
        self.__exit__()

    def __enter__(self):
        self._head.contact_on, self._estimator.graphed = True, self._with

    def __exit__(self, *_):
        self._head.contact_on, self._estimator.graphed = False, self._without


class _Boxes:
    """FAH's box schedule, giving the boxes it holds in place of the detector's."""

    boxes = is_right = None

    def __call__(self, image, previous):
        return self.boxes, np.ones(len(self.boxes), dtype=np.float32), self.is_right

    def reset(self):
        pass


class _Followed:
    """FAH's box schedule for the images of one camera: the boxes where it expects the
    hands of the image before, or the ``detector``'s (:data:`DETECT_EVERY`)."""

    def __init__(self, detector):
        self.hands = []         # the last image's, as FAH keeps them
        self._detector = detector
        self._since = 0         # images since the detector ran

    def __call__(self, image, previous):
        height, width = image.shape[:2]
        boxes = np.clip(np.array([hand["pred_box"] for hand in previous], dtype=np.float32).reshape(-1, 4),
                        0, np.array([width - 1, height - 1] * 2, dtype=np.float32))
        inside = np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]) >= MIN_BOX
        self._since += 1
        if inside.sum() < 2 or self._since >= DETECT_EVERY:
            self._since = 0
            return self._detector(image)
        return (boxes[inside], np.array([hand["det_score"] for hand in previous], dtype=np.float32)[inside],
                np.array([bool(hand["is_right"]) for hand in previous])[inside])

    def reset(self):
        pass
