"""FAH (github.com/noahcao/FAH) as the hand stream's estimator: FAH-S, on its
TensorRT engines, one camera's image at a time.

FAH is imported only when an estimator is built: the rest of the package runs
without it.
"""
import os

import numpy as np

#: FAH's model: the small one, which keeps up with the body (about 5 ms per
#: 1280 x 720 image on its TensorRT engines).
MODEL = "fah-s"
#: The size FAH's hand detector runs at, which its engine is built for.
DETECTOR_SIZE = 640
#: The smallest box (px a side, in the image) FAH is given from a forearm.
MIN_BOX = 8


class FAHEstimator:
    """FAH-S's hands in one camera's image: ``estimator(image, K, arms) -> hands``.

    ``image`` is the camera's BGR image, as it came (not undistorted), ``K``
    its intrinsics and ``arms`` the person's forearms in it, as
    :class:`~rtcosmik.hands.stream.HandStream` gives them. Each hand is FAH's: a
    dict with ``is_right``, ``score``, ``bbox``, ``joints2d`` (21, 2) px in the
    image and ``joints3d`` (21, 3) m in the camera's frame, as the stream reads it.

    Args:
        fah_dir: FAH's files (``settings.fah_dir``, scripts/bash/fetch_fah.sh),
            laid out as FAH's own home (``FAH_HOME``): ``weights/`` (``fah-s/``,
            ``shared/``) with the TensorRT engines built for this GPU in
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
            none of. An image given without forearms (``arms`` None: a worn
            camera's) is looked at with the detector all the same: from the
            head, a forearm is seen from its end, and on OakInk2's eight people
            the hand in its box was right in 68 % of the images, for 90 % with
            the detector.

    Raises:
        RuntimeError: FAH is not installed.
        FileNotFoundError: a TensorRT engine is missing: FAH would run without
            it, several times slower.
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
        mano = os.path.join(fah_dir, "mano")
        # Image mode: no state from one call to the next, so one model serves
        # every camera. Joints only: no mesh, nor FAH's MANO head.
        self._model = fah.load(MODEL, mode="image", weights=weights,
                               sam3d=os.path.join(fah_dir, "sam-3d-body-dinov3"),
                               trt_dir=engines, det_size=DETECTOR_SIZE, mesh="none",
                               mano_head=False, mano_dir=mano if os.path.isdir(mano) else None)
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
        if self._forearms is None:
            return self._model(image, K)
        self._model.method.schedule = None if arms is None else self._forearms
        if arms is None:
            return self._model(image, K)
        rois = self._wrist_rois([dict(arm, length=float(np.linalg.norm(
            np.asarray(arm["wrist"]) - np.asarray(arm["elbow"])))) for arm in arms], hw=image.shape[:2])
        # A forearm pointing out of the image leaves its box (nearly) empty.
        inside = np.minimum(rois[:, 2] - rois[:, 0], rois[:, 3] - rois[:, 1]) >= MIN_BOX
        if not inside.any():
            return []
        self._forearms.boxes = rois[inside]
        self._forearms.is_right = np.array([bool(arm["is_right"]) for arm in arms])[inside]
        return self._model(image, K)


class _Boxes:
    """FAH's box schedule, giving the boxes it holds in place of the detector's."""

    boxes = is_right = None

    def __call__(self, image, previous):
        return self.boxes, np.ones(len(self.boxes), dtype=np.float32), self.is_right

    def reset(self):
        pass
