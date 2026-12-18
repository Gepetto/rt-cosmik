"""FAH (github.com/noahcao/FAH) as the hand stream's estimator: FAH-S, on its
TensorRT engines, one camera's image at a time.

FAH is imported only when an estimator is built: the rest of the package runs
without it.
"""
import os

#: FAH's model: the small one, which keeps up with the body (about 5 ms per
#: 1280 x 720 image on its TensorRT engines).
MODEL = "fah-s"
#: The size FAH's hand detector runs at, which its engine is built for.
DETECTOR_SIZE = 640


class FAHEstimator:
    """FAH-S's hands in one camera's image: ``estimator(image, K) -> hands``.

    ``image`` is the camera's BGR image, as it came (not undistorted), and ``K``
    its intrinsics. Each hand is FAH's: a dict with ``is_right``, ``score``,
    ``bbox``, ``joints2d`` (21, 2) px in the image and ``joints3d`` (21, 3) m in
    the camera's frame, as :class:`~rtcosmik.hands.stream.HandStream` reads it.

    Args:
        fah_dir: FAH's files (``settings.fah_dir``, scripts/bash/fetch_fah.sh),
            laid out as FAH's own home (``FAH_HOME``): ``weights/`` (``fah-s/``,
            ``shared/``) with the TensorRT engines built for this GPU in
            ``weights/trt/``, and ``sam-3d-body-dinov3/``; MANO (``mano/``)
            is used when there, not needed.

    Raises:
        RuntimeError: FAH is not installed.
        FileNotFoundError: a TensorRT engine is missing: FAH would run without
            it, several times slower.
    """

    def __init__(self, fah_dir):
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

    def __call__(self, image, K):
        return self._model(image, K)
