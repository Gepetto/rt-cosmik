"""Landmarks an offline pose estimator computed beforehand, replayed as a front end.

An estimator too slow to run in the loop, or whose dependencies cannot share
RT-COSMIK's environment, exports each camera's landmarks once
(:func:`write_landmarks`). An offline run then replays them
(``run_pipeline.py --landmarks DIR``) through the same fusion, filter and
inverse kinematics as NLF's (docs/howto/pose-estimator.md).

One file per camera, ``camera_<id>.npz``, ``<id>`` as in ``--cameras``:

- ``landmarks``: (F, J, 3), metres, in that camera's frame (x right, y down,
  z forward); row f is frame f of the camera's video, column j the landmark
  ``marker_names[j]``. NaN for a landmark the estimator did not give.
- ``valid``: (F,) bool, the frames in which the camera saw the person.
- ``marker_names``: (J,) the landmarks, which must be ``settings.marker_names``.
- ``estimator``: what computed them (name, model, version), for run_info.json.
- ``pixels`` (optional): (F, J, 2), their image positions.
- ``uncertainties`` (optional): (F, J), one per landmark; when every camera's
  file has them, ``fusion = "invvar"`` weights the views by them.
"""
import logging
from pathlib import Path

import numpy as np

from rtcosmik.front_end.views import Views

LOGGER = logging.getLogger(__name__)

#: One camera's file, in the directory given to ``--landmarks``.
FILE = "camera_{}.npz"
REQUIRED = ("landmarks", "valid", "marker_names", "estimator")


def write_landmarks(directory, camera, landmarks, valid, marker_names, estimator,
                    pixels=None, uncertainties=None):
    """Write one camera's landmarks for :class:`PrecomputedFrontEnd`; returns the file's path.

    Raises:
        ValueError: the arrays' shapes disagree.
    """
    arrays = {"landmarks": np.asarray(landmarks, dtype=np.float32),
              "valid": np.asarray(valid, dtype=bool),
              "marker_names": np.asarray([str(name) for name in marker_names]),
              "estimator": np.asarray(str(estimator))}
    if pixels is not None:
        arrays["pixels"] = np.asarray(pixels, dtype=np.float32)
    if uncertainties is not None:
        arrays["uncertainties"] = np.asarray(uncertainties, dtype=float)
    _check(arrays, f"camera {camera}'s landmarks")
    path = Path(directory) / FILE.format(camera)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    return path


def read_landmarks(path):
    """One camera's file as a dict of arrays, checked like :func:`write_landmarks` checks.

    Raises:
        ValueError: an array is missing, or the shapes disagree.
    """
    with np.load(path) as data:
        arrays = {key: data[key] for key in data.files}
    _check(arrays, path)
    return arrays


def _check(arrays, source):
    missing = [key for key in REQUIRED if key not in arrays]
    if missing:
        raise ValueError(f"{source} lacks {', '.join(missing)}")
    landmarks = arrays["landmarks"]
    if landmarks.ndim != 3 or landmarks.shape[2] != 3:
        raise ValueError(f"{source}: landmarks is {landmarks.shape}, expected (frames, J, 3)")
    frames, count = landmarks.shape[:2]
    expected = {"valid": (frames,), "marker_names": (count,),
                "pixels": (frames, count, 2), "uncertainties": (frames, count)}
    for key, shape in expected.items():
        if key in arrays and arrays[key].shape != shape:
            raise ValueError(f"{source}: {key} is {arrays[key].shape}, expected {shape}")


class PrecomputedFrontEnd:
    """Replays the landmark files of one run, one frame set per call.

    Args:
        settings: the loaded settings; the files must hold its ``marker_names``,
            in that order.
        calibration: the rig's ``Calibration``, its cameras in the order of
            ``cameras``. Its intrinsics, when given, place a file without
            ``pixels`` in the image.
        directory: the folder of the files.
        cameras: the camera ids, in calibration order (``--cameras``).

    Raises:
        FileNotFoundError: a camera has no file.
        ValueError: a file is malformed or holds other landmarks than
            ``settings.marker_names``, or the cameras' files hold different
            numbers of frames.
    """

    def __init__(self, settings, calibration, directory, cameras):
        directory = Path(directory)
        self._files = []
        for camera in cameras:
            path = directory / FILE.format(camera)
            if not path.is_file():
                raise FileNotFoundError(f"no landmarks for camera {camera}: {path} does not exist")
            arrays = read_landmarks(path)
            names = [str(name) for name in arrays["marker_names"]]
            if names != list(settings.marker_names):
                raise ValueError(f"{path} holds other landmarks than settings.marker_names "
                                 f"({len(names)} from {names[:3]}, expected "
                                 f"{len(settings.marker_names)} from {list(settings.marker_names)[:3]})")
            self._files.append(arrays)
        counts = [len(arrays["landmarks"]) for arrays in self._files]
        if len(set(counts)) != 1:
            raise ValueError(f"the cameras' files in {directory} hold different numbers of frames: "
                             f"{dict(zip(cameras, counts))}")
        self.frames = counts[0]
        self.estimator = "; ".join(sorted({str(arrays["estimator"]) for arrays in self._files}))
        self.directory = directory
        self._intrinsics = getattr(calibration, "intrinsics", None)
        self._uncertain = all("uncertainties" in arrays for arrays in self._files)
        self._frame = 0
        LOGGER.info("[INFO] Landmarks of %s, replayed from %s (%d frames)",
                    self.estimator, directory, self.frames)
        if settings.fusion == "invvar" and not self._uncertain:
            LOGGER.info("[INFO] fusion 'invvar': these landmarks come without uncertainties, "
                        "so the views are weighted equally, as fusion 'mean' weights them")

    def __call__(self, frames):
        """The next frame's ``Views``, and no timings; ``frames`` is only counted.

        Raises:
            RuntimeError: the run reads more frames than the files hold.
        """
        if self._frame >= self.frames:
            raise RuntimeError(f"the landmark files in {self.directory} hold {self.frames} "
                               "frames and the run reads more: were they exported from "
                               "these videos?")
        f, self._frame = self._frame, self._frame + 1
        keypoints, poses3d, seen = [], [], []
        for c, arrays in enumerate(self._files):
            if not arrays["valid"][f]:
                keypoints.append(None)
                poses3d.append(None)
                continue
            points = arrays["landmarks"][f]
            poses3d.append(points)
            keypoints.append(self._pixels(c, arrays, f, points))
            seen.append(c)
        uncertainties = None
        if self._uncertain and seen:
            uncertainties = np.full((len(self._files), len(poses3d[seen[0]])), np.nan)
            for c in seen:
                uncertainties[c] = self._files[c]["uncertainties"][f]
        return Views(keypoints, poses3d, uncertainties, seen), {}

    def _pixels(self, camera, arrays, frame, points):
        """The landmarks' pixels: stored, else projected with the camera's intrinsics, else None."""
        if "pixels" in arrays:
            return arrays["pixels"][frame]
        if self._intrinsics is None:
            return None
        projected = points @ np.asarray(self._intrinsics[camera], dtype=float).T
        return (projected[:, :2] / projected[:, 2:]).astype(np.float32)
