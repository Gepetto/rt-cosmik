#!/usr/bin/env python3
"""Record the front end's per-view output on one offline trial, as a test fixture.

Runs the front end of the settings (detection and ``settings.pose_estimator``,
:class:`~rtcosmik.front_end.estimator.EstimatorFrontEnd`) exactly as the offline
path of ``run_pipeline.py`` does (same settings, same calibration, same video
source), and stores the ``Views`` it gives for every frame, held views included.
Everything downstream of the front end (fusion, world transform, filter, IK) can
then be replayed on the CPU from this file, with no GPU and no model weights;
see ``tests/characterization``.

Also stored, so the fixture is self-contained: the calibration the trial is
fused with (projections, reference-camera-to-world transform) and the subject's
anthropometry. ``meta.json`` records the code revision, the settings that shape
the front end's output, library versions and the input videos' SHA-256. It
holds no host name and no absolute path.

Example (needs a GPU, the model weights and the sample trial)::

    python3 scripts/python/eval/record_frontend_fixture.py \
        --dataset data/comfi_sample --participant 2112 --task RobotWelding
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import argparse
import hashlib
import json
import logging
import platform
import subprocess

import numpy as np
import torch

from rtcosmik.config_loader import settings
from rtcosmik.front_end.estimator import EstimatorFrontEnd
from rtcosmik.calibration import Calibration
from rtcosmik.utils.VideoReader import OfflineVideoSource
from rtcosmik.utils.dataset import add_trial_arguments, load_subject, resolve_trial
from rtcosmik.model_weights import estimator_arguments

LOGGER = logging.getLogger(__name__)

#: Bumped whenever the layout of frontend.npz changes.
#: 2: the held views of every frame (``held``), and the estimator in meta.json.
FIXTURE_FORMAT = 2


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(*args):
    """Run git in the repository; None when git or the checkout is unavailable."""
    try:
        return subprocess.run(["git", "-C", str(REPO_ROOT), *args], check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _versions():
    versions = {"python": platform.python_version(), "numpy": np.__version__,
                "torch": torch.__version__, "cuda": torch.version.cuda}
    for name in ("ultralytics", "tensorrt", "torchvision"):
        try:
            versions[name] = __import__(name).__version__
        except ImportError:
            versions[name] = None
    return versions


class FrontendRecorder:
    """Accumulates one :class:`~rtcosmik.front_end.views.Views` per frame into dense arrays.

    A view that saw nobody, or a field NLF did not report, is kept as a "present"
    flag set to False, so the exact ``Views`` (None entries included) can be
    rebuilt from the arrays.
    """

    def __init__(self, num_cameras, num_points):
        self.num_cameras = num_cameras
        self.num_points = num_points
        self.keypoints, self.keypoints_present = [], []
        self.poses3d, self.poses3d_present = [], []
        self.uncertainties, self.uncertainties_present = [], []
        self.valid, self.held = [], []

    def add(self, views):
        C, J = self.num_cameras, self.num_points
        keypoints = np.full((C, J, 2), np.nan, dtype=np.float32)
        poses3d = np.full((C, J, 3), np.nan, dtype=np.float32)
        kp_present = np.zeros(C, dtype=bool)
        p3d_present = np.zeros(C, dtype=bool)
        for cam in range(C):
            if views.keypoints[cam] is not None:
                keypoints[cam] = self._checked(views.keypoints[cam], (J, 2), np.float32)
                kp_present[cam] = True
            if views.poses3d[cam] is not None:
                poses3d[cam] = self._checked(views.poses3d[cam], (J, 3), np.float32)
                p3d_present[cam] = True
        if views.uncertainties is None:
            uncertainties = np.full((C, J), np.nan, dtype=np.float64)
            unc_present = False
        else:
            uncertainties = self._checked(views.uncertainties, (C, J), np.float64)
            unc_present = True
        valid = np.zeros(C, dtype=bool)
        valid[list(views.valid_cam_ids)] = True
        if list(views.valid_cam_ids) != list(np.flatnonzero(valid)):
            raise ValueError(f"valid_cam_ids not ascending: {views.valid_cam_ids}")
        held = np.zeros(C, dtype=bool)
        held[list(views.held)] = True
        if tuple(views.held) != tuple(np.flatnonzero(held)):
            raise ValueError(f"held not ascending: {views.held}")

        self.keypoints.append(keypoints)
        self.keypoints_present.append(kp_present)
        self.poses3d.append(poses3d)
        self.poses3d_present.append(p3d_present)
        self.uncertainties.append(uncertainties)
        self.uncertainties_present.append(unc_present)
        self.valid.append(valid)
        self.held.append(held)

    @staticmethod
    def _checked(array, shape, dtype):
        """Refuse anything a lossless round trip could not reproduce."""
        array = np.asarray(array)
        if array.shape != shape or array.dtype != dtype:
            raise ValueError(f"expected {shape} {np.dtype(dtype)}, got {array.shape} {array.dtype}")
        return array

    def arrays(self):
        return dict(
            keypoints=np.stack(self.keypoints),
            keypoints_present=np.stack(self.keypoints_present),
            poses3d=np.stack(self.poses3d),
            poses3d_present=np.stack(self.poses3d_present),
            uncertainties=np.stack(self.uncertainties),
            uncertainties_present=np.array(self.uncertainties_present, dtype=bool),
            valid=np.stack(self.valid),
            held=np.stack(self.held),
        )


def main(args):
    # The front end's numerics depend on the inference precision, which the
    # estimator sets itself (rtcosmik.front_end.estimator.set_inference_precision).
    W, H = settings.width, settings.height
    cam_params_path, video_paths, subject_path, _ = resolve_trial(args)
    if len(video_paths) != len(args.cameras):
        raise ValueError(f"{len(video_paths)} videos but {len(args.cameras)} cameras requested")

    # As run_pipeline.py: the cameras in the order of the rig's calibration.
    calibration = Calibration.load(cam_params_path, args.cameras)
    camera_ids = list(calibration.cameras)
    by_camera = dict(zip(args.cameras, video_paths))
    video_paths = [by_camera[c] for c in camera_ids]
    height, weight, gender = load_subject(subject_path)

    num_cameras = len(video_paths)
    estimator_args = estimator_arguments(settings, num_cameras)
    front_end = EstimatorFrontEnd(settings, calibration.intrinsics, image_size=(W, H))

    recorder = FrontendRecorder(num_cameras, len(settings.nlf_indices))
    src = OfflineVideoSource(paths=video_paths, size_wh=(W, H), loop=False)
    try:
        while True:
            frames = src.read()
            if frames is None:
                break
            views, _ = front_end(frames)
            recorder.add(views)
            if len(recorder.valid) % 100 == 0:
                LOGGER.info("%d frames recorded", len(recorder.valid))
    finally:
        src.release()

    out_dir = Path(args.out_dir or REPO_ROOT / "data" / "fixtures"
                   / f"sample_{args.participant}_{args.task}")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "frontend.npz",
        **recorder.arrays(),
        projections=np.asarray(calibration.projections),
        world_R1_cam=np.asarray(calibration.world_R),
        world_T1_cam=np.asarray(calibration.world_T),
    )

    dirty = _git("status", "--porcelain", "--untracked-files=no")
    meta = {
        "fixture_format": FIXTURE_FORMAT,
        "frames": len(recorder.valid),
        "frames_with_a_view": int(np.stack(recorder.valid).any(axis=1).sum()),
        "trial": {"participant": args.participant, "task": args.task,
                  "cameras": camera_ids,
                  "videos": {p.name: _sha256(p) for p in video_paths}},
        "subject": {"height": height, "weight": weight, "gender": gender},
        "code": {"commit": _git("rev-parse", "HEAD"),
                 "tracked_files_modified": None if dirty is None else bool(dirty)},
        "settings": {"width": W, "height": H, "device": str(settings.device),
                     "pose_estimator": settings.pose_estimator,
                     "nlf_model": Path(settings.nlf_path).name,
                     "nlf_backend": settings.nlf_backend,
                     "detection_mode": estimator_args["detection"],
                     "detection_trigger": estimator_args["trigger"],
                     "detector_engine": Path(estimator_args["yolo_path"]).name,
                     "yolo_conf": settings.yolo_conf, "yolo_imgsz": settings.yolo_imgsz,
                     "nlf_indices": list(settings.nlf_indices),
                     "marker_names": list(settings.marker_names)},
        "versions": _versions(),
        "source": "COMFI (CC BY 4.0), https://doi.org/10.5281/zenodo.17223909",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    LOGGER.info("Fixture of %d frames written to %s", meta["frames"], out_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_trial_arguments(parser)
    parser.add_argument("--out-dir", type=str, default=None,
                        help="Fixture directory (default: data/fixtures/sample_<participant>_<task>)")
    main(parser.parse_args())
