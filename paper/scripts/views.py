#!/usr/bin/env python3
"""NLF's views of COMFI's trials, estimated from the videos with the toolbox's front end (GPU).

Each trial's four videos (cameras 0, 2, 4 and 6) go through the toolbox's person
detector and NLF, frame by frame, with the landmark map of the participant's fold:
the SMPL-X vertices fitted on the other folds' participants
(``paper/config/landmark_maps/nlf_fold<k>.json``; the other landmarks keep the
toolbox's vertices). Each frame's per-camera landmarks are written as the recorded
views the other scripts read (``--views``): ``<out>/<participant>/<task>.npz`` with
``cameras``, ``keypoints`` (F, C, 35, 2), ``poses3d`` (F, C, 35, 3), ``uncertainties``
(F, C, 35), NaN for a camera that saw nobody, ``landmark_map`` and ``estimator``.

The paper's views were estimated with NLF's TorchScript model, the detector on every
view and every frame (the defaults here); ``--backend tensorrt`` and ``--detection
tiled`` give those of the TensorRT comparison. They were estimated with an earlier
version of this front end, so views estimated anew can differ slightly from the
recorded ones. Needs ``scripts/bash/fetch_models.sh`` (the weights and engines).

    python3 paper/scripts/views.py --dataset /path/to/COMFI [--out output/paper/views] [--trials 1012/Lifting]
"""
import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtcosmik_paper import PAPER, REPO  # noqa: E402
from rtcosmik_paper.jobs import use_settings  # noqa: E402
from rtcosmik_paper.settings import COMFI  # noqa: E402

import numpy as np  # noqa: E402

CAMERAS = [0, 2, 4, 6]
MAPS = PAPER / "config" / "landmark_maps"


def landmark_map(participant):
    """The NLF landmark map of the participant's fold; refused if it was fitted on them."""
    from rtcosmik_paper import comfi
    found = json.loads((MAPS / f"nlf_fold{comfi.fold_of(participant)}.json").read_text())
    if participant in found["fitted_on"]:
        raise ValueError(f"the map of fold {found['fold']} was fitted on participant {participant}")
    return found


def estimate_trial(dataset, participant, task, out, settings, estimator):
    """One trial's views, written to ``out/<participant>/<task>.npz``; returns the number of frames."""
    from rtcosmik.calibration import Calibration
    from rtcosmik.front_end.estimator import EstimatorFrontEnd
    from rtcosmik.utils.VideoReader import OfflineVideoSource
    from rtcosmik_paper.landmarks import PARITY_DROPPED, kept
    chosen = landmark_map(participant)
    run_settings = copy.copy(settings)
    run_settings.nlf_indices = [chosen["vertices"].get(name, vertex)
                                for name, vertex in zip(settings.marker_names, settings.nlf_indices)]
    names = list(settings.marker_names)
    columns = [names.index(n) for n in kept(names, PARITY_DROPPED)]
    calibration = Calibration.load(Path(dataset) / "cam_params" / participant, CAMERAS)
    front_end = EstimatorFrontEnd(run_settings, calibration.intrinsics)
    paths = [str(Path(dataset) / "videos" / participant / task / f"camera_{c}.mp4") for c in CAMERAS]
    source = OfflineVideoSource(paths=paths, size_wh=(settings.width, settings.height))
    keypoints, poses, sigma = [], [], []
    try:
        while (frames := source.read()) is not None:
            views, _ = front_end(frames)
            k = np.full((len(CAMERAS), len(columns), 2), np.nan, np.float32)
            p = np.full((len(CAMERAS), len(columns), 3), np.nan, np.float32)
            s = np.full((len(CAMERAS), len(columns)), np.nan, np.float32)
            for c in views.valid_cam_ids:
                p[c] = np.asarray(views.poses3d[c])[columns]
                if views.keypoints[c] is not None:
                    k[c] = np.asarray(views.keypoints[c])[columns]
                if views.uncertainties is not None:
                    s[c] = np.asarray(views.uncertainties)[c, columns]
            keypoints.append(k)
            poses.append(p)
            sigma.append(s)
    finally:
        source.release()
    path = Path(out) / participant / f"{task}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, cameras=np.asarray(CAMERAS), keypoints=np.asarray(keypoints),
                        poses3d=np.asarray(poses), uncertainties=np.asarray(sigma),
                        landmark_map=np.asarray(json.dumps(chosen)), estimator=np.asarray(json.dumps(estimator)))
    return len(keypoints)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True, help="COMFI's root folder")
    ap.add_argument("--out", type=Path, default=REPO / "output" / "paper" / "views")
    ap.add_argument("--trials", nargs="*", metavar="PARTICIPANT/TASK", help="these trials only")
    ap.add_argument("--backend", choices=("torchscript", "tensorrt"), default="torchscript")
    ap.add_argument("--detection", choices=("per_view", "tiled"), default="per_view")
    args = ap.parse_args()
    use_settings(COMFI)
    from rtcosmik.config_loader import settings
    from rtcosmik_paper import comfi
    settings = copy.copy(settings)
    settings.nlf_backend, settings.detection_mode, settings.detection_trigger = args.backend, args.detection, "every_frame"
    estimator = {"nlf_backend": args.backend, "detection_mode": args.detection}
    trials = [(p, t) for p, t in comfi.trials(args.dataset) if args.trials is None or f"{p}/{t}" in args.trials]
    for participant, task in trials:
        if (args.out / participant / f"{task}.npz").exists():
            continue
        frames = estimate_trial(args.dataset, participant, task, args.out, settings, estimator)
        print(f"{participant}/{task}: {frames} frames", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
