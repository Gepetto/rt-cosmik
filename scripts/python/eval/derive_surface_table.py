"""Derive ``rtcosmik/human_model/surface_table.py``: the person's surface points and
the capsule of the collision body each belongs to.

The candidates are 1024 vertices of the SMPL-X template spread over the body
(farthest-point sampling from vertex 8910). For each trial given, the per-frame
pipeline runs on its frames and, from calibration on, NLF locates the candidates
on every 4th tracked frame; each point's nearest bone of
:data:`~rtcosmik.human_model.collision_body.LAYOUT` is counted over the trial.
The trials' shares are summed, and each point goes to its most frequent
capsule. The trunk is voted for in seven parts (:data:`TRUNK`): by its single line,
its own flanks and hips would be nearer the arms and the thighs. A template
vertex lies on the same segment for everyone, so the table holds for anyone;
deriving it from people moving keeps their arms apart from their body, which the
2 s after a calibration do not.

Usage::

    python3 scripts/python/eval/derive_surface_table.py --dataset /path/to/COMFI \\
        --trials 1012/Lifting 2307/Lifting 1602/Lifting 4612/Lifting 1508/Lifting 4665/Lifting

Needs the GPU and the models (scripts/bash/fetch_models.sh). Several minutes per trial.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

from rtcosmik.config_loader import settings  # noqa: E402
from rtcosmik.human_model.collision_body import LAYOUT, Bone, vote  # noqa: E402
from rtcosmik.front_end.estimator import EstimatorFrontEnd  # noqa: E402
from rtcosmik.pipeline.frame_pipeline import FramePipeline, FrameStatus  # noqa: E402
from rtcosmik.fusion import Fusion  # noqa: E402
from rtcosmik.utils.dataset import add_trial_arguments, load_subject, load_trial  # noqa: E402
from rtcosmik.utils.VideoReader import OfflineVideoSource  # noqa: E402

CANDIDATES, START, EVERY = 1024, 8910, 4


def _trunk(side, sign):
    """A trunk half: the shoulder, and the thorax and the abdomen 30 % of the half
    shoulder (or hip) width to that side of the spine."""
    shoulders = {"right_upperarm": 0.15 * sign, "left_upperarm": -0.15 * sign}
    hips = {"right_upperleg": 0.15 * sign, "left_upperleg": -0.15 * sign}
    return (Bone("trunk", "middle_thorax", {"middle_head": 1.0}, {f"{side}_upperarm": 1.0}),
            Bone("trunk", "middle_thorax", {"middle_thorax": 1.0, **shoulders}, {"middle_head": 1.0, **shoulders}),
            Bone("trunk", "middle_abdomen", {"middle_abdomen": 1.0, **hips}, {"middle_thorax": 1.0, **shoulders}))


#: The bones voted for: the capsules', the trunk's in seven parts.
TRUNK = (*_trunk("right", 1.0), *_trunk("left", -1.0),
         Bone("trunk", "middle_pelvis", {"left_upperleg": 1.0}, {"right_upperleg": 1.0}))
VOTED = (*(bone for bone in LAYOUT if bone.name != "trunk"), *TRUNK)
OUT = REPO / "src" / "rtcosmik" / "human_model" / "surface_table.py"


def farthest_points(template, count=CANDIDATES, start=START):
    """``count`` template vertices spread over the body, farthest-point sampled."""
    chosen = [start]
    distance = np.linalg.norm(template - template[start], axis=1)
    for _ in range(count - 1):
        chosen.append(int(distance.argmax()))
        distance = np.minimum(distance, np.linalg.norm(template - template[chosen[-1]], axis=1))
    return sorted(chosen)


def trial_shares(dataset, trial, vertices, cameras, max_frames):
    """For one trial, how often each candidate is nearest each bone, as shares."""
    participant, task = trial.split("/")
    parser = argparse.ArgumentParser()
    add_trial_arguments(parser)
    args = parser.parse_args(["--dataset", dataset, "--participant", participant, "--task", task,
                              "--cameras", *map(str, cameras)])
    calibration, video_paths, subject_path, _ = load_trial(args)
    size = (settings.width, settings.height)
    front_end = EstimatorFrontEnd(settings, calibration.intrinsics, image_size=size, surface=vertices)
    pipeline = FramePipeline(settings, calibration, subject=load_subject(subject_path), front_end=front_end)
    fusion = Fusion(calibration, len(vertices), settings.fusion)
    source = OfflineVideoSource(paths=[str(p) for p in video_paths], size_wh=size)
    samples, calibrated, frame = [], None, -1
    try:
        while frame + 1 < max_frames:
            frames = source.read()
            if frames is None:
                break
            frame += 1
            result = pipeline.process(frames)
            if result.status is FrameStatus.CALIBRATING:
                calibrated = frame
            if calibrated is None or result.status is FrameStatus.LOST or (frame - calibrated) % EVERY:
                continue
            surface = fusion(front_end.surface())
            if surface.views:
                samples.append((np.array(result.q, copy=True), surface.points))
    finally:
        source.release()
    votes = vote(pipeline.solver.model, samples, layout=VOTED)
    print(f"{trial}: {len(samples)} samples", flush=True)
    return votes / np.maximum(votes.sum(axis=1, keepdims=True), 1)


def write_table(path, vertices, owner, trials):
    lines = ['"""Which capsule of the person\'s collision body each surface point belongs to:',
             "for each capsule of collision_body.LAYOUT, the SMPL-X template vertices NLF",
             "locates on it.", "",
             "Generated by scripts/python/eval/derive_surface_table.py: do not edit. From the",
             f"COMFI trials {', '.join(trials)}; {len(vertices)} of {CANDIDATES} candidates",
             f"(farthest-point sampled from vertex {START}).", '"""', "SURFACE = {"]
    for bone in LAYOUT:
        ids = [v for v, o in zip(vertices, owner) if VOTED[o].name == bone.name]
        lines.append(f'    "{bone.name}": (')
        for i in range(0, len(ids), 12):
            lines.append("        " + ", ".join(str(v) for v in ids[i:i + 12]) + ",")
        lines.append("    ),")
    lines.append("}")
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="the COMFI dataset's root")
    parser.add_argument("--trials", nargs="+", required=True, help="<participant>/<task>, ...")
    parser.add_argument("--cameras", type=int, nargs="+", default=[0, 2, 4, 6])
    parser.add_argument("--max-frames", type=int, default=1200, help="per trial (30 s at 40 fps)")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    vertices = farthest_points(np.load(settings.cano_path))
    total = sum(trial_shares(args.dataset, trial, vertices, args.cameras, args.max_frames)
                for trial in args.trials)
    seen = total.sum(axis=1) > 0
    write_table(args.out, [v for v, s in zip(vertices, seen) if s], total.argmax(axis=1)[seen], args.trials)
    print(f"wrote {args.out}: {int(seen.sum())} points", flush=True)


if __name__ == "__main__":
    main()
