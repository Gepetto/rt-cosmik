"""COMFI as the paper uses it: its trials, participants, folds and clock offsets.

COMFI is public; download it and pass its root as ``--dataset``. The layout read
here: ``metadata/<participant>.yaml`` (height, weight, gender), ``cam_params/<participant>``
(the cameras' calibration), ``mocap/aligned/<participant>/<task>`` (the motion-capture
markers, on the videos' clock), ``mmpose/output/<participant>/<task>`` (the
RTMPose keypoints, which also define the trial list).
"""
import json
from pathlib import Path

from rtcosmik_paper import PAPER

#: The six industrial tasks of the paper's evaluation (COMFI has more).
TASKS = ("Lifting", "Polishing", "RobotPolishing", "RobotWelding", "Screwing", "SideOverhead")

#: Table I's NLF-3D configurations: name -> cameras, camera 0 the reference.
NLF_CONFIGURATIONS = {"nlf_0-2-4-6": [0, 2, 4, 6], "nlf_0-2": [0, 2], "nlf_0-4": [0, 4], "nlf_0": [0]}

#: The six fixed folds: fold k holds every sixth participant of the sorted IDs, from k.
FOLDS = (
    ("1012", "2198", "4509"),
    ("1118", "2307", "4612"),
    ("1508", "3361", "4665"),
    ("1602", "4162", "4687"),
    ("1847", "4216", "4801"),
    ("2112", "4279", "4827"),
)

#: Frames each trial's video trails its motion capture by: the dataset's timing.
CLOCK_OFFSETS = PAPER / "config" / "clock_offsets.json"


def fold_of(participant):
    """Index of the fold holding ``participant``."""
    for index, fold in enumerate(FOLDS):
        if str(participant) in fold:
            return index
    raise KeyError(f"participant {participant} is in no fold")


def subject(dataset, participant):
    """``(height m, weight kg, gender "m" or "f")`` from the participant's metadata."""
    import yaml
    meta = yaml.safe_load((Path(dataset) / "metadata" / f"{participant}.yaml").read_text())
    return float(meta["height"]), float(meta["weight"]), str(meta["gender"])[0]


def clock_offset(participant, task):
    """Frames the trial's video trails its reference by."""
    return int(json.loads(CLOCK_OFFSETS.read_text())[str(participant)][task])


def trials(dataset, participants=None, tasks=TASKS):
    """``(participant, task)`` of the trials of ``tasks`` with RTMPose keypoints and a motion capture.

    With the paper's six tasks: 108 trials, 18 participants.
    """
    root = Path(dataset)
    tasks = tasks or TASKS
    found = []
    for participant in sorted(p.name for p in (root / "mmpose" / "output").iterdir() if p.is_dir()):
        if participants and participant not in participants:
            continue
        for task in sorted(t.name for t in (root / "mmpose" / "output" / participant).iterdir()
                           if t.is_dir()):
            if tasks and task not in tasks:
                continue
            if (root / "mocap" / "aligned" / participant / task).is_dir():
                found.append((participant, task))
    return found
