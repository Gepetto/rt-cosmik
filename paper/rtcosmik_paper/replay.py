"""A configuration of cameras replayed from precomputed landmarks, through the toolbox's pipeline.

This is what ``scripts/python/core/run_pipeline.py --landmarks DIR`` does offline,
without reading the videos, which that script only shows: the toolbox's
precomputed front end feeds its ``FramePipeline`` (fusion, world transform,
One-Euro filter, calibration, inverse kinematics), and its ``CSVSaver`` writes
``markers.csv``, ``joint_angles.csv`` and ``reba.csv`` as an offline run does, one
row per frame, ``Frame`` counting from 1.
"""
import logging
import time
from collections import Counter, OrderedDict
from pathlib import Path

from rtcosmik_paper import comfi
from rtcosmik_paper.landmarks import in_world
from rtcosmik_paper.runs import write_run_info


def replay(landmarks, dataset, participant, task, cameras, out_dir, settings, thorax="published", cam_dir=None):
    """Run one configuration of a trial; returns the frames' statuses, counted.

    ``landmarks``: a folder of precomputed landmark files (``camera_<id>.npz``),
    or a front end replaying them from memory
    (:class:`rtcosmik_paper.landmarks.ArrayFrontEnd`). ``cameras``: the
    configuration's camera ids, the first one the reference (camera 0 in the
    paper). ``thorax`` is recorded; select it with
    :func:`rtcosmik_paper.thorax.select` before calling. ``cam_dir``: a calibration
    folder in place of the dataset's.
    """
    from rtcosmik.calibration import Calibration
    from rtcosmik.front_end.precomputed import PrecomputedFrontEnd
    from rtcosmik.pipeline.frame_pipeline import FramePipeline
    from rtcosmik.saver.csv_saver import REBA_COLUMNS, CSVSaver, frame_rows, reba_row, status_header

    out_dir = Path(out_dir)
    given = cam_dir is not None
    calibration = Calibration.load(Path(cam_dir) if given else Path(dataset) / "cam_params" / participant,
                                   list(cameras))
    order = [int(c) for c in calibration.cameras]
    if order[0] != cameras[0]:
        raise ValueError(f"camera {cameras[0]} must stay the reference, the calibration orders {order}")
    front_end = (PrecomputedFrontEnd(settings, calibration, landmarks, order)
                 if isinstance(landmarks, (str, Path)) else landmarks)
    if getattr(front_end, "in_world", False):
        calibration = in_world(calibration)
    pipeline = FramePipeline(settings, calibration, subject=comfi.subject(dataset, participant),
                             front_end=front_end, logger=logging.getLogger("replay"))
    saver = CSVSaver(str(out_dir), markers_header=["Frame"] + list(settings.marker_names),
                     joint_angles_header=list(settings.joint_angles_names),
                     status_header=status_header(len(order)),
                     reba_header=["Frame"] + list(REBA_COLUMNS))
    statuses, started = Counter(), time.perf_counter()
    for frame in range(1, front_end.frames + 1):
        result = pipeline.process(None)
        statuses[result.status.name] += 1
        markers, angles, status = frame_rows(result, settings.marker_names,
                                             settings.joint_angles_names, len(order))
        saver.save_markers(OrderedDict([("Frame", frame), *markers.items(), *status.items()]))
        saver.save_joint_angles(OrderedDict([*angles.items(), *status.items()]))
        saver.save_reba(OrderedDict([("Frame", frame), *reba_row(result).items(), *status.items()]))
    saver.close()
    write_run_info(out_dir, settings, thorax,
                   {"participant": participant, "task": task, "cameras": order,
                    "landmarks": front_end.estimator, "calibration": "given" if given else "dataset"},
                   frames=front_end.frames, statuses=dict(statuses),
                   seconds=round(time.perf_counter() - started, 1))
    return dict(statuses)
