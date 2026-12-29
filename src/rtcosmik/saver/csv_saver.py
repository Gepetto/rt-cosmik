"""Writing landmarks, joint angles and posture REBA to CSV files, one row per frame."""
import csv
from collections import OrderedDict
import os

import numpy as np

from rtcosmik.ergonomics.reba import COLUMNS as REBA_COLUMNS
from rtcosmik.hands.stream import HAND_MARKERS
from rtcosmik.human_model.hand_chain import FINGER_ANGLES

# The timing columns and the ``FrameResult.timings_ms`` keys they come from.
_TIMINGS = (("pose_ms", "pose"), ("yolo_ms", "yolo_ms"), ("nlf_ms", "nlf_ms"),
            ("reconstruct_ms", "reconstruct"), ("ik_ms", "ik"))
# The hands' status columns, which end the rows of a run that estimates hands.
_HAND_STATUS = ("hands_ms", "RHAND_views", "RHAND_err_px", "LHAND_views", "LHAND_err_px")


def status_header(num_cameras, timestamps=False, hands=False):
    """The columns that end every row of both files, in order (docs/outputs.md).

    Args:
        num_cameras: one ``view_<i>`` column per camera, and as many
            ``time_<i>`` when ``timestamps``.
        timestamps: add each camera's capture time, which only live runs have.
        hands: add, last, the hands' time and how many views saw each hand
            and how well they agree (``FrameResult.hands``).
    """
    return (["status", "valid_views", "consecutive_lost", "restarted", "missing"]
            + [f"view_{i}" for i in range(num_cameras)]
            + [column for column, _ in _TIMINGS]
            + ([f"time_{i}" for i in range(num_cameras)] if timestamps else [])
            + ["person_changed"]
            + (list(_HAND_STATUS) if hands else []))


def status_values(result, marker_names, num_cameras, timestamps=None, hands=False):
    """One processed frame's status, as an OrderedDict following
    :func:`status_header`: what both CSV files end with, and what the ROS
    bridge publishes on its status topic.

    Args:
        result: the frame's :class:`~rtcosmik.pipeline.frame_pipeline.FrameResult`.
        marker_names: the landmark names, in order.
        num_cameras: how many cameras the run has.
        timestamps: each camera's capture time (s since the epoch), or None.
        hands: the run estimates hands: their status ends it.
    """
    nan = float("nan")
    # No ``missing`` means no view saw anyone, so no landmark was seen.
    missing = (marker_names if result.missing is None
               else [name for name, gone in zip(marker_names, result.missing) if gone])
    fused, held = set(result.fused_views), set(result.held_views)
    offline = set(result.offline_views)
    status = OrderedDict(
        status=result.status.value, valid_views=result.valid_views,
        consecutive_lost=result.consecutive_lost, restarted=int(result.restarted),
        missing=" ".join(missing))
    for i in range(num_cameras):
        status[f"view_{i}"] = ("offline" if i in offline else "held" if i in held
                               else "fresh" if i in fused else "none")
    for column, key in _TIMINGS:
        status[column] = float(result.timings_ms.get(key, nan))
    if timestamps is not None:
        for i, stamp in enumerate(timestamps):
            status[f"time_{i}"] = float(stamp)
    # Why the person may have changed since calibration, while it holds.
    status["person_changed"] = result.person_changed or ""
    if hands:
        status["hands_ms"] = float(result.timings_ms.get("hands", nan))
        seen = result.hands
        for side, views, err_px in zip("RL", (0, 0) if seen is None else seen.views,
                                       (nan, nan) if seen is None else seen.err_px):
            status[f"{side}HAND_views"] = int(views)
            status[f"{side}HAND_err_px"] = float(err_px)
    return status


def frame_rows(result, marker_names, joint_names, num_cameras, timestamps=None, hands=False):
    """One processed frame as ``(markers, joint_angles, status)`` OrderedDicts.

    Every processed frame has a row, LOST ones too: their markers and angles are
    NaN, and the row still places the frame in time, so a recording can be
    resampled. ``status`` is :func:`status_values`. With ``hands``, the hands'
    joints (``HAND_MARKERS``) follow the landmarks, NaN where no view saw a
    hand, and the fingers' angles (``FINGER_ANGLES``) the joint angles, NaN
    where the IK did not fit them (``FrameResult.fingers``).

    Args:
        result: the frame's :class:`~rtcosmik.pipeline.frame_pipeline.FrameResult`.
        marker_names, joint_names: the landmark and joint angle names, in order.
        num_cameras: how many cameras the run has.
        timestamps: each camera's capture time (s since the epoch), or None.
        hands: the run estimates hands (``FrameResult.hands``).

    Raises:
        ValueError: ``result.q`` does not have one value per joint angle name.
    """
    nan = float("nan")
    points = (result.markers if result.markers is not None
              else np.full((len(marker_names), 3), nan))
    names = list(marker_names)
    if hands:
        names += HAND_MARKERS
        seen = (result.hands.points if result.hands is not None
                else np.full((len(HAND_MARKERS), 3), nan))
        points = np.vstack([points, seen])
    markers = OrderedDict(
        (f"{name}_{axis}", float(value))
        for name, point in zip(names, points) for axis, value in zip("xyz", point))
    q = result.q if result.q is not None else np.full(len(joint_names), nan)
    if len(q) != len(joint_names):
        raise ValueError(f"Model has {len(q)} configuration variables but "
                         f"{len(joint_names)} joint angle names are defined")
    angles = OrderedDict(zip(joint_names, (float(value) for value in q)))
    if hands:
        fingers = result.fingers if result.fingers is not None else np.full(len(FINGER_ANGLES), nan)
        angles.update(zip(FINGER_ANGLES, (float(value) for value in fingers)))
    return markers, angles, status_values(result, marker_names, num_cameras, timestamps, hands)


def reba_row(result):
    """One processed frame's posture REBA (``result.reba``), as an OrderedDict of
    :data:`REBA_COLUMNS`: NaN, and an empty risk level, where there is none."""
    reba = result.reba or {}
    blank = {column: float("nan") for column in REBA_COLUMNS}
    blank["risk"] = ""
    return OrderedDict((column, blank[column] if reba.get(column) is None else reba[column])
                       for column in REBA_COLUMNS)


class CSVSaver:
    """Write ``markers.csv``, ``joint_angles.csv`` and ``reba.csv`` in a directory, row by row.

    Every row is flushed as it is written, so a run stopped abruptly keeps what
    it had computed.

    Args:
        save_dir: directory to write in, created if needed.
        markers_header: landmark names; each is expanded into ``<name>_x``,
            ``<name>_y`` and ``<name>_z`` columns, except names starting with
            ``Frame``, kept as one column. None writes no markers file.
        joint_angles_header: joint angle column names. None writes no joint
            angles file.
        status_header: columns appended, as given, to every header; see
            :func:`status_header`.
        reba_header: the posture REBA file's columns (frame counters, then
            :data:`REBA_COLUMNS`; see :func:`reba_row`). None writes no REBA file.
    """

    def __init__(self, save_dir, markers_header=None, joint_angles_header=None,
                 status_header=(), reba_header=None):
        self._save_dir = save_dir
        os.makedirs(self._save_dir, exist_ok=True)

        # Define file paths
        self.markers_path = os.path.join(self._save_dir, "markers.csv")
        self.joint_angles_path = os.path.join(self._save_dir, "joint_angles.csv")
        self.reba_path = os.path.join(self._save_dir, "reba.csv")

        # Ensure headers are immutable and ordered
        self.markers_header = self._expand_xyz(markers_header)
        self.joint_angles_header = (
            list(joint_angles_header) if joint_angles_header is not None else None
        )
        self.reba_header = list(reba_header) if reba_header is not None else None
        for header in (self.markers_header, self.joint_angles_header, self.reba_header):
            if header is not None:
                header.extend(status_header)

        self.markers_file = self.joint_angles_file = self.reba_file = None
        self.markers_writer = self.joint_angles_writer = self.reba_writer = None

        # Initialize files and writers with error handling
        try:
            self.markers_file, self.markers_writer = self._open(
                self.markers_path, self.markers_header)
            self.joint_angles_file, self.joint_angles_writer = self._open(
                self.joint_angles_path, self.joint_angles_header)
            self.reba_file, self.reba_writer = self._open(self.reba_path, self.reba_header)
        except IOError as e:
            self.close()
            raise RuntimeError(f"Failed to open CSV files: {e}")

    @staticmethod
    def _expand_xyz(header):
        """Expand each marker/keypoint name into its three per-axis columns."""
        if header is None:
            return None
        expanded = []
        for el in header:
            el_split = el.split('_')
            if el_split[0] == 'Frame':
                expanded.append(el)
            else:
                expanded.append(el+'_x')
                expanded.append(el+'_y')
                expanded.append(el+'_z')
        return expanded

    @staticmethod
    def _open(path, header):
        """Open one stream and write its header, or skip it when unconfigured."""
        if header is None:
            return None, None
        handle = open(path, mode='w', newline='')
        writer = csv.writer(handle)
        writer.writerow(header)
        handle.flush()
        return handle, writer

    def save_markers(self, markers_dict):
        """Write one row of ``markers.csv``: the values of ``markers_dict``, in order.

        Raises:
            ValueError: ``markers_dict`` is not an ``OrderedDict``.
            RuntimeError: the saver was created without a markers header.
        """
        if not isinstance(markers_dict, OrderedDict):
            raise ValueError("markers_dict must be an OrderedDict")
        if self.markers_writer is None:
            raise RuntimeError("CSVSaver was created without a markers header")
        self.markers_writer.writerow(list(markers_dict.values()))
        self.markers_file.flush()

    def save_joint_angles(self, joint_angles_dict):
        """Write one row of ``joint_angles.csv``: the values of ``joint_angles_dict``, in order.

        Raises:
            ValueError: ``joint_angles_dict`` is not an ``OrderedDict``.
            RuntimeError: the saver was created without a joint angles header.
        """
        if not isinstance(joint_angles_dict, OrderedDict):
            raise ValueError("joint_angles_dict must be an OrderedDict")
        if self.joint_angles_writer is None:
            raise RuntimeError("CSVSaver was created without a joint angles header")
        self.joint_angles_writer.writerow(list(joint_angles_dict.values()))
        self.joint_angles_file.flush()

    def save_reba(self, reba_dict):
        """Write one row of ``reba.csv``: the values of ``reba_dict``, in order.

        Raises:
            ValueError: ``reba_dict`` is not an ``OrderedDict``.
            RuntimeError: the saver was created without a REBA header.
        """
        if not isinstance(reba_dict, OrderedDict):
            raise ValueError("reba_dict must be an OrderedDict")
        if self.reba_writer is None:
            raise RuntimeError("CSVSaver was created without a REBA header")
        self.reba_writer.writerow(list(reba_dict.values()))
        self.reba_file.flush()

    def close(self):
        """Close all open CSV files."""
        for file in [self.markers_file, self.joint_angles_file, self.reba_file]:
            if file and not file.closed:
                file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


class FrameFiles:
    """A run's CSV files, one row per processed frame (docs/outputs.md).

    A live run's rows start with each camera's frame counter and end with the
    images' capture times. An offline run's start with one frame number, which
    ``joint_angles.csv`` leaves out, as the reference mocap's does.

    Args:
        directory: where they are written.
        settings: the RT-COSMIK settings object: the landmarks' and joint angles'
            names, and with ``hand_estimator`` the hands'.
        num_cameras: how many cameras the run has.
        live: whether it is a live run.
    """

    def __init__(self, directory, settings, num_cameras, live=False):
        self._settings, self._num_cameras, self._live = settings, num_cameras, live
        self._hands = getattr(settings, "hand_estimator", None) is not None
        self._counters = [f"Frame_{i}" for i in range(num_cameras)] if live else ["Frame"]
        self._csv = CSVSaver(
            str(directory),
            markers_header=self._counters + list(settings.marker_names)
            + (list(HAND_MARKERS) if self._hands else []),
            joint_angles_header=(self._counters if live else []) + list(settings.joint_angles_names)
            + (list(FINGER_ANGLES) if self._hands else []),
            status_header=status_header(num_cameras, timestamps=live, hands=self._hands),
            reba_header=self._counters + list(REBA_COLUMNS))

    def write(self, counters, result, timestamps=None):
        """Write one frame's :class:`~rtcosmik.pipeline.frame_pipeline.FrameResult`.

        Args:
            counters: each camera's frame counter; offline, the frame's number alone.
            result: LOST frames included.
            timestamps: live, each camera's capture time, in seconds since the epoch.
        """
        markers, angles, status = frame_rows(
            result, self._settings.marker_names, self._settings.joint_angles_names,
            self._num_cameras, timestamps, hands=self._hands)
        counters = list(zip(self._counters, counters))
        self._csv.save_markers(OrderedDict([*counters, *markers.items(), *status.items()]))
        self._csv.save_joint_angles(OrderedDict(
            [*(counters if self._live else []), *angles.items(), *status.items()]))
        self._csv.save_reba(OrderedDict([*counters, *reba_row(result).items(), *status.items()]))

    def close(self):
        """Close the files."""
        self._csv.close()
