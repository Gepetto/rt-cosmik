"""A live session's recordings: when each image was captured, and which images
of several cameras belong together.

The cameras of a session do not start recording at the same instant (0.2 s
apart on two webcams), so image ``n`` of two videos does not show the same
moment. Beside each video, ``camera_<id>_times.txt`` holds the capture time of
each of its images, from the camera's driver: milliseconds since 1970-01-01
UTC, one a line (ffmpeg's ``mkvtimestamp_v2`` format).
"""
import logging
import os

import numpy as np

LOGGER = logging.getLogger(__name__)


def times_path(video):
    """Where the capture times of ``video``'s images are."""
    return os.path.splitext(str(video))[0] + "_times.txt"


def image_times(video):
    """The capture time of each image of ``video``, in seconds since the epoch;
    None when they were not recorded."""
    path = times_path(video)
    if not os.path.isfile(path):
        return None
    return np.loadtxt(path, comments="#", ndmin=1) / 1e3


def paired_images(videos, logger=LOGGER):
    """Which images of each video to read so that the cameras show the same
    moments: for each image of the first video that all of them were recording,
    the nearest one in time of each video.

    Returns:
        list: for each video, the numbers of its images, in order, all of one
        length; an image is repeated where its camera missed one. None when the
        capture times were not recorded (a dataset's synchronised videos): the
        images are then paired by their position.

    Raises:
        ValueError: the videos have no moment in common.
    """
    times = [image_times(video) for video in videos]
    missing = [os.path.basename(str(v)) for v, t in zip(videos, times) if t is None or not len(t)]
    if missing:
        if len(missing) < len(videos):
            logger.warning("[CAP] no capture times for %s: the images are paired by their "
                           "position, and the cameras may be out of step", ", ".join(missing))
        return None
    half = 0.5 * float(np.median(np.diff(times[0]))) if len(times[0]) > 1 else 0.0
    start, end = max(t[0] for t in times) - half, min(t[-1] for t in times) + half
    moments = times[0][(times[0] >= start) & (times[0] <= end)]
    if not len(moments):
        raise ValueError(f"the recordings have no moment in common: {', '.join(map(str, videos))}")
    logger.info("[CAP] images paired by their capture times: the cameras started %.0f ms apart",
                1e3 * (max(t[0] for t in times) - min(t[0] for t in times)))
    return [_nearest(t, moments) for t in times]


def _nearest(times, moments):
    after = np.clip(np.searchsorted(times, moments), 1, max(len(times) - 1, 1))
    if len(times) == 1:
        return np.zeros(len(moments), dtype=int)
    return np.where(moments - times[after - 1] <= times[after] - moments, after - 1, after)
