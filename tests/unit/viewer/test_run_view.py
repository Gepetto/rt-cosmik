"""What the viewer shows of a run, frame by frame (RunView), read back from a recording."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")))

from rtcosmik.calibration import Calibration      # noqa: E402
from rtcosmik.config_loader import settings      # noqa: E402
from rtcosmik.pipeline.frame_pipeline import CalibratedModel, FrameResult, FrameStatus  # noqa: E402
from rtcosmik.viewer.run_view import RunView      # noqa: E402

from .recording import Recorded      # noqa: E402
from .test_comfi_scene import SAMPLE_CAMERAS, human, needs_sample      # noqa: E402

FS = 40


def frames(recorded):
    """A calibration, a tracked frame, then a lost one, shown in turn."""
    person = human()
    calibrated = CalibratedModel(person.model, person.model.createData(), person.visual_model,
                                 person.collision_model)
    q = np.array(person.q0, dtype=float)
    q[7 + 3] = 0.5      # a knee bent, 28.6 degrees
    markers = np.arange(len(settings.marker_names) * 3, dtype=float).reshape(-1, 3) / 100
    view = RunView(recorded.stream, settings.joint_angles_names, FS)
    view.show(0, FrameResult(FrameStatus.CALIBRATING, markers=markers, q=q,
                             calibrated_model=calibrated))
    view.show(1, FrameResult(FrameStatus.TRACKING, markers=markers + 0.01, q=q,
                             reba={"reba": 4}))
    view.show(2, FrameResult(FrameStatus.LOST))
    return q, markers, recorded.read()


def test_a_tracked_frame_is_drawn_and_plotted(tmp_path):
    q, markers, rows = frames(Recorded(tmp_path / "run.rrd"))

    assert Recorded.under(rows, "/world/bodies/person/")       # the calibrated person
    np.testing.assert_allclose(Recorded.at(rows, "/world/markers/landmarks",
                                           "Points3D:positions", 1), markers + 0.01)
    np.testing.assert_allclose(Recorded.at(rows, "/plots/joint_angles", "Scalars:scalars", 1),
                               np.degrees(q[7:]), atol=1e-9)
    assert Recorded.at(rows, "/plots/reba", "Scalars:scalars", 1) == [4.0]
    assert Recorded.at(rows, "/plots/status", "Scalars:scalars", 0) == [0.0]   # calibrating
    assert Recorded.at(rows, "/plots/status", "Scalars:scalars", 1) == [1.0]   # tracking


def test_a_lost_frame_clears_the_landmarks(tmp_path):
    # The last landmarks would otherwise stay on screen as if still measured.
    _, _, rows = frames(Recorded(tmp_path / "run.rrd"))

    assert Recorded.at(rows, "/plots/status", "Scalars:scalars", 2) == [3.0]
    assert Recorded.at(rows, "/world/markers/landmarks", "Clear:is_recursive", 2) is not None
    assert [frame for frame, values in rows["/plots/joint_angles"]
            if "Scalars:scalars" in values] == [0, 1]


def test_a_live_frame_is_placed_at_its_capture_time(tmp_path):
    # Live, the pipeline skips camera frames when it falls behind: on the
    # timeline they show as gaps in real time.
    import datetime
    recorded = Recorded(tmp_path / "run.rrd")
    view = RunView(recorded.stream, settings.joint_angles_names, FS)
    captured = 1_765_650_000.25           # seconds since the epoch
    view.show(7, FrameResult(FrameStatus.LOST), time=captured)
    rows = recorded.read(timeline="time")

    (when, _), = [row for row in rows["/plots/status"] if row[0] is not None]
    expected = datetime.datetime.fromtimestamp(captured, datetime.timezone.utc).replace(tzinfo=None)
    assert abs(when - expected) < datetime.timedelta(microseconds=1)    # float seconds


@needs_sample
def test_live_images_are_sent_at_most_ten_times_a_second(tmp_path):
    # Images are most of what the viewer is sent (about 32 kB each); a link
    # that cannot carry them all would leave the viewer further and further
    # behind. The landmarks in the images go with them, to stay on the image
    # they were seen in; the rest is sent for every frame.
    calibration = Calibration.load(SAMPLE_CAMERAS, [0, 2])
    recorded = Recorded(tmp_path / "run.rrd")
    view = RunView(recorded.stream, settings.joint_angles_names, FS, calibration, images_per_s=10)
    markers = np.zeros((len(settings.marker_names), 3)) + [0.0, 0.0, 1.0]
    q = np.array(human().q0, dtype=float)
    image = np.full((720, 1280, 3), 128, np.uint8)
    start = 1_765_650_000.0
    for frame in range(2 * FS):               # 2 s at 40 fps, the capture times jittered
        captured = start + frame / FS + (0.002 if frame % 2 else -0.002)
        view.show(frame, FrameResult(FrameStatus.TRACKING, markers=markers, q=q), [image, image],
                  time=captured)
    rows = recorded.read()

    def frames_with(path, component):
        return [frame for frame, values in rows.get(path, [])
                if frame is not None and component in values]
    for camera_id in calibration.cameras:
        shown = frames_with(f"/world/cameras/camera_{camera_id}/image", "EncodedImage:blob")
        assert len(shown) == 20 and shown[0] == 0
        assert frames_with(f"/world/cameras/camera_{camera_id}/image/landmarks",
                           "Points2D:positions") == shown
    assert len(frames_with("/world/markers/landmarks", "Points3D:positions")) == 2 * FS
