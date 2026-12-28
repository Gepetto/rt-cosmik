"""With a camera the person wears (worn_camera), the bridge sees the hands by it too,
publishes where it is on TF and what locates it in /rtcosmik/status; the fixed
cameras alone make the recording and the rest of the status.

Every frame of the sample, whose camera 6 stands for the worn one: its calibrated
pose is given in the place of the one the scene would give, but for ten frames.

Opt-in, RTCOSMIK_ROS_TESTS=1: it needs ROS 2 sourced, the GPU, the models, FAH
(scripts/bash/fetch_fah.sh) and the sample (scripts/bash/fetch_sample.sh).
"""

import numpy as np
import pytest
from conftest import CAM_PARAMS, REPO, rows, stamp_of

pytest.importorskip("rclpy", reason="ROS 2 is not sourced")
if not (REPO / "weights" / "fah" / "weights").is_dir():
    pytest.skip("needs FAH (scripts/bash/fetch_fah.sh)", allow_module_level=True)

import pinocchio as pin  # noqa: E402
from diagnostic_msgs.msg import DiagnosticArray  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

FRAME = "worn_camera_optical_frame"
HIDDEN = range(300, 310)
# The settings file runs in the bridge's process: the worn camera's process is the real
# one, but its answers (no marker lies in the sample) are replaced.
SETTINGS = """from runpy import run_path
import numpy as np
import rtcosmik.pipeline.frame_pipeline as _frame_pipeline
Base = run_path({settings!r})["Settings"]
_init = _frame_pipeline.FramePipeline.__init__


def _with_a_known_worn_camera(self, *args, **kwargs):
    from rtcosmik.pipeline.worn_process import WornProcess
    start, view, calls = WornProcess.start, WornProcess.view, [0]

    def started(self, *args):
        calls[0] += 1
        self._placed = True
        return start(self, *args)

    def seen(self):
        found = view(self)
        self.marker = "placed"
        located = calls[0] - 1 not in range({first}, {last})
        return found and found._replace(pose=np.array({pose}) if located else None,
                                        by="scene" if located else None)
    WornProcess.start, WornProcess.view = started, seen
    _init(self, *args, **kwargs)


_frame_pipeline.FramePipeline.__init__ = _with_a_known_worn_camera


class Settings(Base):
    preset = "budget"
    hand_estimator = "fah"
    cameras = (0, 2, 4)
    worn_camera = 6

    def __post_init__(self):
        super().__post_init__()
        self.human_height, self.human_weight, self.human_gender = 1.77, 62.0, "f"
        self.SAVE_CSV = True
        self.SAVE_VID = False
        self.record_on_start = True
        self.SAVE_DIR = {save_dir!r}
"""


def _camera_6():
    """The sample's camera 6: (4, 4), world to camera."""
    from rtcosmik.calibration import Calibration
    rig = Calibration.load(str(CAM_PARAMS), (0, 2, 4, 6))
    world = np.eye(4)                                                # the reference camera to the world
    world[:3, :3], world[:3, 3] = rig.world_R, np.ravel(rig.world_T)
    return np.vstack([rig.projections[rig.cameras.index(6)], [0, 0, 0, 1]]) @ np.linalg.inv(world)


@pytest.fixture(scope="module")
def replay(bridge, tmp_path_factory):
    """Replay every frame of the sample; what the bridge published and recorded."""
    seen = {"status": [], "worn": {}}
    with bridge(tmp_path_factory.mktemp("worn"), SETTINGS, first=HIDDEN.start, last=HIDDEN.stop,
                pose=_camera_6()[:3].tolist()) as run:
        run.listen(DiagnosticArray, "/rtcosmik/status", seen["status"].append)
        run.listen(TFMessage, "/tf", lambda msg: seen["worn"].update(
            {stamp_of(t.header): t for t in msg.transforms if t.child_frame_id == FRAME}))
        run.replay_every_frame()
        run.finish()
    text = run.log.read_text()
    assert "runtime loop crashed" not in text and "Traceback" not in text, text[-3000:]
    seen["rows"] = rows(run.recording / "joint_angles.csv")
    seen["values"] = [{value.key: value.value for value in msg.status[0].values} for msg in seen["status"]]
    assert len(seen["status"]) == len(seen["rows"]) > 700
    return seen


def test_its_place_is_on_tf_while_it_is_located(replay):
    expected = pin.SE3(_camera_6()).inverse()
    stamps = [stamp_of(msg.header) for msg in replay["status"]]
    assert set(replay["worn"]) == {stamp for k, stamp in enumerate(stamps) if k not in HIDDEN}
    for transform in replay["worn"].values():
        assert transform.header.frame_id == "world"
        t, r = transform.transform.translation, transform.transform.rotation
        np.testing.assert_allclose([t.x, t.y, t.z], expected.translation, atol=1e-6)
        np.testing.assert_allclose(pin.Quaternion(r.w, r.x, r.y, r.z).matrix(), expected.rotation, atol=1e-6)


def test_the_status_says_what_locates_it(replay):
    assert [values["worn_camera"] for values in replay["values"]] == [
        "lost" if k in HIDDEN else "scene" for k in range(len(replay["values"]))]


def test_the_fixed_cameras_alone_make_the_rest(replay):
    for values, row in zip(replay["values"], replay["rows"]):
        assert "view_2" in values and "view_3" not in values and "Frame_3" not in row
        assert {key: values[key] for key in values if key in row} == {
            key: row[key] for key in values if key in row}
    # It sees the hands: more views see one than the fixed cameras are.
    assert max(int(values["RHAND_views"]) for values in replay["values"]) == 4
