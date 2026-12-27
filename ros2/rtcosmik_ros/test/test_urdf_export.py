"""The URDF of the model with hands is that model: its joints in order, each
hand joint where the model has it, and a mesh for each bone of
the hands. No GPU, no ROS graph: skipped where the package is not installed."""
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pinocchio as pin
import pytest

urdf_export = pytest.importorskip("rtcosmik_ros.urdf_export", reason="rtcosmik_ros is not built and sourced")
robex = pytest.importorskip("example_robot_data")

from ament_index_python.packages import get_package_share_directory  # noqa: E402

from rtcosmik.hands.stream import HAND_MARKERS  # noqa: E402
from rtcosmik.human_model.hand_chain import HAND_JOINTS, joint_indices, with_hands  # noqa: E402


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    robot = robex.human.HumanLoader(height=1.75, weight=70, gender="m").robot
    model, visual_model = with_hands(robot.model, 1.75, 70, "m")
    path = urdf_export.save_scaled_urdf(
        "human", tmp_path_factory.mktemp("urdf") / "human.urdf", model,
        visual_model, robot.collision_model)
    return model, path


def test_the_fingers_are_joints_of_the_urdf(exported):
    model, path = exported
    moving = [joint.get("name") for joint in ET.parse(path).getroot().findall("joint")
              if joint.get("type") == "revolute"]
    assert moving == list(model.names)[2:] and set(HAND_JOINTS) < set(moving)


def test_each_hand_joint_is_where_the_model_has_it(exported):
    model, path = exported
    urdf = pin.buildModelFromUrdf(str(path), pin.JointModelFreeFlyer())
    data, urdf_data = model.createData(), urdf.createData()
    joints = list(model.names)[2:]
    (here, _), (there, _) = joint_indices(model, joints), joint_indices(urdf, joints)
    markers = [frame.name for frame in model.frames if frame.type == pin.FrameType.OP_FRAME]
    assert set(HAND_MARKERS) <= set(markers)
    rng = np.random.default_rng(0)
    for _ in range(20):
        q, q_urdf = pin.neutral(model), pin.neutral(urdf)
        q[here] = q_urdf[there] = rng.uniform(model.lowerPositionLimit[here], model.upperPositionLimit[here])
        # The URDF's root is the pelvis: the free flyer's placement is the bridge's TF.
        q_urdf[:7] = pin.SE3ToXYZQUAT(model.jointPlacements[1])
        pin.framesForwardKinematics(model, data, q)
        pin.framesForwardKinematics(urdf, urdf_data, q_urdf)
        for name in markers:
            np.testing.assert_allclose(urdf_data.oMf[urdf.getFrameId(name)].translation,
                                       data.oMf[model.getFrameId(name)].translation, atol=1e-5, err_msg=name)


def test_each_bone_of_the_hands_is_drawn(exported):
    _, path = exported
    root = ET.parse(path).getroot()
    meshes = [mesh.get("filename").rsplit("/", 1)[1] for mesh in root.findall(".//visual/geometry/mesh")]
    assert meshes.count("palm_mesh.STL") == 2 and meshes.count("finger_mesh.STL") == 2 * 15
    # RViz reads them from the installed package.
    installed = Path(get_package_share_directory("rtcosmik_ros")) / "meshes"
    assert set(meshes) <= {mesh.name for mesh in installed.iterdir()}
    # The flat hand's mesh is not drawn over them, nor a ball at each of their ends.
    drawn = {link.get("name"): link.findall("visual") for link in root.findall("link")}
    assert "hand_mesh.STL" not in meshes
    assert not any(drawn[name] for name in HAND_MARKERS)


def test_a_joints_axis_is_read_inside_the_angles_given(exported):
    """Pinocchio reads the joint's angles at its place in the whole model's, and
    does not check the size: a shorter vector is read beyond its end."""
    model, _ = exported

    class Joint:
        def __init__(self, joint):
            self.joint = joint

        def __getattr__(self, name):
            return getattr(self.joint, name)

        def calc(self, data, q):
            self.given = len(q)
            if self.given >= self.idx_q + self.nq:
                self.joint.calc(data, q)

    for name, joint in zip(list(model.names)[2:], list(model.joints)[2:]):
        joint = Joint(joint)
        urdf_export._joint_axis_in_parent(joint, "revolute")
        assert joint.given >= joint.idx_q + joint.nq, name
