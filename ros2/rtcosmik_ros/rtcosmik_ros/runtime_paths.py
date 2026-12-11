"""Where the bridge writes at run time: under ROS's own home, never into the
installed package or a source tree."""
import os
from pathlib import Path


def default_scaled_urdf_path():
    """The calibrated model's URDF, for robot_state_publisher:
    ``$ROS_HOME/rtcosmik_ros/human_scaled.urdf`` (``~/.ros`` by default)."""
    ros_home = os.environ.get('ROS_HOME') or str(Path.home() / '.ros')
    return Path(ros_home) / 'rtcosmik_ros' / 'human_scaled.urdf'
