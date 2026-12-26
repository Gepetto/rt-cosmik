from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, RegisterEventHandler, Shutdown
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessIO
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

from rtcosmik_ros.runtime_paths import default_scaled_urdf_path

INIT_DONE_TOKEN = 'RTCOSMIK_INIT_DONE'


def generate_launch_description():
    use_rviz = LaunchConfiguration('use_rviz')
    cam_calib_path = LaunchConfiguration('cam_calib_path')
    replay_dir = LaunchConfiguration('replay_dir')
    # Text, even for a single camera.
    cameras = ParameterValue(LaunchConfiguration('cameras'), value_type=str)
    subject = ParameterValue(LaunchConfiguration('subject'), value_type=str)
    robot_description_topic = LaunchConfiguration('robot_description_topic')
    # Written by the bridge once the model is calibrated, read then by
    # robot_state_publisher: under ROS's home, not in the installed package.
    scaled_urdf_output_path = str(default_scaled_urdf_path())

    bridge_node = Node(
        package='rtcosmik_ros',
        executable='marker_bridge',
        name='rtcosmik_bridge',
        output='screen',
        additional_env={
            'RTCOSMIK_CAM_CALIB_PATH': cam_calib_path,
        },
        parameters=[{'cameras': cameras, 'subject': subject, 'replay_dir': replay_dir,
                     'scaled_urdf_path': scaled_urdf_output_path}],
        # Without the bridge there is nothing to show: robot_state_publisher and
        # RViz stop with it, and its exit code is in the launch's log.
        on_exit=[Shutdown(reason='the RT-COSMIK bridge stopped')],
    )

    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='rtcosmik_robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': ParameterValue(
                Command(['cat ', scaled_urdf_output_path]),
                value_type=str,
            ),
            # Every joint state: by default it publishes 20 a second at most,
            # and the meshes would lag behind the landmarks and the capsules.
            'publish_frequency': 200.0,
        }],
        remappings=[
            ('joint_states', '/rtcosmik/joint_states'),
            ('robot_description', robot_description_topic),
        ],
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rtcosmik_rviz2',
        output='screen',
        arguments=['-d', PathJoinSubstitution([
            FindPackageShare('rtcosmik_ros'),
            'rviz',
            'markers.rviz',
        ])],
        condition=IfCondition(use_rviz),
    )

    startup_gate = {'started': False, 'buffer': ''}

    def _start_visualization_after_init(event, *args, **kwargs):
        del args, kwargs
        if startup_gate['started']:
            return []

        text = event.text
        if isinstance(text, (bytes, bytearray)):
            text = text.decode(errors='ignore')
        else:
            text = str(text)

        startup_gate['buffer'] += text
        if INIT_DONE_TOKEN not in startup_gate['buffer']:
            return []

        startup_gate['started'] = True
        return [
            LogInfo(msg='RT-COSMIK initialization completed, starting robot model and RViz.'),
            robot_state_publisher_node,
            rviz_node,
        ]

    return LaunchDescription([
        DeclareLaunchArgument(
            'cameras',
            default_value='',
            description=(
                "The calibrated cameras to use, as cameras:='0 2'; those of "
                'settings.py by default.'
            ),
        ),
        DeclareLaunchArgument(
            'subject',
            default_value='',
            description=(
                "The person's YAML file, with height, weight and gender; those of "
                'settings.py by default.'
            ),
        ),
        DeclareLaunchArgument(
            'replay_dir',
            default_value='',
            description=(
                'Replay recordings (camera_<id>.mp4 or .mkv) through the live path '
                'instead of opening cameras. Paced at the recording frame rate, '
                'so it tests whether the node keeps up.'
            ),
        ),
        DeclareLaunchArgument(
            'use_rviz',
            default_value='true',
            description='Start RViz2 together with the bridge.',
        ),
        DeclareLaunchArgument(
            'cam_calib_path',
            default_value='',
            description=(
                'Optional camera calibration/config path passed to RT-COSMIK via '
                'RTCOSMIK_CAM_CALIB_PATH environment variable.'
            ),
        ),
        DeclareLaunchArgument(
            'robot_description_topic',
            default_value='/rtcosmik/robot_description',
            description=(
                'Robot description topic used for RT-COSMIK human model '
                '(avoid overlap with other robots).'
            ),
        ),
        bridge_node,
        RegisterEventHandler(
            OnProcessIO(
                target_action=bridge_node,
                on_stdout=_start_visualization_after_init,
                on_stderr=_start_visualization_after_init,
            )
        ),
    ])
