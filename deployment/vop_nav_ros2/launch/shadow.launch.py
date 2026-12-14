from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    default_cfg = PathJoinSubstitution([FindPackageShare("vop_nav_ros2"), "config", "vop_nav_shadow.yaml"])
    config_arg = DeclareLaunchArgument("config", default_value=default_cfg)

    node = Node(
        package="vop_nav_ros2",
        executable="vop_nav_node",
        name="vop_nav_v2",
        output="screen",
        parameters=[LaunchConfiguration("config")],
    )
    return LaunchDescription([config_arg, node])
