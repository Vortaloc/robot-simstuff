from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = Path(get_package_share_directory("exercise4_perception"))
    return LaunchDescription([
        DeclareLaunchArgument("bag_path", description="Path to realsense bag"),
        DeclareLaunchArgument("algorithm_module", default_value="workspace.scan_algorithms"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument(
            "rviz_config",
            default_value=str(share / "config" / "object_moving.rviz"),
            description="RViz configuration; defaults to the packaged two-row layout",
        ),
        DeclareLaunchArgument("loop", default_value="true"),
        DeclareLaunchArgument("rate_hz", default_value="15.0"),
        DeclareLaunchArgument("scene_stride", default_value="8"),
        DeclareLaunchArgument("mask_stride", default_value="3"),
        Node(
            package="exercise4_perception",
            executable="moving_object_visualizer",
            name="moving_object_visualizer",
            output="screen",
            parameters=[{
                "bag_path": LaunchConfiguration("bag_path"),
                "algorithm_module": LaunchConfiguration("algorithm_module"),
                "loop": LaunchConfiguration("loop"),
                "rate_hz": LaunchConfiguration("rate_hz"),
                "scene_stride": LaunchConfiguration("scene_stride"),
                "mask_stride": LaunchConfiguration("mask_stride"),
            }],
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2_scan_object",
            arguments=["-d", LaunchConfiguration("rviz_config")],
            condition=IfCondition(LaunchConfiguration("rviz")),
            output="screen",
        ),
    ])
