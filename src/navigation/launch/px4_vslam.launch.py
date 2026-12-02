from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            Node(
                package="navigation",
                executable="ros2_px4_bridge",
                name="ros2_px4_bridge",
                output="screen",
                parameters=[],
            )
        ]
    )
