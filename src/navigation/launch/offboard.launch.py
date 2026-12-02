from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            Node(
                package="navigation",
                executable="offboard_node",
                name="offboard",
                output="screen",
                parameters=[],
            )
        ]
    )
