from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            Node(
                package="navigation",
                executable="border_seg_node",
                name="border_seg",
                output="screen",
                parameters=[],
            )
        ]
    )
