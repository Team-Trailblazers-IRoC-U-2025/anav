import os
import datetime
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    project_ws = os.environ.get("ISAAC_ROS_WS")

    rs_transform_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            [os.path.join(get_package_share_directory("anav"), "launch", "transform.launch.py")]
        )
    )

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    map_save_path = os.path.join(project_ws, "maps", f"arena_map_{timestamp}.ply")
    vslam_nvblox_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            [
                os.path.join(
                    get_package_share_directory("nvblox_examples_bringup"),
                    "launch",
                    "realsense_example.launch.py",
                )
            ]
        ),
        launch_arguments={
            "run_rviz": "False",
            # "after_shutdown_map_save_path": map_save_path,
        }.items(),
    )

    px4_vslam_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            [
                os.path.join(
                    get_package_share_directory("navigation"),
                    "launch",
                    "px4_vslam.launch.py",
                )
            ]
        )
    )

    border_seg_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            [
                os.path.join(
                    get_package_share_directory("navigation"),
                    "launch",
                    "border_seg.launch.py",
                )
            ]
        )
    )

    map_processor_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            [
                os.path.join(
                    get_package_share_directory("navigation"),
                    "launch",
                    "map_processor.launch.py",
                )
            ]
        )
    )

    return LaunchDescription(
        [
            rs_transform_launch,
            vslam_nvblox_launch,
            # px4_vslam_launch,
            border_seg_launch,
            map_processor_launch,
        ]
    )
