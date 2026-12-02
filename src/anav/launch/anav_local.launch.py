import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess


def generate_launch_description():
    project_ws = os.environ.get("ISAAC_ROS_WS")

    gstreamer_sh_path = os.path.join(project_ws, "gstreamer.sh")
    gstreamer_execute = ExecuteProcess(cmd=["bash", gstreamer_sh_path], output="screen")

    uxrce_sh_path = os.path.join(project_ws, "uxrce.sh")
    uxrce_execute = ExecuteProcess(cmd=["bash", uxrce_sh_path], output="screen")

    return LaunchDescription(
        [
            gstreamer_execute,
            uxrce_execute,
        ]
    )
