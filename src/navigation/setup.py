from setuptools import find_packages, setup
from glob import glob

package_name = "navigation"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="jetson",
    maintainer_email="jetson@todo.todo",
    description="TODO: Package description",
    license="TODO: License declaration",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            # "border_detection_node = navigation.border_detection_node:main",
            "offboard_node = navigation.px4.offboard_node:main",
            # "rs_qos_relay = navigation.border_seg.rs_qos_relay:main",
            "ros2_px4_bridge = navigation.px4.ros2px4bridge:main",
            "border_seg_node = navigation.border_seg.border_seg_node:main",
            "map_processor_node = navigation.map_proc.map_processor_node:main",
        ],
    },
)
