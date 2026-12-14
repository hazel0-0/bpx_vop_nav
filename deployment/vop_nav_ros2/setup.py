from glob import glob
from setuptools import find_packages, setup

package_name = "vop_nav_ros2"

setup(
    name=package_name,
    version="0.2.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="wheeltec",
    maintainer_email="wheeltec@local",
    description="Standalone ROS 2 deployment for BPX VOP-Nav V2.",
    license="BSD-3-Clause",
    entry_points={
        "console_scripts": [
            "vop_nav_node = vop_nav_ros2.node:main",
            "vop_nav_goal = vop_nav_ros2.goal_cli:main",
        ],
    },
)
