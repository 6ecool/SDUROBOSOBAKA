from glob import glob
import os
from setuptools import find_packages, setup

package_name = "go2_campus_nav"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*")),
        (os.path.join("share", package_name, "scripts"), glob("scripts/*.sh")),
    ],
    install_requires=["setuptools", "numpy", "PyYAML"],
    zip_safe=True,
    maintainer="Campus Robotics Team",
    maintainer_email="robotics@campus.local",
    description="Autonomous multi-floor campus navigation stack for Unitree Go2 Edu",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "depth_perception_node = go2_campus_nav.depth_perception_node:main",
            "multifloor_mission_node = go2_campus_nav.multifloor_mission_node:main",
            "go2_sport_bridge_node = go2_campus_nav.go2_sport_bridge_node:main",
            "campus_dashboard_node = go2_campus_nav.campus_dashboard_node:main",
        ],
    },
)
