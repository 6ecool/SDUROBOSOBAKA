#!/usr/bin/env bash
set -euo pipefail

# Provision Unitree Go2 Edu onboard Jetson Orin (Ubuntu 22.04 / ROS 2 Humble)
ROS_DISTRO_TARGET="${ROS_DISTRO:-humble}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROS2_WS="$(cd "${PKG_DIR}/../.." && pwd)"

echo "[1/5] Installing ROS 2 (${ROS_DISTRO_TARGET}) dependencies..."
sudo apt-get update
sudo apt-get install -y \
  "ros-${ROS_DISTRO_TARGET}-rmw-cyclonedds-cpp" \
  "ros-${ROS_DISTRO_TARGET}-realsense2-camera" \
  "ros-${ROS_DISTRO_TARGET}-rtabmap-ros" \
  "ros-${ROS_DISTRO_TARGET}-navigation2" \
  "ros-${ROS_DISTRO_TARGET}-nav2-bringup" \
  "ros-${ROS_DISTRO_TARGET}-robot-localization" \
  python3-colcon-common-extensions python3-numpy python3-yaml

echo "[2/5] Setting Jetson Orin to max performance (nvpmodel)..."
if command -v nvpmodel >/dev/null 2>&1; then
  sudo nvpmodel -m 0 || true
fi

echo "[3/5] Cloning unitree_ros2 (if missing)..."
if [ ! -d "${ROS2_WS}/src/unitree_ros2" ]; then
  git clone https://github.com/unitreerobotics/unitree_ros2.git "${ROS2_WS}/src/unitree_ros2"
fi

echo "[4/5] Building ROS 2 workspace..."
set +u
source "/opt/ros/${ROS_DISTRO_TARGET}/setup.bash"
set -u
cd "${ROS2_WS}"
colcon build --symlink-install

echo "[5/5] Done! Export CycloneDDS before launching:"
echo "  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp"
echo "  export CYCLONEDDS_URI=file://${PKG_DIR}/config/cyclonedds.xml"
echo "  source ${ROS2_WS}/install/setup.bash"
echo "  ros2 launch go2_campus_nav mapping_multifloor.launch.py"
