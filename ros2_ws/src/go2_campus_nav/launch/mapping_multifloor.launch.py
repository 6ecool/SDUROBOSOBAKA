"""Launch file for 3D multi-floor campus mapping using RealSense D435i + RTAB-Map."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
  pkg_share = get_package_share_directory("go2_campus_nav")
  rtabmap_cfg = os.path.join(pkg_share, "config", "rtabmap_d435i.yaml")

  realsense_launch = IncludeLaunchDescription(
      PythonLaunchDescriptionSource(
          os.path.join(
              get_package_share_directory("realsense2_camera"),
              "launch",
              "rs_launch.py",
          )
      ),
      launch_arguments={
          "align_depth.enable": "true",
          "enable_sync": "true",
          "enable_gyro": "true",
          "enable_accel": "true",
          "unite_imu_method": "2",
          "pointcloud.enable": "true",
      }.items(),
  )

  # Static transform: base_link -> camera_link (D435i mounted on Go2 nose, 12 deg down)
  static_tf_cam = Node(
      package="tf2_ros",
      executable="static_transform_publisher",
      arguments=["0.31", "0.0", "0.07", "0.0", "0.21", "0.0", "base_link", "camera_link"],
  )

  rgbd_odom = Node(
      package="rtabmap_odom",
      executable="rgbd_odometry",
      output="screen",
      parameters=[rtabmap_cfg],
      remappings=[
          ("rgb/image", "/camera/camera/color/image_raw"),
          ("depth/image", "/camera/camera/aligned_depth_to_color/image_raw"),
          ("rgb/camera_info", "/camera/camera/color/camera_info"),
          ("imu", "/camera/camera/imu"),
      ],
  )

  rtabmap_slam = Node(
      package="rtabmap_slam",
      executable="rtabmap",
      output="screen",
      parameters=[rtabmap_cfg],
      arguments=["--delete_db_on_start"],
      remappings=[
          ("rgb/image", "/camera/camera/color/image_raw"),
          ("depth/image", "/camera/camera/aligned_depth_to_color/image_raw"),
          ("rgb/camera_info", "/camera/camera/color/camera_info"),
          ("imu", "/camera/camera/imu"),
      ],
  )

  return LaunchDescription([
      realsense_launch,
      static_tf_cam,
      rgbd_odom,
      rtabmap_slam,
  ])
