"""Autonomous multi-floor campus navigation launch for Unitree Go2 Edu."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
  pkg_share = get_package_share_directory("go2_campus_nav")
  rtabmap_cfg = os.path.join(pkg_share, "config", "rtabmap_d435i.yaml")
  nav2_cfg = os.path.join(pkg_share, "config", "nav2_multifloor_params.yaml")

  db_path_arg = DeclareLaunchArgument(
      "database_path",
      default_value=os.path.expanduser("~/.ros/rtabmap.db"),
      description="Pre-recorded multi-floor RTAB-Map database",
  )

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

  rtabmap_loc = Node(
      package="rtabmap_slam",
      executable="rtabmap",
      output="screen",
      parameters=[
          rtabmap_cfg,
          {
              "Mem/IncrementalMemory": "false",
              "Mem/InitWMWithAllNodes": "true",
              "database_path": LaunchConfiguration("database_path"),
          },
      ],
      remappings=[
          ("rgb/image", "/camera/camera/color/image_raw"),
          ("depth/image", "/camera/camera/aligned_depth_to_color/image_raw"),
          ("rgb/camera_info", "/camera/camera/color/camera_info"),
          ("imu", "/camera/camera/imu"),
      ],
  )

  nav2_launch = IncludeLaunchDescription(
      PythonLaunchDescriptionSource(
          os.path.join(
              get_package_share_directory("nav2_bringup"),
              "launch",
              "navigation_launch.py",
          )
      ),
      launch_arguments={
          "use_sim_time": "false",
          "params_file": nav2_cfg,
      }.items(),
  )

  depth_node = Node(
      package="go2_campus_nav",
      executable="depth_perception_node",
      output="screen",
  )

  mission_node = Node(
      package="go2_campus_nav",
      executable="multifloor_mission_node",
      output="screen",
  )

  sport_bridge = Node(
      package="go2_campus_nav",
      executable="go2_sport_bridge_node",
      output="screen",
  )

  dashboard_node = Node(
      package="go2_campus_nav",
      executable="campus_dashboard_node",
      output="screen",
  )

  return LaunchDescription([
      db_path_arg,
      realsense_launch,
      static_tf_cam,
      rgbd_odom,
      rtabmap_loc,
      nav2_launch,
      depth_node,
      mission_node,
      sport_bridge,
      dashboard_node,
  ])
