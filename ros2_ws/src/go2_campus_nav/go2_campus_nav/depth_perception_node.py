"""ROS 2 RealSense D435i/D455 depth perception node sharing DepthObstacleAnalyzer."""

from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np

# Ensure repository root (campus_nav/) is importable whether installed or run from workspace
_REPO_ROOT = str(pathlib.Path(__file__).resolve().parents[4])
if _REPO_ROOT not in sys.path:
  sys.path.insert(0, _REPO_ROOT)

from campus_nav.depth_perception import DepthObstacleAnalyzer  # noqa: E402

import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image  # noqa: E402
from std_msgs.msg import Bool, String  # noqa: E402


def _quat_to_roll_pitch(qx: float, qy: float, qz: float, qw: float) -> tuple[float, float]:
  sinr = 2.0 * (qw * qx + qy * qz)
  cosr = 1.0 - 2.0 * (qx * qx + qy * qy)
  roll = math.atan2(sinr, cosr)
  sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
  pitch = math.asin(sinp)
  return roll, pitch


class DepthPerceptionNode(Node):
  """Converts RealSense aligned depth images into obstacle sector clearances."""

  def __init__(self) -> None:
    super().__init__("go2_depth_perception_node")
    self.declare_parameter("depth_topic", "/camera/camera/aligned_depth_to_color/image_raw")
    self.declare_parameter("camera_info_topic", "/camera/camera/color/camera_info")
    self.declare_parameter("odom_topic", "/odom")
    self.declare_parameter("cam_pitch_down_rad", 0.21)

    self.analyzer = DepthObstacleAnalyzer(
        cam_pitch_down_rad=float(self.get_parameter("cam_pitch_down_rad").value)
    )
    self._cam_info: tuple[float, float, float, float] | None = None
    self._roll_rad = 0.0
    self._pitch_rad = 0.0
    self._on_connector = False

    self.pub_summary = self.create_publisher(String, "/go2_nav/perception_summary", 10)
    self.create_subscription(
        CameraInfo,
        str(self.get_parameter("camera_info_topic").value),
        self._on_info,
        10,
    )
    self.create_subscription(
        Odometry,
        str(self.get_parameter("odom_topic").value),
        self._on_odom,
        10,
    )
    self.create_subscription(
        Bool,
        "/go2_nav/on_connector",
        self._on_connector_flag,
        10,
    )
    self.create_subscription(
        Image,
        str(self.get_parameter("depth_topic").value),
        self._on_depth,
        5,
    )
    self.get_logger().info("RealSense D435i DepthPerceptionNode initialized")

  def _on_info(self, msg: CameraInfo) -> None:
    k = msg.k
    if len(k) >= 6 and k[0] > 0.0:
      self._cam_info = (float(k[0]), float(k[4]), float(k[2]), float(k[5]))

  def _on_odom(self, msg: Odometry) -> None:
    q = msg.pose.pose.orientation
    self._roll_rad, self._pitch_rad = _quat_to_roll_pitch(q.x, q.y, q.z, q.w)

  def _on_connector_flag(self, msg: Bool) -> None:
    self._on_connector = bool(msg.data)

  def _on_depth(self, msg: Image) -> None:
    if self._cam_info is None:
      return
    if msg.encoding in ("16UC1", "mono16"):
      arr = np.frombuffer(msg.data, dtype=np.uint16).reshape(msg.height, msg.width)
      depth_m = arr.astype(np.float32) * 0.001
    elif msg.encoding == "32FC1":
      depth_m = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width)
    else:
      return

    # Downsample to 32x24 for fast deterministic CPU obstacle sectors
    step_y = max(1, msg.height // 24)
    step_x = max(1, msg.width // 32)
    sub = depth_m[::step_y, ::step_x]
    fx, fy, cx, cy = self._cam_info
    fx_s, fy_s = fx / step_x, fy / step_y
    cx_s, cy_s = cx / step_x, cy / step_y

    summary = self.analyzer.analyze(
        sub,
        fx_s,
        fy_s,
        cx_s,
        cy_s,
        roll_rad=self._roll_rad,
        pitch_rad=self._pitch_rad,
        on_connector=self._on_connector,
        timestamp_s=self.get_clock().now().nanoseconds * 1e-9,
    )
    out = String()
    out.data = json.dumps({
        "min_front_clearance_m": summary.min_front_clearance_m,
        "sector_angles_rad": list(summary.sector_angles_rad),
        "sector_clearances_m": list(summary.sector_clearances_m),
        "obstacle_points_body_xy": list(summary.obstacle_points_body_xy),
        "dropoff_detected": summary.dropoff_detected,
        "timestamp_s": summary.timestamp_s,
    })
    self.pub_summary.publish(out)


def main(args: list[str] | None = None) -> None:
  rclpy.init(args=args)
  node = DepthPerceptionNode()
  try:
    rclpy.spin(node)
  except KeyboardInterrupt:
    pass
  finally:
    node.destroy_node()
    if rclpy.ok():
      rclpy.shutdown()


if __name__ == "__main__":
  main()
