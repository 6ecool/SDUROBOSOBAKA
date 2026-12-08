"""ROS 2 multi-floor Point-A to Point-B mission executive and local planner node."""

from __future__ import annotations

import json
import math
import pathlib
import sys

_REPO_ROOT = str(pathlib.Path(__file__).resolve().parents[4])
if _REPO_ROOT not in sys.path:
  sys.path.insert(0, _REPO_ROOT)

from campus_nav.campus_graph import CampusGraph  # noqa: E402
from campus_nav.depth_perception import PerceptionSummary  # noqa: E402
from campus_nav.mission_executive import MissionState, MultiFloorMissionExecutive  # noqa: E402

import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from geometry_msgs.msg import Twist  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from std_msgs.msg import Bool, String  # noqa: E402


def _quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
  siny = 2.0 * (qw * qz + qx * qy)
  cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
  return math.atan2(siny, cosy)


class MultifloorMissionNode(Node):
  """Coordinates Point A -> Point B multi-floor navigation and floor map switches."""

  def __init__(self) -> None:
    super().__init__("go2_multifloor_mission_node")
    default_yaml = str(
        pathlib.Path(_REPO_ROOT) / "config" / "campus_landmarks.yaml"
    )
    self.declare_parameter("landmarks_yaml", default_yaml)
    self.declare_parameter("odom_topic", "/odom")

    yaml_path = str(self.get_parameter("landmarks_yaml").value)
    self.graph = CampusGraph.from_yaml(yaml_path)
    self.executive = MultiFloorMissionExecutive(self.graph)

    self._robot_xyz = (0.0, 0.0, 0.0)
    self._robot_yaw = 0.0
    self._perception: PerceptionSummary | None = None
    self._last_floor_id = 1

    self.pub_cmd = self.create_publisher(Twist, "/cmd_vel", 10)
    self.pub_gait = self.create_publisher(String, "/go2_nav/gait_mode", 10)
    self.pub_status = self.create_publisher(String, "/go2_nav/mission_status", 10)
    self.pub_on_conn = self.create_publisher(Bool, "/go2_nav/on_connector", 10)
    self.pub_floor_switch = self.create_publisher(String, "/go2_nav/active_floor_map", 10)

    self.create_subscription(
        Odometry, str(self.get_parameter("odom_topic").value), self._on_odom, 10
    )
    self.create_subscription(
        String, "/go2_nav/perception_summary", self._on_perception, 10
    )
    self.create_subscription(
        String, "/go2_nav/mission_command", self._on_command, 10
    )
    self.create_timer(0.05, self._on_timer)  # 20 Hz
    self.get_logger().info(f"MultifloorMissionNode ready ({len(self.graph.landmarks)} landmarks)")

  def _on_odom(self, msg: Odometry) -> None:
    p = msg.pose.pose.position
    q = msg.pose.pose.orientation
    self._robot_xyz = (float(p.x), float(p.y), float(p.z))
    self._robot_yaw = _quat_to_yaw(q.x, q.y, q.z, q.w)

  def _on_perception(self, msg: String) -> None:
    raw = json.loads(msg.data)
    self._perception = PerceptionSummary(
        min_front_clearance_m=float(raw["min_front_clearance_m"]),
        sector_angles_rad=tuple(float(v) for v in raw["sector_angles_rad"]),
        sector_clearances_m=tuple(float(v) for v in raw["sector_clearances_m"]),
        obstacle_points_body_xy=tuple(
            (float(pt[0]), float(pt[1])) for pt in raw["obstacle_points_body_xy"]
        ),
        dropoff_detected=bool(raw["dropoff_detected"]),
        timestamp_s=float(raw.get("timestamp_s", 0.0)),
    )

  def _on_command(self, msg: String) -> None:
    cmd = json.loads(msg.data)
    ctype = cmd.get("type", "")
    if ctype == "dispatch":
      try:
        self.executive.dispatch(
            self._robot_xyz,
            cmd.get("start_landmark_id", "current"),
            cmd.get("goal_landmark_id", ""),
        )
      except Exception as exc:  # noqa: BLE001
        self.get_logger().error(f"Dispatch failed: {exc}")
    elif ctype == "control":
      act = cmd.get("action", "")
      if act == "pause":
        self.executive.pause()
      elif act == "resume":
        self.executive.resume()
      elif act == "estop":
        self.executive.estop()
      elif act == "clear_estop":
        self.executive.clear_estop()
      elif act == "cancel":
        self.executive.cancel()

  def _on_timer(self) -> None:
    cmd, status = self.executive.step(
        self._robot_xyz, self._robot_yaw, self._perception, 0.05
    )

    twist = Twist()
    twist.linear.x = cmd.vx_mps
    twist.linear.y = cmd.vy_mps
    twist.angular.z = cmd.vyaw_rps
    self.pub_cmd.publish(twist)

    gait_msg = String()
    gait_msg.data = cmd.gait.value
    self.pub_gait.publish(gait_msg)

    conn_msg = Bool()
    conn_msg.data = status.state == MissionState.TRAVERSING_CONNECTOR
    self.pub_on_conn.publish(conn_msg)

    if status.current_floor_id != self._last_floor_id:
      self._last_floor_id = status.current_floor_id
      fmsg = String()
      fmsg.data = f"floor_{status.current_floor_id}.yaml"
      self.pub_floor_switch.publish(fmsg)

    st_msg = String()
    st_msg.data = json.dumps({
        "state": status.state.value,
        "start_landmark_id": status.start_landmark_id,
        "goal_landmark_id": status.goal_landmark_id,
        "current_floor_id": status.current_floor_id,
        "gait": status.gait.value,
        "robot_xyz": list(self._robot_xyz),
        "robot_yaw_rad": self._robot_yaw,
        "vx_mps": status.vx_mps,
        "vy_mps": status.vy_mps,
        "vyaw_rps": status.vyaw_rps,
        "distance_remaining_m": status.distance_remaining_m,
        "min_front_clearance_m": status.min_front_clearance_m,
        "dropoff_detected": status.dropoff_detected,
        "waypoints_xyz": [list(wp) for wp in status.waypoints_xyz],
        "message": status.message,
    })
    self.pub_status.publish(st_msg)


def main(args: list[str] | None = None) -> None:
  rclpy.init(args=args)
  node = MultifloorMissionNode()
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
