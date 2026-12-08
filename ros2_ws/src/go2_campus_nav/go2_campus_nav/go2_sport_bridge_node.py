"""Safe Unitree Go2 SportMode SDK2 ROS 2 bridge with watchdog and slew limiting."""

from __future__ import annotations

import json
import signal
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import String

try:
  from unitree_api.msg import Request as UnitreeRequest
except ImportError:  # Allows syntax/import checking off-robot before unitree_ros2 is built
  UnitreeRequest = None  # type: ignore[assignment]


SPORT_API_DAMP = 1001
SPORT_API_BALANCE_STAND = 1002
SPORT_API_STOP_MOVE = 1003
SPORT_API_STAND_UP = 1004
SPORT_API_MOVE = 1008
SPORT_API_SWITCH_GAIT = 1011

GAIT_TO_UNITREE_ID = {
    "STAND": 0,
    "WALK": 1,   # Trot walk
    "CLIMB": 3,  # Stair / obstacle climb gait
}


class Go2SportBridgeNode(Node):
  """Bridges /cmd_vel and /go2_nav/gait_mode to /api/sport/request safely."""

  def __init__(self) -> None:
    super().__init__("go2_sport_bridge_node")
    self.declare_parameter("max_vx_mps", 0.65)
    self.declare_parameter("max_vy_mps", 0.25)
    self.declare_parameter("max_vyaw_rps", 0.90)
    self.declare_parameter("watchdog_timeout_s", 0.25)
    self.declare_parameter("max_slew_xy_mps2", 0.65)

    self.max_vx = float(self.get_parameter("max_vx_mps").value)
    self.max_vy = float(self.get_parameter("max_vy_mps").value)
    self.max_vyaw = float(self.get_parameter("max_vyaw_rps").value)
    self.watchdog_s = float(self.get_parameter("watchdog_timeout_s").value)
    self.max_slew = float(self.get_parameter("max_slew_xy_mps2").value)

    self._target_vx = 0.0
    self._target_vy = 0.0
    self._target_vyaw = 0.0
    self._cur_vx = 0.0
    self._cur_vy = 0.0
    self._cur_vyaw = 0.0
    self._last_cmd_time = time.monotonic()
    self._active_gait = "STAND"
    self._estopped = False

    if UnitreeRequest is not None:
      self.pub_sport = self.create_publisher(UnitreeRequest, "/api/sport/request", 10)
    else:
      self.pub_sport = None
      self.get_logger().warning("unitree_api not installed; running SportBridge in dry-run log mode")

    self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10)
    self.create_subscription(String, "/go2_nav/gait_mode", self._on_gait, 10)
    self.create_timer(0.02, self._on_control_tick)  # 50 Hz heartbeat

    # Ensure Go2 stands into BalanceStand on startup
    self._send_sport(SPORT_API_STAND_UP)
    self._send_sport(SPORT_API_BALANCE_STAND)

  def _send_sport(self, api_id: int, param: dict | None = None) -> None:
    if self.pub_sport is None:
      return
    req = UnitreeRequest()
    req.header.identity.api_id = int(api_id)
    req.parameter = json.dumps(param) if param is not None else ""
    self.pub_sport.publish(req)

  def _on_cmd_vel(self, msg: Twist) -> None:
    self._target_vx = max(-self.max_vx, min(self.max_vx, float(msg.linear.x)))
    self._target_vy = max(-self.max_vy, min(self.max_vy, float(msg.linear.y)))
    self._target_vyaw = max(-self.max_vyaw, min(self.max_vyaw, float(msg.angular.z)))
    self._last_cmd_time = time.monotonic()

  def _on_gait(self, msg: String) -> None:
    mode = msg.data.strip().upper()
    if mode == "DAMP":
      if not self._estopped:
        self._estopped = True
        self._cur_vx = self._cur_vy = self._cur_vyaw = 0.0
        self._send_sport(SPORT_API_STOP_MOVE)
        self._send_sport(SPORT_API_DAMP)
      return

    self._estopped = False
    if mode != self._active_gait and mode in GAIT_TO_UNITREE_ID:
      self._active_gait = mode
      self._send_sport(SPORT_API_SWITCH_GAIT, {"data": GAIT_TO_UNITREE_ID[mode]})

  def _on_control_tick(self) -> None:
    if self._estopped:
      return

    dt = 0.02
    timed_out = (time.monotonic() - self._last_cmd_time) > self.watchdog_s
    tgt_vx = 0.0 if timed_out else self._target_vx
    tgt_vy = 0.0 if timed_out else self._target_vy
    tgt_vyaw = 0.0 if timed_out else self._target_vyaw

    dv = self.max_slew * dt
    self._cur_vx = max(self._cur_vx - dv, min(self._cur_vx + dv, tgt_vx))
    self._cur_vy = max(self._cur_vy - dv, min(self._cur_vy + dv, tgt_vy))
    self._cur_vyaw = max(self._cur_vyaw - 2.0 * dv, min(self._cur_vyaw + 2.0 * dv, tgt_vyaw))

    if abs(self._cur_vx) < 0.01 and abs(self._cur_vy) < 0.01 and abs(self._cur_vyaw) < 0.01:
      self._send_sport(SPORT_API_STOP_MOVE)
      self._send_sport(SPORT_API_BALANCE_STAND)
    else:
      self._send_sport(
          SPORT_API_MOVE,
          {"x": self._cur_vx, "y": self._cur_vy, "z": self._cur_vyaw},
      )

  def safe_park(self) -> None:
    """Safely stops motion and holds BalanceStand on shutdown (never drops mid-stair)."""
    self._cur_vx = self._cur_vy = self._cur_vyaw = 0.0
    self._send_sport(SPORT_API_STOP_MOVE)
    if not self._estopped:
      self._send_sport(SPORT_API_BALANCE_STAND)


def main(args: list[str] | None = None) -> None:
  rclpy.init(args=args)
  node = Go2SportBridgeNode()

  def _handle_sig(signum: int, frame: object) -> None:
    del signum, frame
    node.safe_park()
    raise SystemExit(0)

  signal.signal(signal.SIGINT, _handle_sig)
  signal.signal(signal.SIGTERM, _handle_sig)
  try:
    rclpy.spin(node)
  except (KeyboardInterrupt, SystemExit):
    pass
  finally:
    node.safe_park()
    node.destroy_node()
    if rclpy.ok():
      rclpy.shutdown()


if __name__ == "__main__":
  main()
