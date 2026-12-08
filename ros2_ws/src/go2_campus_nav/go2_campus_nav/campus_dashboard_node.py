"""ROS 2 web dashboard node exposing Point-A to Point-B dispatch on campus Wi-Fi."""

from __future__ import annotations

import json
import pathlib
import queue
import sys

_REPO_ROOT = str(pathlib.Path(__file__).resolve().parents[4])
if _REPO_ROOT not in sys.path:
  sys.path.insert(0, _REPO_ROOT)

from campus_nav.campus_graph import CampusGraph  # noqa: E402
from campus_nav.dashboard_server import DashboardServer  # noqa: E402

import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from std_msgs.msg import String  # noqa: E402


class CampusDashboardNode(Node):
  """Bridges HTTP browser controls to ROS 2 /go2_nav/mission_command."""

  def __init__(self) -> None:
    super().__init__("go2_campus_dashboard_node")
    default_yaml = str(
        pathlib.Path(_REPO_ROOT) / "config" / "campus_landmarks.yaml"
    )
    self.declare_parameter("landmarks_yaml", default_yaml)
    self.declare_parameter("host", "0.0.0.0")
    self.declare_parameter("port", 8090)

    graph = CampusGraph.from_yaml(str(self.get_parameter("landmarks_yaml").value))
    self._cmd_queue: queue.SimpleQueue[dict] = queue.SimpleQueue()
    self._server = DashboardServer(
        graph,
        self._cmd_queue,
        host=str(self.get_parameter("host").value),
        port=int(self.get_parameter("port").value),
    )
    bound_port = self._server.start()
    self.pub_cmd = self.create_publisher(String, "/go2_nav/mission_command", 10)
    self.create_subscription(String, "/go2_nav/mission_status", self._on_status, 10)
    self.create_timer(0.05, self._drain_commands)
    self.get_logger().info(f"Campus Dashboard live on http://0.0.0.0:{bound_port}")

  def _on_status(self, msg: String) -> None:
    try:
      self._server.update_state(json.loads(msg.data))
    except Exception:  # noqa: BLE001
      pass

  def _drain_commands(self) -> None:
    while not self._cmd_queue.empty():
      cmd = self._cmd_queue.get_nowait()
      msg = String()
      msg.data = json.dumps(cmd)
      self.pub_cmd.publish(msg)

  def shutdown_server(self) -> None:
    self._server.stop()


def main(args: list[str] | None = None) -> None:
  rclpy.init(args=args)
  node = CampusDashboardNode()
  try:
    rclpy.spin(node)
  except KeyboardInterrupt:
    pass
  finally:
    node.shutdown_server()
    node.destroy_node()
    if rclpy.ok():
      rclpy.shutdown()


if __name__ == "__main__":
  main()
