"""Validation tests for the Campus Web Dashboard and Jetson Orin ROS 2 package."""

import ast
import json
from pathlib import Path
import queue
import urllib.request
import xml.etree.ElementTree as ET
import yaml

from campus_nav.campus_graph import CampusGraph
from campus_nav.dashboard_server import DashboardServer


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "campus_landmarks.yaml"
ROS_PKG = ROOT / "ros2_ws" / "src" / "go2_campus_nav"


def test_dashboard_http_endpoints():
  graph = CampusGraph.from_yaml(CONFIG_PATH)
  cmd_q: queue.SimpleQueue[dict] = queue.SimpleQueue()
  srv = DashboardServer(graph, cmd_q, host="127.0.0.1", port=0)
  port = srv.start()
  try:
    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    with opener.open(f"{base}/", timeout=3.0) as resp:
      assert resp.status == 200
      html = resp.read().decode("utf-8")
      assert "Unitree Go2 Edu" in html

    with opener.open(f"{base}/api/landmarks", timeout=3.0) as resp:
      assert resp.status == 200
      topo = json.loads(resp.read().decode("utf-8"))
      assert len(topo["landmarks"]) == 6
      assert len(topo["floors"]) == 2

    with opener.open(f"{base}/api/state", timeout=3.0) as resp:
      assert resp.status == 200
      st = json.loads(resp.read().decode("utf-8"))
      assert st["state"] == "IDLE"

    req = urllib.request.Request(
        f"{base}/api/mission",
        data=json.dumps({
            "start_landmark_id": "1f_lobby",
            "goal_landmark_id": "2f_library",
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(req, timeout=3.0) as resp:
      assert resp.status == 202

    req_ctrl = urllib.request.Request(
        f"{base}/api/control",
        data=json.dumps({"action": "estop"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(req_ctrl, timeout=3.0) as resp:
      assert resp.status == 202

    msg1 = cmd_q.get(timeout=1.0)
    msg2 = cmd_q.get(timeout=1.0)
    assert msg1 == {
        "type": "dispatch",
        "start_landmark_id": "1f_lobby",
        "goal_landmark_id": "2f_library",
    }
    assert msg2 == {"type": "control", "action": "estop"}
  finally:
    srv.stop()


def test_ros2_xml_yaml_and_python_syntax():
  # XML validation
  ET.parse(ROS_PKG / "package.xml")
  ET.parse(ROS_PKG / "config" / "cyclonedds.xml")

  # YAML validation
  rtab_cfg = yaml.safe_load(
      (ROS_PKG / "config" / "rtabmap_d435i.yaml").read_text(encoding="utf-8")
  )
  assert "rtabmap" in rtab_cfg and "rgbd_odometry" in rtab_cfg

  nav2_cfg = yaml.safe_load(
      (ROS_PKG / "config" / "nav2_multifloor_params.yaml").read_text(encoding="utf-8")
  )
  assert "controller_server" in nav2_cfg and "local_costmap" in nav2_cfg

  # Python AST compilation check across all ROS 2 nodes, launches, and Studio plugins
  py_files = [
      ROOT / "messages.py",
      ROOT / "sim_plugin.py",
      ROOT / "viewer_plugin.py",
      *ROS_PKG.rglob("*.py"),
  ]
  for py_file in py_files:
    source = py_file.read_text(encoding="utf-8")
    ast.parse(source, filename=str(py_file))
