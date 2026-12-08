"""Tests for 4D LiDAR PointCloud2 perception, live landmark persistence, and robot runner syntax."""

import ast
import json
from pathlib import Path
import queue
import struct
from types import SimpleNamespace
import urllib.request
import numpy as np

from campus_nav.campus_graph import CampusGraph
from campus_nav.dashboard_server import DashboardServer
from campus_nav.pointcloud_perception import PointCloudObstacleAnalyzer, slugify_landmark_id


ROOT = Path(__file__).resolve().parents[1]
REAL_CFG = ROOT / "config" / "real_campus_landmarks.yaml"


def _make_fake_pointcloud2(points_xyz: list[tuple[float, float, float]]) -> SimpleNamespace:
  fields = [
      SimpleNamespace(name="x", offset=0),
      SimpleNamespace(name="y", offset=4),
      SimpleNamespace(name="z", offset=8),
  ]
  buf = b"".join(struct.pack("<fff", *pt) for pt in points_xyz)
  return SimpleNamespace(fields=fields, point_step=12, data=buf)


def test_pointcloud_analyzer_detects_front_obstacle_and_rear_clearance():
  analyzer = PointCloudObstacleAnalyzer(nominal_base_height_m=0.30)
  pts = [
      # Ground points (should be ignored)
      (1.0, 0.0, 0.0),
      (1.5, 0.2, 0.02),
      # Robot self-body point (should be ignored)
      (0.15, 0.05, 0.35),
      # Front obstacle at x = 1.15 m, y = 0.05 m, z = 0.45 m
      (1.15, 0.05, 0.45),
      # Rear obstacle at x = -0.75 m, y = 0.0 m, z = 0.40 m
      (-0.75, 0.0, 0.40),
  ]
  msg = _make_fake_pointcloud2(pts)
  parsed = analyzer.parse_pointcloud2_xyz(msg)
  assert parsed.shape == (5, 3)

  summary, preview, back_clear = analyzer.analyze_odom_cloud(
      parsed, (0.0, 0.0, 0.30), (0.0, 0.0, 0.0), timestamp_s=1.0
  )
  assert 1.10 <= summary.min_front_clearance_m <= 1.20
  assert 0.70 <= back_clear <= 0.80
  assert len(preview) == 24 and len(preview[0]) == 32
  assert not summary.dropoff_detected


def test_real_landmarks_upsert_and_yaml_persistence(tmp_path):
  dst = tmp_path / "real_campus.yaml"
  dst.write_text(REAL_CFG.read_text(encoding="utf-8"), encoding="utf-8")

  graph = CampusGraph.from_yaml(dst)
  assert "origin_dock" in graph.landmarks

  lid = slugify_landmark_id("Main Lab Door!")
  assert lid == "main_lab_door"
  graph.upsert_landmark(lid, "Main Lab Door!", 1, (3.4, -1.2, 0.0), 0.75)
  graph.save_landmarks_to_yaml(dst)

  reloaded = CampusGraph.from_yaml(dst)
  assert lid in reloaded.landmarks
  assert reloaded.landmarks[lid].xyz == (3.4, -1.2, 0.0)

  segs = reloaded.plan_mission((0.0, 0.0, 0.0), 1, "origin_dock", lid)
  assert len(segs) == 1
  assert segs[0].waypoints_xyz[-1][:2] == (3.4, -1.2)


def test_dashboard_save_landmark_endpoint_and_runner_ast():
  ast.parse((ROOT / "go2_robot_nav.py").read_text(encoding="utf-8"))

  graph = CampusGraph.from_yaml(REAL_CFG)
  cmd_q: queue.SimpleQueue[dict] = queue.SimpleQueue()
  srv = DashboardServer(graph, cmd_q, host="127.0.0.1", port=0)
  port = srv.start()
  try:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/landmark",
        data=json.dumps({"name": "North Hall", "floor_id": 1}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(req, timeout=3.0) as resp:
      assert resp.status == 202
    item = cmd_q.get(timeout=1.0)
    assert item == {"type": "save_landmark", "name": "North Hall", "floor_id": 1}
  finally:
    srv.stop()
