"""Unit tests for D435i depth perception, local planner, and mission FSM."""

import math
from pathlib import Path
import numpy as np

from campus_nav.campus_graph import CampusGraph
from campus_nav.depth_perception import DepthObstacleAnalyzer
from campus_nav.local_planner import GaitMode, QuadrupedLocalPlanner
from campus_nav.mission_executive import MissionState, MultiFloorMissionExecutive


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "campus_landmarks.yaml"


def _make_synthetic_floor_depth(
    analyzer: DepthObstacleAnalyzer,
    w: int = 32,
    h: int = 24,
    fx: float = 28.0,
    fy: float = 28.0,
    obstacle_box_x: float | None = None,
    obstacle_box_y: float = 0.0,
) -> np.ndarray:
  cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
  depth = np.full((h, w), 4.5, dtype=np.float32)
  r_bo = analyzer._r_body_opt
  cam_z = analyzer.cam_pos_body[2]
  cam_x = analyzer.cam_pos_body[0]
  ground_z = -analyzer.nominal_base_height_m
  for v in range(h):
    for u in range(w):
      ray_opt = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
      ray_b = r_bo @ ray_opt
      d = 4.5
      if ray_b[2] < -1e-3:
        t_floor = (ground_z - cam_z) / ray_b[2]
        if 0.1 < t_floor < d:
          d = t_floor
      if obstacle_box_x is not None and ray_b[0] > 0.05:
        t_obs = (obstacle_box_x - cam_x) / ray_b[0]
        if 0.1 < t_obs < d:
          hit_y = t_obs * ray_b[1]
          hit_z = cam_z + t_obs * ray_b[2]
          if abs(hit_y - obstacle_box_y) <= 0.25 and ground_z <= hit_z <= ground_z + 0.55:
            d = t_obs
      depth[v, u] = d
  return depth


def test_depth_analyzer_ignores_flat_floor_and_detects_box():
  analyzer = DepthObstacleAnalyzer()
  fx = fy = 28.0
  cx, cy = 15.5, 11.5

  clear_depth = _make_synthetic_floor_depth(analyzer)
  summary_clear = analyzer.analyze(clear_depth, fx, fy, cx, cy)
  assert summary_clear.min_front_clearance_m > 3.5
  assert not summary_clear.dropoff_detected

  obs_depth = _make_synthetic_floor_depth(
      analyzer, obstacle_box_x=1.10, obstacle_box_y=0.05
  )
  summary_obs = analyzer.analyze(obs_depth, fx, fy, cx, cy)
  assert 0.85 <= summary_obs.min_front_clearance_m <= 1.25
  assert len(summary_obs.obstacle_points_body_xy) > 0


def test_depth_analyzer_ignores_ramp_surface_during_climb():
  analyzer = DepthObstacleAnalyzer()
  w, h = 32, 24
  fx = fy = 28.0
  cx, cy = 15.5, 11.5
  slope = math.radians(8.7)
  depth = np.full((h, w), 4.5, dtype=np.float32)

  # Robot tilted nose-up matching the 8.7 deg ramp -> pitch_rad = -slope in REP-103
  r_hb = analyzer._rotation_from_roll_pitch(0.0, -slope)
  r_ho = r_hb @ analyzer._r_body_opt
  cam_h = r_hb @ analyzer.cam_pos_body
  tan_s = math.tan(slope)
  for v in range(h):
    for u in range(w):
      ray_h = r_ho @ np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
      denom = ray_h[2] - ray_h[0] * tan_s
      if denom < -1e-3:
        t = (-analyzer.nominal_base_height_m - cam_h[2] + cam_h[0] * tan_s) / denom
        if 0.1 < t < 4.5:
          depth[v, u] = t

  summary = analyzer.analyze(
      depth,
      fx,
      fy,
      cx,
      cy,
      pitch_rad=-slope,
      on_connector=True,
      connector_slope_rad=slope,
  )
  assert summary.min_front_clearance_m > 3.5
  assert not summary.dropoff_detected


def test_local_planner_steers_around_front_obstacle():
  graph = CampusGraph.from_yaml(CONFIG_PATH)
  seg = graph.plan_mission((-4.2, -3.2, 0.0), 1, "current", "1f_lecture_hall")[0]
  analyzer = DepthObstacleAnalyzer()
  obs_depth = _make_synthetic_floor_depth(
      analyzer, obstacle_box_x=0.95, obstacle_box_y=0.05
  )
  perc = analyzer.analyze(obs_depth, 28.0, 28.0, 15.5, 11.5)
  planner = QuadrupedLocalPlanner()
  cmd, _ = planner.compute_velocity(
      (-4.2, -1.0, 0.0), math.pi / 2.0, seg, perc, dt=0.1
  )
  # Obstacle slightly to left (+0.05) -> should steer away (non-zero vyaw)
  assert abs(cmd.vyaw_rps) > 0.05
  assert cmd.gait == GaitMode.WALK


def test_mission_executive_estop_and_pause():
  graph = CampusGraph.from_yaml(CONFIG_PATH)
  exec_fsm = MultiFloorMissionExecutive(graph)
  lobby = graph.landmarks["1f_lobby"]
  exec_fsm.dispatch(lobby.xyz, "1f_lobby", "2f_robotics_lab")
  assert exec_fsm.state == MissionState.NAVIGATING_FLOOR

  exec_fsm.pause()
  assert exec_fsm.state == MissionState.PAUSED
  cmd, _ = exec_fsm.step(lobby.xyz, 0.0, None, 0.1)
  assert cmd.gait == GaitMode.STAND
  assert cmd.vx_mps == 0.0

  exec_fsm.resume()
  assert exec_fsm.state == MissionState.NAVIGATING_FLOOR

  exec_fsm.estop()
  assert exec_fsm.state == MissionState.ESTOP
  cmd, _ = exec_fsm.step(lobby.xyz, 0.0, None, 0.1)
  assert cmd.gait == GaitMode.DAMP
