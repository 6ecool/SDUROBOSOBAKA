"""End-to-end MuJoCo physics rollouts verifying multi-floor and obstacle avoidance."""

import math
from pathlib import Path
import mujoco
import numpy as np

from campus_nav.campus_graph import CampusGraph
from campus_nav.depth_perception import DepthObstacleAnalyzer
from campus_nav.local_planner import QuadrupedLocalPlanner
from campus_nav.mission_executive import MissionState, MultiFloorMissionExecutive
from campus_nav.mujoco_campus_scene import (
    D435iRayCamera,
    build_campus_spec,
    place_go2_at_landmark,
)
from campus_nav.sim_sport_mode import SimSportModeController


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "campus_landmarks.yaml"


def _run_rollout(
    start_landmark_id: str,
    goal_landmark_id: str,
    *,
    obstacle_count: int,
    obstacle_seed: int,
    max_time_s: float,
) -> tuple[object, np.ndarray, float, tuple[float, float, float]]:
  graph = CampusGraph.from_yaml(CONFIG_PATH)
  spec = build_campus_spec(
      graph,
      obstacle_count=obstacle_count,
      obstacle_seed=obstacle_seed,
      spawn_landmark_id=start_landmark_id,
  )
  model = spec.compile()
  data = mujoco.MjData(model)

  controller = SimSportModeController(prefix="go2_")
  place_go2_at_landmark(model, data, graph, start_landmark_id)
  controller.reset(data)

  cam = D435iRayCamera()
  analyzer = DepthObstacleAnalyzer()
  planner = QuadrupedLocalPlanner()
  exec_fsm = MultiFloorMissionExecutive(graph, planner=planner)

  start_pos = tuple(float(v) for v in data.body("go2_base").xpos.copy())
  exec_fsm.dispatch(start_pos, start_landmark_id, goal_landmark_id)

  max_steps = int(max_time_s / model.opt.timestep)
  control_decim = 25  # 500 Hz / 25 = 20 Hz
  dt_ctrl = float(model.opt.timestep) * control_decim

  cmd = None
  status = None
  max_z_seen = -10.0

  for step_i in range(max_steps):
    base_body = data.body("go2_base")
    pos = tuple(float(v) for v in base_body.xpos.copy())
    r_wb = base_body.xmat.reshape(3, 3).copy()
    yaw = math.atan2(float(r_wb[1, 0]), float(r_wb[0, 0]))
    r_horiz_body = (
        np.array(
            [
                [math.cos(-yaw), -math.sin(-yaw), 0.0],
                [math.sin(-yaw), math.cos(-yaw), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        @ r_wb
    )

    assert float(r_wb[2, 2]) > 0.55, f"Robot tipped at step {step_i}, z_up={r_wb[2,2]}"
    max_z_seen = max(max_z_seen, pos[2])

    ramp_slope = graph.connector_slope_rad(exec_fsm.active_segment(), pos)
    if step_i % control_decim == 0 or cmd is None:
      depth_m = cam.capture_depth(model, data)
      on_conn = exec_fsm.state == MissionState.TRAVERSING_CONNECTOR
      perc = analyzer.analyze(
          depth_m,
          cam.fx,
          cam.fy,
          cam.cx,
          cam.cy,
          r_horiz_body=r_horiz_body,
          on_connector=on_conn,
          connector_slope_rad=ramp_slope,
          timestamp_s=float(data.time),
      )
      cmd, status = exec_fsm.step(pos, yaw, perc, dt_ctrl)
      if status.state == MissionState.ARRIVED:
        break

    controller.step(
        model,
        data,
        cmd.vx_mps,
        cmd.vy_mps,
        cmd.vyaw_rps,
        cmd.gait,
        expected_slope_rad=ramp_slope,
    )
    mujoco.mj_step(model, data)

  final_pos = data.body("go2_base").xpos.copy()
  goal_xyz = graph.landmarks[goal_landmark_id].xyz
  return status, final_pos, max_z_seen, goal_xyz


def test_go2_navigates_1f_lobby_to_2f_robotics_lab():
  status, final_pos, max_z_seen, goal_xyz = _run_rollout(
      "1f_lobby",
      "2f_robotics_lab",
      obstacle_count=2,
      obstacle_seed=0,
      max_time_s=65.0,
  )
  final_dist_xy = math.hypot(final_pos[0] - goal_xyz[0], final_pos[1] - goal_xyz[1])
  assert status.state == MissionState.ARRIVED, (
      f"Did not arrive: state={status.state}, pos={final_pos}, msg={status.message}, rem={status.distance_remaining_m:.2f}"
  )
  assert max_z_seen > 1.25, f"Did not ascend to Floor 2 (max z={max_z_seen:.2f})"
  assert final_dist_xy < 0.35, f"Final XY error too large: {final_dist_xy:.2f} m"
  assert abs(final_pos[2] - (goal_xyz[2] + 0.28)) < 0.15


def test_go2_avoids_floor2_corridor_obstacles():
  status, final_pos, _, goal_xyz = _run_rollout(
      "2f_robotics_lab",
      "2f_office",
      obstacle_count=4,
      obstacle_seed=0,
      max_time_s=40.0,
  )
  final_dist_xy = math.hypot(final_pos[0] - goal_xyz[0], final_pos[1] - goal_xyz[1])
  assert status.state == MissionState.ARRIVED, (
      f"Stalled on Floor 2 obstacles: state={status.state}, pos={final_pos}, msg={status.message}, rem={status.distance_remaining_m:.2f}"
  )
  assert final_dist_xy < 0.35, f"Final XY error too large: {final_dist_xy:.2f} m"
  assert abs(final_pos[2] - (goal_xyz[2] + 0.28)) < 0.15
