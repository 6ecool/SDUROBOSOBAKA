"""Simulation-side MuJoCo Studio plugin for Unitree Go2 campus navigation."""

from __future__ import annotations

import math
import os
import pathlib
import queue
import sys
from typing import Any

import mujoco
from mujoco.studio import messages
from mujoco.studio import plugin
import numpy as np

_WORKSPACE_DIR = str(pathlib.Path(os.path.abspath(__file__)).parent)
if _WORKSPACE_DIR not in sys.path:
  sys.path.insert(0, _WORKSPACE_DIR)

import messages as user_messages  # noqa: E402
from campus_nav.campus_graph import CampusGraph  # noqa: E402
from campus_nav.dashboard_server import (  # noqa: E402
    DashboardServer,
    acquire_dashboard_server,
    release_dashboard_server,
)
from campus_nav.depth_perception import DepthObstacleAnalyzer  # noqa: E402
from campus_nav.lidar_mapper_3d import LidarMapper3D  # noqa: E402
from campus_nav.local_planner import GaitMode, QuadrupedLocalPlanner, VelocityCommand  # noqa: E402
from campus_nav.mission_executive import (  # noqa: E402
    MissionState,
    MissionStatus,
    MultiFloorMissionExecutive,
)
from campus_nav.mujoco_campus_scene import (  # noqa: E402
    D435iRayCamera,
    MAX_PATH_MARKERS,
    build_campus_spec,
    place_go2_at_landmark,
)
from campus_nav.sim_sport_mode import SimSportModeController  # noqa: E402


LANDMARKS_YAML = pathlib.Path(_WORKSPACE_DIR) / "config" / "campus_landmarks.yaml"
SCENE_XML = pathlib.Path(_WORKSPACE_DIR) / "scene.xml"


class SimPlugin(plugin.SimPlugin):
  """Builds the 2-floor campus in MjSpec and runs Go2 autonomous navigation."""

  # Class-level defaults survive Studio's in-place --hot_reload class swap.
  obstacle_count: int = 2
  obstacle_seed: int = 0
  spawn_landmark_id: str = "1f_lobby"
  max_walk_speed_mps: float = 0.65

  spec: mujoco.MjSpec | None = None
  graph: CampusGraph | None = None
  controller: SimSportModeController | None = None
  cam: D435iRayCamera | None = None
  analyzer: DepthObstacleAnalyzer | None = None
  mapper: LidarMapper3D | None = None
  planner: QuadrupedLocalPlanner | None = None
  executive: MultiFloorMissionExecutive | None = None
  dashboard: DashboardServer | None = None
  cmd_queue: queue.SimpleQueue[dict[str, Any]] | None = None

  last_cmd: VelocityCommand | None = None
  last_status: MissionStatus | None = None
  last_depth: np.ndarray | None = None
  step_counter: int = 0
  reset_requested: bool = False
  pose_initialized: bool = False

  def _ensure_runtime(self) -> None:
    if self.graph is None:
      self.graph = CampusGraph.from_yaml(LANDMARKS_YAML)
    if self.controller is None:
      self.controller = SimSportModeController(prefix="go2_")
    if self.cam is None:
      self.cam = D435iRayCamera()
    if self.analyzer is None:
      self.analyzer = DepthObstacleAnalyzer()
    if self.mapper is None:
      self.mapper = LidarMapper3D(nominal_base_height_m=0.285)
    if self.planner is None:
      self.planner = QuadrupedLocalPlanner(
          max_walk_speed_mps=self.max_walk_speed_mps
      )
    else:
      self.planner.max_walk_speed_mps = self.max_walk_speed_mps
    if self.executive is None:
      self.executive = MultiFloorMissionExecutive(self.graph, planner=self.planner)
    if self.cmd_queue is None:
      self.cmd_queue = queue.SimpleQueue()
    if self.dashboard is None:
      self.dashboard = acquire_dashboard_server(
          self.graph, self.cmd_queue, host="127.0.0.1", port=8090
      )
      self.dashboard.set_ply_provider(self.mapper.to_ply_bytes)

  def _set_mocap_xyz(
      self,
      model: mujoco.MjModel,
      data: mujoco.MjData,
      body_name: str,
      xyz: tuple[float, float, float],
  ) -> None:
    mid = int(model.body(body_name).mocapid[0])
    if mid >= 0:
      data.mocap_pos[mid] = [xyz[0], xyz[1], xyz[2]]

  def _update_markers(
      self,
      model: mujoco.MjModel,
      data: mujoco.MjData,
      status: MissionStatus | None,
  ) -> None:
    assert self.graph is not None
    off = (0.0, 0.0, -5.0)
    if status is None or status.state in (
        MissionState.IDLE,
        MissionState.ESTOP,
    ):
      self._set_mocap_xyz(model, data, "start_beacon", off)
      self._set_mocap_xyz(model, data, "goal_beacon", off)
      self._set_mocap_xyz(model, data, "carrot_beacon", off)
      for i in range(MAX_PATH_MARKERS):
        self._set_mocap_xyz(model, data, f"path_wp_{i:02d}", off)
      return

    if status.start_landmark_id in self.graph.landmarks:
      s_xyz = self.graph.landmarks[status.start_landmark_id].xyz
      self._set_mocap_xyz(model, data, "start_beacon", (s_xyz[0], s_xyz[1], s_xyz[2] + 0.25))
    else:
      self._set_mocap_xyz(model, data, "start_beacon", off)

    if status.goal_landmark_id in self.graph.landmarks:
      g_xyz = self.graph.landmarks[status.goal_landmark_id].xyz
      self._set_mocap_xyz(model, data, "goal_beacon", (g_xyz[0], g_xyz[1], g_xyz[2] + 0.30))
    else:
      self._set_mocap_xyz(model, data, "goal_beacon", off)

    lx, ly, lz = status.lookahead_xyz
    self._set_mocap_xyz(model, data, "carrot_beacon", (lx, ly, lz + 0.20))

    wps = status.waypoints_xyz
    if wps:
      stride = max(1, math.ceil(len(wps) / MAX_PATH_MARKERS))
      sampled = wps[::stride][:MAX_PATH_MARKERS]
    else:
      sampled = ()
    for i in range(MAX_PATH_MARKERS):
      if i < len(sampled):
        wx, wy, wz = sampled[i]
        self._set_mocap_xyz(model, data, f"path_wp_{i:02d}", (wx, wy, wz + 0.08))
      else:
        self._set_mocap_xyz(model, data, f"path_wp_{i:02d}", off)

  def _handle_control_action(
      self, model: mujoco.MjModel, data: mujoco.MjData, action: str
  ) -> None:
    assert self.executive is not None
    assert self.graph is not None
    assert self.controller is not None
    assert self.mapper is not None
    pos = tuple(float(v) for v in data.body("go2_base").xpos.copy())
    r_wb = data.body("go2_base").xmat.reshape(3, 3).copy()
    yaw = math.atan2(float(r_wb[1, 0]), float(r_wb[0, 0]))
    if action == "pause":
      self.executive.pause()
    elif action == "resume":
      self.executive.resume()
    elif action == "estop":
      self.executive.estop()
    elif action == "clear_estop":
      self.executive.clear_estop()
    elif action == "reset":
      self.executive.clear_estop()
      self.executive.cancel()
      place_go2_at_landmark(model, data, self.graph, self.spawn_landmark_id)
      self.controller.reset(data)
      self.last_cmd = None
      self.last_status = None
    elif action == "start_mapping":
      self.mapper.start_recording(pos, yaw, reset_if_empty=False)
      self.executive._last_message = "Recording simulated 3D map"  # noqa: SLF001
    elif action == "stop_mapping":
      self.mapper.stop_recording()
      self.executive._last_message = f"Paused 3D recording ({len(self.mapper._voxels)} voxels)"  # noqa: SLF001
    elif action == "save_map":
      self.mapper.stop_recording()
      stats = self.mapper.bake_into_graph(self.graph, yaml_path=None)
      self.executive._last_message = (  # noqa: SLF001
          f"Baked sim 3D map ({stats['wall_boxes']} wall boxes)"
      )
    elif action == "clear_map":
      self.mapper.clear_map()
      self.executive._last_message = "Cleared 3D voxel map"  # noqa: SLF001
    elif action == "relocalize" and self.cam is not None:
      _, _, _, msg = self.mapper.relocalize(
          self.cam.last_points_world, pos, (0.0, 0.0, yaw)
      )
      self.executive._last_message = msg  # noqa: SLF001
    elif action == "set_origin":
      self.mapper.rezero_to_odom(pos, yaw)
      self.executive._last_message = "Set 3D map origin to current pose"  # noqa: SLF001
    if self.dashboard is not None and action in (
        "start_mapping",
        "stop_mapping",
        "save_map",
        "clear_map",
        "relocalize",
        "set_origin",
    ):
      self.dashboard.update_map3d(self.mapper.get_viewer_payload())

  def _handle_dispatch(
      self, data: mujoco.MjData, start_id: str, goal_id: str
  ) -> None:
    assert self.executive is not None
    pos = tuple(float(v) for v in data.body("go2_base").xpos.copy())
    if self.executive.state == MissionState.ESTOP:
      self.executive.clear_estop()
    self.executive.dispatch(pos, start_id, goal_id)

  @messages.handler
  def on_load_model(self, event: messages.LoadModelEvent) -> bool:
    if event.path:
      return False
    # Reload campus YAML on scene rebuild so edits to campus_landmarks.yaml take effect live
    self.graph = CampusGraph.from_yaml(LANDMARKS_YAML)
    self._ensure_runtime()
    self.executive = MultiFloorMissionExecutive(self.graph, planner=self.planner)
    if self.dashboard is not None and self.cmd_queue is not None:
      self.dashboard.bind_runtime(self.graph, self.cmd_queue)

    self.spec = build_campus_spec(
        self.graph,
        obstacle_count=self.obstacle_count,
        obstacle_seed=self.obstacle_seed,
        spawn_landmark_id=self.spawn_landmark_id,
    )
    self.handle.set_model(self.spec, watch=[str(LANDMARKS_YAML)])
    return True

  @messages.handler
  def on_post_model(self, event: messages.PostModelEvent) -> None:
    self._ensure_runtime()
    assert self.graph is not None and self.controller is not None
    if self.reset_requested or not self.pose_initialized:
      place_go2_at_landmark(
          event.model, event.data, self.graph, self.spawn_landmark_id
      )
      self.controller.reset(event.data)
      self.pose_initialized = True
      self.reset_requested = False
      self.last_cmd = None
      self.last_status = None

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    if self in event.plugins:
      self.handle.reload()

  @messages.handler
  def on_nav_config(self, snapshot: user_messages.NavConfig) -> None:
    self.max_walk_speed_mps = float(snapshot.max_walk_speed_mps)
    if self.planner is not None:
      self.planner.max_walk_speed_mps = self.max_walk_speed_mps
    scene_changed = (
        snapshot.obstacle_count != self.obstacle_count
        or snapshot.obstacle_seed != self.obstacle_seed
        or snapshot.spawn_landmark_id != self.spawn_landmark_id
        or snapshot.rebuild_scene
    )
    self.obstacle_count = int(snapshot.obstacle_count)
    self.obstacle_seed = int(snapshot.obstacle_seed)
    self.spawn_landmark_id = str(snapshot.spawn_landmark_id)
    if scene_changed:
      self.reset_requested = True
      self.handle.reload()

  @messages.handler
  def on_dispatch_event(self, event: user_messages.DispatchMissionEvent) -> None:
    self._ensure_runtime()
    assert self.cmd_queue is not None
    self.cmd_queue.put({
        "type": "dispatch",
        "start_landmark_id": event.start_landmark_id,
        "goal_landmark_id": event.goal_landmark_id,
    })

  @messages.handler
  def on_control_event(self, event: user_messages.NavControlEvent) -> None:
    self._ensure_runtime()
    assert self.cmd_queue is not None
    self.cmd_queue.put({"type": "control", "action": event.action})

  @messages.handler
  def on_bake(self, event: user_messages.BakeEvent) -> None:
    del event
    if self.spec is None:
      return
    SCENE_XML.write_text(self.spec.to_xml(), encoding="utf-8")
    self.handle.dispatch(messages.LoadModelEvent(path=str(SCENE_XML)))

  @messages.handler
  def on_pre_step(self, event: messages.PreStepEvent) -> None:
    self._ensure_runtime()
    assert (
        self.graph is not None
        and self.controller is not None
        and self.cam is not None
        and self.analyzer is not None
        and self.executive is not None
        and self.cmd_queue is not None
    )

    model = event.model
    data = event.data

    while not self.cmd_queue.empty():
      item = self.cmd_queue.get_nowait()
      if item.get("type") == "dispatch":
        try:
          self._handle_dispatch(
              data,
              str(item.get("start_landmark_id", "current")),
              str(item.get("goal_landmark_id", "2f_robotics_lab")),
          )
        except Exception:  # noqa: BLE001
          pass
      elif item.get("type") == "control":
        self._handle_control_action(model, data, str(item.get("action", "")))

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

    ramp_slope = self.graph.connector_slope_rad(
        self.executive.active_segment(), pos
    )

    if self.step_counter % 25 == 0 or self.last_cmd is None:
      depth_m = self.cam.capture_depth(model, data)
      self.last_depth = depth_m
      if self.mapper is not None:
        self.mapper.ingest_scan(
            self.cam.last_points_world, pos, (0.0, 0.0, yaw), timestamp_s=float(data.time)
        )
      on_conn = self.executive.state == MissionState.TRAVERSING_CONNECTOR
      perc = self.analyzer.analyze(
          depth_m,
          self.cam.fx,
          self.cam.fy,
          self.cam.cx,
          self.cam.cy,
          r_horiz_body=r_horiz_body,
          on_connector=on_conn,
          connector_slope_rad=ramp_slope,
          timestamp_s=float(data.time),
      )
      dt_ctrl = float(model.opt.timestep) * 25.0
      self.last_cmd, self.last_status = self.executive.step(
          pos, yaw, perc, dt_ctrl
      )
      self._update_markers(model, data, self.last_status)

    cmd = self.last_cmd or VelocityCommand(0.0, 0.0, 0.0, GaitMode.STAND, pos)
    self.controller.step(
        model,
        data,
        cmd.vx_mps,
        cmd.vy_mps,
        cmd.vyaw_rps,
        cmd.gait,
        expected_slope_rad=ramp_slope,
    )
    self.step_counter += 1

  @messages.handler
  def on_post_step(self, event: messages.PostStepEvent) -> None:
    if self.step_counter % 50 != 0:
      return
    data = event.data
    pos = tuple(float(v) for v in data.body("go2_base").xpos.copy())
    r_wb = data.body("go2_base").xmat.reshape(3, 3).copy()
    yaw = math.atan2(float(r_wb[1, 0]), float(r_wb[0, 0]))
    st = self.last_status
    port = self.dashboard.port if self.dashboard is not None else 8090

    if st is not None:
      telem = user_messages.NavTelemetry(
          sim_time=float(data.time),
          mission_state=st.state.value,
          current_floor_id=st.current_floor_id,
          gait=st.gait.value,
          robot_x=pos[0],
          robot_y=pos[1],
          robot_z=pos[2],
          robot_yaw_rad=yaw,
          vx_mps=st.vx_mps,
          vyaw_rps=st.vyaw_rps,
          distance_remaining_m=st.distance_remaining_m,
          min_front_clearance_m=st.min_front_clearance_m,
          dropoff_detected=st.dropoff_detected,
          dashboard_port=port,
          start_landmark_id=st.start_landmark_id,
          goal_landmark_id=st.goal_landmark_id,
          message=st.message,
      )
      self.handle.send_to_viewer(telem)

      if self.dashboard is not None:
        depth_preview = (
            np.round(self.last_depth, 2).tolist()
            if self.last_depth is not None
            else []
        )
        self.dashboard.update_state({
            "armed": True,
            "state": st.state.value,
            "start_landmark_id": st.start_landmark_id,
            "goal_landmark_id": st.goal_landmark_id,
            "current_floor_id": st.current_floor_id,
            "gait": st.gait.value,
            "robot_xyz": [pos[0], pos[1], pos[2]],
            "robot_yaw_rad": yaw,
            "vx_mps": st.vx_mps,
            "vy_mps": st.vy_mps,
            "vyaw_rps": st.vyaw_rps,
            "distance_remaining_m": st.distance_remaining_m,
            "min_front_clearance_m": st.min_front_clearance_m,
            "dropoff_detected": st.dropoff_detected,
            "waypoints_xyz": [list(wp) for wp in st.waypoints_xyz],
            "depth_preview": depth_preview,
            "sensor_name": "RealSense D435i Depth",
            "message": st.message,
        })
        if self.mapper is not None and self.step_counter % 250 == 0:
          self.dashboard.update_map3d(self.mapper.get_viewer_payload())

  @messages.handler
  def on_exit(self, event: messages.ExitEvent) -> bool:
    del event
    release_dashboard_server()
    return False
