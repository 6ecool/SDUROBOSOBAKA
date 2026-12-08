#!/usr/bin/env python3
"""Physical Unitree Go2 Edu autonomous Point-A to Point-B navigator (unitree_sdk2py).

Runs directly on the onboard Jetson Orin (Python 3.8+) using live 4D LiDAR L1
(`rt/utlidar/cloud_deskewed`), SportMode odometry (`rt/sportmodestate`), built-in
3D LiDAR voxel mapping & ICP relocalization (`LidarMapper3D`), and the Campus
Dispatch Web Dashboard (:8090).

Starts in DISARMED safe mode by default so motors never move until armed via
`--armed`, the Web Dashboard "ARM Motors" button, or dispatch confirmation.
"""

from __future__ import annotations

import argparse
import pathlib
import queue
import signal
import sys
import threading
import time
from typing import Any

import numpy as np

_REPO_ROOT = pathlib.Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))

from campus_nav.campus_graph import CampusGraph  # noqa: E402
from campus_nav.dashboard_server import DashboardServer  # noqa: E402
from campus_nav.lidar_mapper_3d import LidarMapper3D  # noqa: E402
from campus_nav.local_planner import GaitMode, QuadrupedLocalPlanner  # noqa: E402
from campus_nav.mission_executive import MissionState, MultiFloorMissionExecutive  # noqa: E402
from campus_nav.pointcloud_perception import (  # noqa: E402
    PointCloudObstacleAnalyzer,
    slugify_landmark_id,
)

# Make sure unitree_sdk2_python on the Jetson Orin is importable
_SDK2_DIR = pathlib.Path("/home/unitree/unitree_sdk2_python")
if _SDK2_DIR.is_dir() and str(_SDK2_DIR) not in sys.path:
  sys.path.insert(0, str(_SDK2_DIR))


class LiveSensorBuffer:
  """Thread-safe holder for SportModeState_ and PointCloud2_ DDS callbacks."""

  def __init__(self) -> None:
    self._lock = threading.Lock()
    self.robot_xyz = (0.0, 0.0, 0.31)
    self.robot_rpy = (0.0, 0.0, 0.0)
    self.body_height = 0.32
    self.sport_mode = 0
    self.state_stamp = 0.0
    self.cloud_pts = np.empty((0, 3), dtype=np.float32)
    self.cloud_stamp = 0.0

  def on_sport_state(self, msg: Any) -> None:
    try:
      if msg is None or not hasattr(msg, "position") or not hasattr(msg, "imu_state"):
        return
      p = msg.position
      rpy = msg.imu_state.rpy
      bh = float(getattr(msg, "body_height", 0.32))
      with self._lock:
        self.robot_xyz = (float(p[0]), float(p[1]), float(p[2]))
        self.robot_rpy = (float(rpy[0]), float(rpy[1]), float(rpy[2]))
        self.body_height = bh if bh > 0.01 else float(p[2])
        self.sport_mode = int(getattr(msg, "mode", 0))
        self.state_stamp = time.monotonic()
    except Exception:  # noqa: BLE001
      return

  def on_cloud(self, msg: Any) -> None:
    try:
      if msg is None or not hasattr(msg, "point_step"):
        return
      pts = PointCloudObstacleAnalyzer.parse_pointcloud2_xyz(msg)
      with self._lock:
        self.cloud_pts = pts
        self.cloud_stamp = time.monotonic()
    except Exception:  # noqa: BLE001
      return

  def get_body_height(self) -> float:
    with self._lock:
      return self.body_height

  def snapshot(
      self,
  ) -> tuple[
      tuple[float, float, float],
      tuple[float, float, float],
      float,
      np.ndarray,
      float,
  ]:
    with self._lock:
      return (
          self.robot_xyz,
          self.robot_rpy,
          self.state_stamp,
          self.cloud_pts,
          self.cloud_stamp,
      )


class Go2RobotRunner:
  """Main 20 Hz perception, 3D mapping, mission executive, and SportClient control loop."""

  def __init__(
      self,
      *,
      iface: str,
      config_path: pathlib.Path,
      map_path: pathlib.Path,
      host: str,
      port: int,
      armed: bool,
      allow_damp: bool,
      max_speed: float,
  ) -> None:
    from unitree_sdk2py.core.channel import (
        ChannelFactoryInitialize,
        ChannelPublisher,
        ChannelSubscriber,
    )
    from unitree_sdk2py.go2.sport.sport_client import SportClient
    from unitree_sdk2py.idl.default import std_msgs_msg_dds__String_
    from unitree_sdk2py.idl.sensor_msgs.msg.dds_ import PointCloud2_
    from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

    self.iface = iface
    self.config_path = config_path
    self.armed = bool(armed)
    self.allow_damp = bool(allow_damp)
    self._running = True
    self._moving = False
    self._active_climb_gait = False
    self._last_sport_err = ""
    self._obs_avoid_enabled = False
    self._api_remote_active = False

    self.graph = CampusGraph.from_yaml(config_path)
    self.mapper = LidarMapper3D(map_path=map_path)
    self._auto_reloc_done = bool(self.mapper.relocalized)
    self._next_reloc_retry_s = 0.0
    self._last_match_eval_s = 0.0
    self._low_match_streak = 0
    if self.mapper.has_saved_map and all(
        len(fl.walls) == 0 for fl in self.graph.floors.values()
    ):
      self.mapper.bake_into_graph(self.graph, self.config_path)
    self.planner = QuadrupedLocalPlanner(
        max_walk_speed_mps=min(0.45, float(max_speed)),
        max_climb_speed_mps=0.30,
        max_lateral_speed_mps=0.15,
        max_yaw_rate_rps=0.65,
    )
    self.executive = MultiFloorMissionExecutive(self.graph, planner=self.planner)
    self.pc_analyzer = PointCloudObstacleAnalyzer()
    self.sensors = LiveSensorBuffer()
    self.cmd_queue: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()

    ChannelFactoryInitialize(0, iface)
    self._lidar_msg_cls = std_msgs_msg_dds__String_
    self._lidar_switch_pub = ChannelPublisher("rt/utlidar/switch", String_)
    self._lidar_switch_pub.Init()
    self._last_lidar_wake_s = 0.0
    self._publish_lidar_on()

    self._sub_state = ChannelSubscriber("rt/sportmodestate", SportModeState_)
    self._sub_state.Init(self.sensors.on_sport_state, 10)
    self._cloud_msg_cls = PointCloud2_
    self._last_cloud_reinit_s = 0.0
    self._sub_cloud = ChannelSubscriber("rt/utlidar/cloud_deskewed", PointCloud2_)
    self._sub_cloud.Init(self.sensors.on_cloud, 10)

    self.sport = SportClient()
    self.sport.SetTimeout(5.0)
    self.sport.Init()

    self._obs_avoid = None
    try:
      from unitree_sdk2py.go2.obstacles_avoid.obstacles_avoid_client import (
          ObstaclesAvoidClient,
      )

      oa = ObstaclesAvoidClient()
      oa.SetTimeout(2.0)
      oa.Init()
      self._obs_avoid = oa
      self._enable_obstacle_avoidance()
    except Exception:  # noqa: BLE001
      self._obs_avoid = None

    self.dashboard = DashboardServer(
        self.graph, self.cmd_queue, host=host, port=port
    )
    self.dashboard.set_ply_provider(self.mapper.to_ply_bytes)
    self.dashboard.update_map3d(self.mapper.get_viewer_payload())
    bound_port = self.dashboard.start()
    print(
        f"[go2_robot_nav] Dashboard live on http://{host}:{bound_port} "
        f"(iface={iface}, armed={self.armed}, saved_map={self.mapper.has_saved_map}, "
        f"obs_avoid={self._obs_avoid_enabled})",
        flush=True,
    )

  def _enable_obstacle_avoidance(self) -> None:
    if self._obs_avoid is None:
      self._obs_avoid_enabled = False
      return
    try:
      code = self._obs_avoid.SwitchSet(True)
      g_code, enabled = self._obs_avoid.SwitchGet()
      if g_code == 0 and enabled is not None:
        self._obs_avoid_enabled = bool(enabled)
      elif code == 0:
        self._obs_avoid_enabled = True
    except Exception:  # noqa: BLE001
      pass

  def _publish_lidar_on(self) -> None:
    try:
      msg = self._lidar_msg_cls()
      msg.data = "ON"
      self._lidar_switch_pub.Write(msg)
      self._last_lidar_wake_s = time.monotonic()
    except Exception:  # noqa: BLE001
      pass

  @staticmethod
  def _drain_subscriber(
      sub: Any, handler: Any, valid_attr: str, max_drain: int = 16
  ) -> bool:
    """Drains queued CycloneDDS DataReader samples so edge-triggered callbacks never wedge."""
    if sub is None:
      return False
    latest = None
    for _ in range(max_drain):
      try:
        sample = sub.Read()
      except Exception:  # noqa: BLE001
        break
      if sample is None:
        break
      if hasattr(sample, valid_attr):
        latest = sample
    if latest is not None:
      handler(latest)
      return True
    return False

  def _reinit_cloud_subscriber(self, now: float) -> None:
    self._last_cloud_reinit_s = now
    try:
      if self._sub_cloud is not None:
        self._sub_cloud.Close()
    except Exception:  # noqa: BLE001
      pass
    try:
      from unitree_sdk2py.core.channel import ChannelSubscriber

      sub = ChannelSubscriber("rt/utlidar/cloud_deskewed", self._cloud_msg_cls)
      sub.Init(self.sensors.on_cloud, 10)
      self._sub_cloud = sub
    except Exception:  # noqa: BLE001
      pass
    self._publish_lidar_on()

  def _ensure_standing(self) -> None:
    self._enable_obstacle_avoidance()
    try:
      bh = self.sensors.get_body_height()
      if bh < 0.22:
        self.sport.StandUp()
        time.sleep(1.8)
        self.sport.BalanceStand()
        time.sleep(0.3)
      else:
        self.sport.BalanceStand()
        time.sleep(0.25)
    except Exception:  # noqa: BLE001
      pass

  def _safe_stop(self, *, use_damp: bool = False) -> None:
    if self._obs_avoid is not None:
      try:
        if self._api_remote_active:
          self._obs_avoid.Move(0.0, 0.0, 0.0)
          self._obs_avoid.UseRemoteCommandFromApi(False)
          self._api_remote_active = False
      except Exception:  # noqa: BLE001
        self._api_remote_active = False
    try:
      self.sport.StopMove()
      if use_damp and self.allow_damp:
        self.sport.Damp()
      else:
        self.sport.BalanceStand()
    except Exception:  # noqa: BLE001
      pass
    self._moving = False
    self._last_sport_err = ""

  def _arm_motors(self) -> None:
    self.armed = True
    self._ensure_standing()

  def _handle_queue(
      self,
      odom_xyz: tuple[float, float, float],
      odom_rpy: tuple[float, float, float],
      cloud_pts: np.ndarray,
  ) -> None:
    odom_yaw = float(odom_rpy[2])
    map3d_dirty = False
    while not self.cmd_queue.empty():
      item = self.cmd_queue.get_nowait()
      itype = item.get("type", "")
      map_xyz, map_yaw = self.mapper.odom_to_map_pose(odom_xyz, odom_yaw)

      if itype == "dispatch":
        try:
          if self.executive.state == MissionState.ESTOP:
            self.executive.clear_estop()
          if item.get("auto_arm") and not self.armed:
            self._arm_motors()
          self.executive.dispatch(
              map_xyz,
              str(item.get("start_landmark_id", "current")),
              str(item.get("goal_landmark_id", "")),
          )
        except Exception as exc:  # noqa: BLE001
          self.executive._last_message = f"Dispatch error: {exc}"  # noqa: SLF001

      elif itype == "calibrate_pose":
        lid = str(item.get("landmark_id", "")).strip()
        if not lid or lid == "current" or lid not in self.graph.landmarks:
          lid = "origin_dock" if "origin_dock" in self.graph.landmarks else next(iter(self.graph.landmarks), "")
        if lid and lid in self.graph.landmarks:
          lm = self.graph.landmarks[lid]
          cmsg = self.mapper.calibrate_at_pose(
              cloud_pts,
              odom_xyz,
              odom_rpy,
              lm.xyz,
              lm.yaw_rad,
              base_height_m=self.sensors.get_body_height(),
          )
          self._low_match_streak = 0
          self._auto_reloc_done = True
          self.graph.clear_dynamic_obstacles()
          self.executive._last_message = cmsg  # noqa: SLF001
          map3d_dirty = True
        else:
          self.executive._last_message = "No landmark available for pose calibration"  # noqa: SLF001

      elif itype == "save_landmark":
        name = str(item.get("name", "")).strip()
        if name:
          floor_id = int(item.get("floor_id", 1))
          lid = slugify_landmark_id(name)
          z_floor = (
              self.graph.floors[floor_id].z_m
              if floor_id in self.graph.floors
              else 0.0
          )
          self.graph.upsert_landmark(
              lid,
              name,
              floor_id,
              (map_xyz[0], map_xyz[1], z_floor),
              map_yaw,
          )
          self.graph.save_landmarks_to_yaml(self.config_path)
          self.executive._last_message = f"Saved landmark '{name}' ({lid})"  # noqa: SLF001

      elif itype == "control":
        act = str(item.get("action", ""))
        if act == "arm":
          self._arm_motors()
          self.executive._last_message = "Motors ARMED (BalanceStand)"  # noqa: SLF001
        elif act == "disarm":
          self.armed = False
          self._safe_stop(use_damp=False)
          self.executive._last_message = "Motors DISARMED (safe hold)"  # noqa: SLF001
        elif act == "pause":
          self.executive.pause()
          self._safe_stop(use_damp=False)
        elif act == "resume":
          self.executive.resume()
        elif act == "estop":
          self.armed = False
          self.executive.estop()
          self._safe_stop(use_damp=True)
        elif act == "clear_estop":
          self.executive.clear_estop()
        elif act in ("cancel", "reset"):
          self.executive.cancel()
          self._safe_stop(use_damp=False)
        elif act == "start_mapping":
          self.mapper.start_recording(odom_xyz, odom_yaw, reset_if_empty=True)
          self.executive._last_message = (  # noqa: SLF001
              "Recording 3D LiDAR map — walk Go2 slowly with remote"
          )
          map3d_dirty = True
        elif act == "stop_mapping":
          self.mapper.stop_recording()
          self.executive._last_message = (  # noqa: SLF001
              f"Paused 3D recording ({len(self.mapper._voxels)} voxels)"
          )
          map3d_dirty = True
        elif act in ("save_map", "rebake_map"):
          self.mapper.stop_recording()
          self.mapper.save_map_files()
          stats = self.mapper.bake_into_graph(self.graph, self.config_path)
          self.executive._last_message = (  # noqa: SLF001
              f"Saved & baked 3D map ({stats['wall_boxes']} wall boxes, "
              f"{stats['floors']} floor(s))"
          )
          map3d_dirty = True
        elif act == "clear_map":
          self.mapper.clear_map()
          self.graph.clear_dynamic_obstacles()
          self.executive._last_message = "Cleared recorded 3D voxel map"  # noqa: SLF001
          map3d_dirty = True
        elif act == "relocalize":
          lm_pts = [lm.xyz for lm in self.graph.landmarks.values()]
          ok, _, _, msg = self.mapper.relocalize(
              cloud_pts,
              odom_xyz,
              odom_rpy,
              landmarks=lm_pts,
              base_height_m=self.sensors.get_body_height(),
          )
          if ok:
            self._low_match_streak = 0
            self._auto_reloc_done = True
          self.executive._last_message = msg  # noqa: SLF001
          map3d_dirty = True
        elif act == "set_origin":
          self.mapper.rezero_to_odom(odom_xyz, odom_yaw)
          self.graph.clear_dynamic_obstacles()
          self.executive._last_message = (  # noqa: SLF001
              "Map origin (0, 0, yaw=0) set to current Go2 pose"
          )
          map3d_dirty = True

    if map3d_dirty:
      self.dashboard.update_map3d(self.mapper.get_viewer_payload())

  def run(self) -> None:
    dt_loop = 0.05  # 20 Hz
    last_tick = time.monotonic()
    loop_idx = 0
    try:
      while self._running:
        now = time.monotonic()
        dt = max(0.01, min(0.20, now - last_tick))
        last_tick = now
        loop_idx += 1

        odom_xyz, odom_rpy, state_ts, cloud_pts, cloud_ts = self.sensors.snapshot()
        if state_ts <= 0.0 or (now - state_ts) > 0.15:
          if self._drain_subscriber(
              self._sub_state, self.sensors.on_sport_state, "position"
          ):
            odom_xyz, odom_rpy, state_ts, cloud_pts, cloud_ts = self.sensors.snapshot()
        if cloud_ts <= 0.0 or (now - cloud_ts) > 0.15:
          if self._drain_subscriber(
              self._sub_cloud, self.sensors.on_cloud, "point_step"
          ):
            odom_xyz, odom_rpy, state_ts, cloud_pts, cloud_ts = self.sensors.snapshot()

        state_fresh = (now - state_ts) < 0.75 if state_ts > 0.0 else False
        cloud_fresh = (now - cloud_ts) < 0.75 if cloud_ts > 0.0 else False

        if not cloud_fresh and state_fresh and (now - self._last_cloud_reinit_s) >= 3.0:
          self._reinit_cloud_subscriber(now)
        elif not cloud_fresh and (now - self._last_lidar_wake_s) >= 5.0:
          self._publish_lidar_on()

        body_h = self.sensors.get_body_height()
        if state_fresh and cloud_fresh:
          self.mapper.ingest_scan(cloud_pts, odom_xyz, odom_rpy, timestamp_s=now)

        # Wait for full multi-packet L1 rosette sweep before boot relocalization
        if (
            not self._auto_reloc_done
            and state_fresh
            and cloud_fresh
            and self.mapper.has_saved_map
            and now >= self._next_reloc_retry_s
            and len(cloud_pts) >= 350
            and len(self.mapper._scan_ring) >= 5
        ):
          lm_pts = [lm.xyz for lm in self.graph.landmarks.values()]
          ok, _, _, rmsg = self.mapper.relocalize(
              cloud_pts,
              odom_xyz,
              odom_rpy,
              landmarks=lm_pts,
              base_height_m=body_h,
          )
          if ok:
            self._auto_reloc_done = True
            self._low_match_streak = 0
            self.executive._last_message = rmsg  # noqa: SLF001
            self.dashboard.update_map3d(self.mapper.get_viewer_payload())
          else:
            self._next_reloc_retry_s = now + 3.0

        self._handle_queue(odom_xyz, odom_rpy, cloud_pts)

        if state_fresh and cloud_fresh:
          if (
              self.mapper.has_saved_map
              and self.mapper.relocalized
              and not self.mapper.recording
          ):
            self.mapper.track_pose(
                cloud_pts,
                odom_xyz,
                odom_rpy,
                base_height_m=body_h,
                timestamp_s=now,
            )
            if (
                (now - self._last_match_eval_s) >= 1.0
                and len(cloud_pts) >= 350
                and len(self.mapper._scan_ring) >= 5
            ):
              self._last_match_eval_s = now
              cur_score = self.mapper.evaluate_current_match(
                  cloud_pts,
                  odom_xyz,
                  odom_rpy,
                  base_height_m=body_h,
                  timestamp_s=now,
              )
              if (
                  not self.armed
                  and self.executive.state == MissionState.IDLE
                  and cur_score < 0.35
              ):
                self._low_match_streak += 1
                if self._low_match_streak >= 3 and now >= self._next_reloc_retry_s:
                  self._low_match_streak = 0
                  self._next_reloc_retry_s = now + 10.0
                  lm_pts = [lm.xyz for lm in self.graph.landmarks.values()]
                  ok, _, _, rmsg = self.mapper.relocalize(
                      cloud_pts,
                      odom_xyz,
                      odom_rpy,
                      landmarks=lm_pts,
                      base_height_m=body_h,
                  )
                  if ok:
                    self.executive._last_message = rmsg  # noqa: SLF001
                    self.dashboard.update_map3d(self.mapper.get_viewer_payload())
              else:
                self._low_match_streak = 0

        map_xyz, map_yaw = self.mapper.odom_to_map_pose(odom_xyz, odom_rpy[2])
        map_rpy = (odom_rpy[0], odom_rpy[1], map_yaw)
        map_pts = (
            self.mapper.odom_to_map_points(cloud_pts)
            if cloud_pts.size > 0
            else cloud_pts
        )

        on_conn = self.executive.state == MissionState.TRAVERSING_CONNECTOR
        ramp_slope = self.graph.connector_slope_rad(
            self.executive.active_segment(), map_xyz
        )
        perc, depth_preview, back_clear = self.pc_analyzer.analyze_odom_cloud(
            map_pts,
            map_xyz,
            map_rpy,
            on_connector=on_conn,
            connector_slope_rad=ramp_slope,
            timestamp_s=now,
        )

        cmd, status = self.executive.step(
            map_xyz, map_yaw, perc, dt, motion_enabled=self.armed
        )

        vx = cmd.vx_mps
        vy = cmd.vy_mps
        vyaw = cmd.vyaw_rps
        if vx < 0.0 and back_clear <= 0.45:
          vx = 0.0

        can_drive = (
            self.armed
            and state_fresh
            and cloud_fresh
            and status.state
            not in (
                MissionState.IDLE,
                MissionState.PAUSED,
                MissionState.ARRIVED,
                MissionState.ESTOP,
            )
            and cmd.gait in (GaitMode.WALK, GaitMode.CLIMB)
        )

        if can_drive and (
            abs(vx) > 0.01 or abs(vy) > 0.01 or abs(vyaw) > 0.02
        ):
          want_climb = cmd.gait == GaitMode.CLIMB
          if want_climb != self._active_climb_gait:
            self._active_climb_gait = want_climb
            try:
              self.sport.ClassicWalk(want_climb)
            except Exception:  # noqa: BLE001
              pass
          if self._obs_avoid is not None and self._obs_avoid_enabled:
            if not self._api_remote_active:
              try:
                self._obs_avoid.UseRemoteCommandFromApi(True)
                self._api_remote_active = True
              except Exception:  # noqa: BLE001
                self._api_remote_active = False
            if self._api_remote_active:
              ret = self._obs_avoid.Move(vx, vy, vyaw)
            else:
              ret = self.sport.Move(vx, vy, vyaw)
          else:
            ret = self.sport.Move(vx, vy, vyaw)
          self._moving = True
          if isinstance(ret, int) and ret != 0:
            self._last_sport_err = f"Move RPC error {ret}"
          else:
            self._last_sport_err = ""
        elif self._moving:
          self._safe_stop(use_damp=(status.state == MissionState.ESTOP))

        msg = status.message
        if not state_fresh:
          msg = "Waiting for rt/sportmodestate..."
        elif not cloud_fresh:
          msg = "Waiting for 4D LiDAR rt/utlidar/cloud_deskewed..."
        elif (
            not self.armed
            and not self.mapper.recording
            and status.state not in (MissionState.IDLE, MissionState.ARRIVED)
        ):
          msg = f"DISARMED (click ARM Motors to walk): {status.message}"
        elif can_drive and self._last_sport_err:
          msg = f"{status.message} [{self._last_sport_err}]"

        self.dashboard.update_state({
            "armed": self.armed,
            "obs_avoid_enabled": self._obs_avoid_enabled,
            "state": status.state.value,
            "start_landmark_id": status.start_landmark_id,
            "goal_landmark_id": status.goal_landmark_id,
            "current_floor_id": status.current_floor_id,
            "gait": cmd.gait.value,
            "robot_xyz": list(map_xyz),
            "robot_yaw_rad": map_yaw,
            "vx_mps": vx if can_drive else 0.0,
            "vy_mps": vy if can_drive else 0.0,
            "vyaw_rps": vyaw if can_drive else 0.0,
            "distance_remaining_m": status.distance_remaining_m,
            "min_front_clearance_m": perc.min_front_clearance_m,
            "back_clearance_m": back_clear,
            "dropoff_detected": perc.dropoff_detected,
            "waypoints_xyz": [list(wp) for wp in status.waypoints_xyz],
            "depth_preview": depth_preview,
            "sensor_name": "Unitree 4D LiDAR L1",
            "message": msg,
        })

        if loop_idx % 10 == 0:
          self.dashboard.update_map3d(self.mapper.get_viewer_payload())

        elapsed = time.monotonic() - now
        if elapsed < dt_loop:
          time.sleep(dt_loop - elapsed)
    finally:
      self.shutdown()

  def stop(self) -> None:
    self._running = False

  def shutdown(self) -> None:
    self._running = False
    self._safe_stop(use_damp=False)
    self.dashboard.stop()


def main() -> None:
  parser = argparse.ArgumentParser(description="Unitree Go2 Edu Campus Navigator")
  parser.add_argument("--iface", default="eth0", help="CycloneDDS Ethernet interface")
  parser.add_argument(
      "--config",
      default=str(_REPO_ROOT / "config" / "real_campus_landmarks.yaml"),
      help="Path to campus landmarks YAML",
  )
  parser.add_argument(
      "--map-file",
      default=str(_REPO_ROOT / "maps" / "campus_3d_map.npz"),
      help="Path to persistent 3D LiDAR voxel map (.npz)",
  )
  parser.add_argument("--host", default="0.0.0.0", help="Dashboard bind host")
  parser.add_argument("--port", type=int, default=8090, help="Dashboard HTTP port")
  parser.add_argument(
      "--armed", action="store_true", help="Arm motors immediately at startup"
  )
  parser.add_argument(
      "--allow-damp",
      action="store_true",
      help="Allow E-STOP to engage Damp() instead of BalanceStand()",
  )
  parser.add_argument(
      "--max-speed", type=float, default=0.45, help="Max walk speed (m/s)"
  )
  args = parser.parse_args()

  runner = Go2RobotRunner(
      iface=args.iface,
      config_path=pathlib.Path(args.config),
      map_path=pathlib.Path(args.map_file),
      host=args.host,
      port=args.port,
      armed=args.armed,
      allow_damp=args.allow_damp,
      max_speed=args.max_speed,
  )

  def _handle_sig(signum: int, frame: object) -> None:
    del signum, frame
    runner.stop()

  signal.signal(signal.SIGINT, _handle_sig)
  signal.signal(signal.SIGTERM, _handle_sig)
  runner.run()


if __name__ == "__main__":
  main()
