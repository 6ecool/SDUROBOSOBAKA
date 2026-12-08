"""Shared Snapshot and Event messages between sim_plugin.py and viewer_plugin.py."""

from __future__ import annotations

import dataclasses
from mujoco.studio import messages


@dataclasses.dataclass(frozen=True)
class NavConfig(messages.Snapshot):
  """UI -> sim: campus scene and planner parameters."""

  obstacle_count: int = 2
  obstacle_seed: int = 0
  spawn_landmark_id: str = "1f_lobby"
  max_walk_speed_mps: float = 0.65
  rebuild_scene: bool = False


@dataclasses.dataclass(frozen=True)
class DispatchMissionEvent(messages.Event):
  """UI -> sim: start autonomous Point-A to Point-B mission."""

  start_landmark_id: str = "current"
  goal_landmark_id: str = "2f_robotics_lab"


@dataclasses.dataclass(frozen=True)
class NavControlEvent(messages.Event):
  """UI -> sim: pause, resume, estop, clear_estop, or reset."""

  action: str = "pause"


@dataclasses.dataclass(frozen=True)
class BakeEvent(messages.Event):
  """UI -> sim: write the procedural campus scene into scene.xml."""


@dataclasses.dataclass(frozen=True)
class NavTelemetry(messages.Snapshot):
  """sim -> UI: live robot state, floor, gait, and obstacle telemetry."""

  sim_time: float = 0.0
  mission_state: str = "IDLE"
  current_floor_id: int = 1
  gait: str = "STAND"
  robot_x: float = 0.0
  robot_y: float = 0.0
  robot_z: float = 0.28
  robot_yaw_rad: float = 0.0
  vx_mps: float = 0.0
  vyaw_rps: float = 0.0
  distance_remaining_m: float = 0.0
  min_front_clearance_m: float = 4.5
  dropoff_detected: bool = False
  dashboard_port: int = 8090
  start_landmark_id: str = "current"
  goal_landmark_id: str = "2f_robotics_lab"
  message: str = "Ready"
