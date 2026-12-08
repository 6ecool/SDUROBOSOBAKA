"""Multi-floor Point-A to Point-B mission finite state machine."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

from campus_nav.campus_graph import CampusGraph, RouteSegment
from campus_nav.depth_perception import PerceptionSummary
from campus_nav.local_planner import (
    GaitMode,
    QuadrupedLocalPlanner,
    VelocityCommand,
    wrap_angle,
)


class MissionState(str, Enum):
  """Top-level multi-floor navigation mission state."""

  IDLE = "IDLE"
  NAVIGATING_TO_START = "NAVIGATING_TO_START"
  NAVIGATING_FLOOR = "NAVIGATING_FLOOR"
  ALIGNING_CONNECTOR = "ALIGNING_CONNECTOR"
  TRAVERSING_CONNECTOR = "TRAVERSING_CONNECTOR"
  ARRIVED = "ARRIVED"
  PAUSED = "PAUSED"
  ESTOP = "ESTOP"


@dataclass(frozen=True)
class MissionStatus:
  """Immutable snapshot of current Point-A -> Point-B mission state."""

  state: MissionState
  start_landmark_id: str
  goal_landmark_id: str
  current_floor_id: int
  active_segment_idx: int
  total_segments: int
  gait: GaitMode
  vx_mps: float
  vy_mps: float
  vyaw_rps: float
  distance_remaining_m: float
  min_front_clearance_m: float
  dropoff_detected: bool
  lookahead_xyz: tuple[float, float, float]
  waypoints_xyz: tuple[tuple[float, float, float], ...]
  message: str


class MultiFloorMissionExecutive:
  """Coordinates multi-floor route transitions and safety stops."""

  def __init__(
      self,
      graph: CampusGraph,
      planner: QuadrupedLocalPlanner | None = None,
      goal_tolerance_m: float = 0.22,
      connector_tolerance_m: float = 0.34,
  ) -> None:
    self.graph = graph
    self.planner = planner or QuadrupedLocalPlanner()
    self.goal_tolerance_m = float(goal_tolerance_m)
    self.connector_tolerance_m = float(connector_tolerance_m)

    self.state = MissionState.IDLE
    self._pre_pause_state = MissionState.IDLE
    self.start_landmark_id = "current"
    self.goal_landmark_id = ""
    self.segments: list[RouteSegment] = []
    self.seg_idx = 0
    self.progress_idx = 0
    self._has_visiting_start_leg = False
    self._connector_aligned = False
    self._elapsed_s = 0.0
    self._anchor_xy: tuple[float, float] | None = None
    self._anchor_time_s = 0.0
    self._last_replan_time_s = -10.0
    self._last_message = "Ready for Point A -> Point B dispatch"

  def dispatch(
      self,
      current_xyz: tuple[float, float, float],
      start_landmark_id: str | None,
      goal_landmark_id: str,
  ) -> list[RouteSegment]:
    if self.state == MissionState.ESTOP:
      raise RuntimeError("Cannot dispatch while E-STOP is active")

    self.graph.clear_dynamic_obstacles()
    current_floor = self.graph.infer_floor(current_xyz[2])
    start_id = start_landmark_id or "current"
    segments = self.graph.plan_mission(
        current_xyz, current_floor, start_id, goal_landmark_id
    )
    self.segments = segments
    self.seg_idx = 0
    self.progress_idx = 0
    self._connector_aligned = False
    self._anchor_xy = current_xyz[:2]
    self._anchor_time_s = self._elapsed_s
    self._last_replan_time_s = -10.0
    self.start_landmark_id = start_id
    self.goal_landmark_id = goal_landmark_id
    self.planner.reset()

    # Check if first leg goes to Point A before Point B
    self._has_visiting_start_leg = (
        start_id != "current"
        and start_id != goal_landmark_id
        and len(segments) > 1
        and math.hypot(
            current_xyz[0] - self.graph.landmarks[start_id].xyz[0],
            current_xyz[1] - self.graph.landmarks[start_id].xyz[1],
        )
        > 0.55
    )
    self._set_state_for_active_segment()
    goal_name = self.graph.landmarks[goal_landmark_id].name
    self._last_message = f"Navigating to {goal_name}"
    return segments

  def _set_state_for_active_segment(self) -> None:
    if self.seg_idx >= len(self.segments):
      self.state = MissionState.ARRIVED
      return
    seg = self.segments[self.seg_idx]
    if seg.kind == "connector":
      self._connector_aligned = False
      self.state = MissionState.ALIGNING_CONNECTOR
    elif self._has_visiting_start_leg and self.seg_idx == 0:
      self.state = MissionState.NAVIGATING_TO_START
    else:
      self.state = MissionState.NAVIGATING_FLOOR

  def pause(self) -> None:
    if self.state not in (
        MissionState.IDLE,
        MissionState.ARRIVED,
        MissionState.PAUSED,
        MissionState.ESTOP,
    ):
      self._pre_pause_state = self.state
      self.state = MissionState.PAUSED
      self.planner.reset()
      self._last_message = "Mission paused"

  def resume(self) -> None:
    if self.state == MissionState.PAUSED:
      self.state = self._pre_pause_state
      self._last_message = "Mission resumed"

  def estop(self) -> None:
    self.state = MissionState.ESTOP
    self.planner.reset()
    self._last_message = "EMERGENCY STOP ACTIVE"

  def clear_estop(self) -> None:
    if self.state == MissionState.ESTOP:
      self.segments = []
      self.seg_idx = 0
      self.progress_idx = 0
      self.state = MissionState.IDLE
      self.planner.reset()
      self._last_message = "E-STOP cleared; standing ready"

  def cancel(self) -> None:
    if self.state != MissionState.ESTOP:
      self.graph.clear_dynamic_obstacles()
      self.segments = []
      self.seg_idx = 0
      self.progress_idx = 0
      self._anchor_xy = None
      self.state = MissionState.IDLE
      self.planner.reset()
      self._last_message = "Mission cancelled"

  def active_segment(self) -> RouteSegment | None:
    if 0 <= self.seg_idx < len(self.segments):
      return self.segments[self.seg_idx]
    return None

  def all_waypoints(self) -> tuple[tuple[float, float, float], ...]:
    pts: list[tuple[float, float, float]] = []
    for seg in self.segments[self.seg_idx :]:
      pts.extend(seg.waypoints_xyz)
    return tuple(pts)

  def _distance_remaining(self, robot_xyz: tuple[float, float, float]) -> float:
    if not self.segments or self.seg_idx >= len(self.segments):
      return 0.0
    total = 0.0
    cur = robot_xyz
    for seg in self.segments[self.seg_idx :]:
      start_i = self.progress_idx if seg is self.segments[self.seg_idx] else 0
      for wp in seg.waypoints_xyz[start_i:]:
        total += math.sqrt(
            (wp[0] - cur[0]) ** 2 + (wp[1] - cur[1]) ** 2 + (wp[2] - cur[2]) ** 2
        )
        cur = wp
    return float(total)

  def step(
      self,
      robot_xyz: tuple[float, float, float],
      robot_yaw_rad: float,
      perception: PerceptionSummary | None,
      dt: float,
      *,
      motion_enabled: bool = True,
  ) -> tuple[VelocityCommand, MissionStatus]:
    self._elapsed_s += max(0.0, dt)
    current_floor = self.graph.infer_floor(robot_xyz[2])
    min_clear = (
        perception.min_front_clearance_m if perception is not None else 4.5
    )
    dropoff = perception.dropoff_detected if perception is not None else False

    if self.state == MissionState.ESTOP:
      cmd = VelocityCommand(0.0, 0.0, 0.0, GaitMode.DAMP, robot_xyz)
      return cmd, self._build_status(
          current_floor, cmd, 0.0, min_clear, dropoff
      )

    if self.state in (MissionState.IDLE, MissionState.PAUSED, MissionState.ARRIVED):
      cmd = VelocityCommand(0.0, 0.0, 0.0, GaitMode.STAND, robot_xyz)
      return cmd, self._build_status(
          current_floor,
          cmd,
          self._distance_remaining(robot_xyz),
          min_clear,
          dropoff,
      )

    if not motion_enabled:
      self._anchor_xy = robot_xyz[:2]
      self._anchor_time_s = self._elapsed_s
      self.planner.reset()
      cmd = VelocityCommand(0.0, 0.0, 0.0, GaitMode.STAND, robot_xyz)
      return cmd, self._build_status(
          current_floor,
          cmd,
          self._distance_remaining(robot_xyz),
          min_clear,
          dropoff,
      )

    seg = self.active_segment()
    if seg is None:
      self.state = MissionState.ARRIVED
      cmd = VelocityCommand(0.0, 0.0, 0.0, GaitMode.STAND, robot_xyz)
      return cmd, self._build_status(
          current_floor, cmd, 0.0, min_clear, dropoff
      )

    end_wp = seg.waypoints_xyz[-1]
    dist_to_end = math.hypot(end_wp[0] - robot_xyz[0], end_wp[1] - robot_xyz[1])
    tol = (
        self.connector_tolerance_m
        if seg.kind == "connector"
        else self.goal_tolerance_m
    )

    if seg.kind == "connector" and not self._connector_aligned:
      # Align cleanly toward ramp start before stepping onto sloped surface
      align_pt = seg.waypoints_xyz[min(1, len(seg.waypoints_xyz) - 1)]
      desired_yaw = math.atan2(
          align_pt[1] - robot_xyz[1], align_pt[0] - robot_xyz[0]
      )
      if abs(wrap_angle(desired_yaw - robot_yaw_rad)) < 0.22:
        self._connector_aligned = True
        self.state = MissionState.TRAVERSING_CONNECTOR
        self._last_message = f"Traversing {seg.connector_id or 'connector'}"
      else:
        cmd, self.progress_idx = self.planner.compute_velocity(
            robot_xyz,
            robot_yaw_rad,
            seg,
            perception,
            dt,
            self.progress_idx,
            align_only_to_xyz=align_pt,
        )
        return cmd, self._build_status(
            current_floor,
            cmd,
            self._distance_remaining(robot_xyz),
            min_clear,
            dropoff,
        )

    z_ok = (
        abs(robot_xyz[2] - end_wp[2]) <= 0.75
        if seg.kind == "connector"
        else (current_floor == seg.floor_id or abs(robot_xyz[2] - end_wp[2]) <= 0.90)
    )
    if dist_to_end <= tol and z_ok:
      self.seg_idx += 1
      self.progress_idx = 0
      if self.seg_idx >= len(self.segments):
        self.state = MissionState.ARRIVED
        self.planner.reset()
        goal_name = (
            self.graph.landmarks[self.goal_landmark_id].name
            if self.goal_landmark_id in self.graph.landmarks
            else "Destination"
        )
        self._last_message = f"Arrived at {goal_name}"
        cmd = VelocityCommand(0.0, 0.0, 0.0, GaitMode.STAND, end_wp)
        return cmd, self._build_status(
            current_floor, cmd, 0.0, min_clear, dropoff
        )
      self._set_state_for_active_segment()
      seg = self.segments[self.seg_idx]
      self._anchor_xy = robot_xyz[:2]
      self._anchor_time_s = self._elapsed_s

    if seg.kind == "floor":
      if self._anchor_xy is None:
        self._anchor_xy = robot_xyz[:2]
        self._anchor_time_s = self._elapsed_s
      elif (
          math.hypot(
              robot_xyz[0] - self._anchor_xy[0],
              robot_xyz[1] - self._anchor_xy[1],
          )
          >= 0.18
      ):
        self._anchor_xy = robot_xyz[:2]
        self._anchor_time_s = self._elapsed_s

      if perception is not None and perception.obstacle_points_body_xy:
        self.graph.register_obstacles_from_body(
            seg.floor_id,
            robot_xyz,
            robot_yaw_rad,
            perception.obstacle_points_body_xy,
        )

      stalled = (self._elapsed_s - self._anchor_time_s) >= 2.2
      blocked = self.graph.is_segment_blocked(seg, self.progress_idx)
      if (blocked or stalled) and (
          self._elapsed_s - self._last_replan_time_s
      ) >= 0.6:
        if stalled and perception is not None and perception.obstacle_points_body_xy:
          self.graph.register_obstacles_from_body(
              seg.floor_id,
              robot_xyz,
              robot_yaw_rad,
              perception.obstacle_points_body_xy,
              min_hits=1,
          )
        try:
          z_floor = self.graph.floors[seg.floor_id].z_m
          new_pts_2d = self.graph.plan_floor_path(
              seg.floor_id, robot_xyz[:2], seg.waypoints_xyz[-1][:2]
          )
          seg = RouteSegment(
              kind="floor",
              floor_id=seg.floor_id,
              waypoints_xyz=tuple((x, y, z_floor) for x, y in new_pts_2d),
              target_yaw_rad=seg.target_yaw_rad,
          )
          self.segments[self.seg_idx] = seg
          self.progress_idx = 0
          self._last_replan_time_s = self._elapsed_s
          self._anchor_xy = robot_xyz[:2]
          self._anchor_time_s = self._elapsed_s
          self._last_message = "Replanning around obstacle"
        except Exception:  # noqa: BLE001
          self._last_replan_time_s = self._elapsed_s
          self._anchor_time_s = self._elapsed_s

    cmd, self.progress_idx = self.planner.compute_velocity(
        robot_xyz, robot_yaw_rad, seg, perception, dt, self.progress_idx
    )
    return cmd, self._build_status(
        current_floor,
        cmd,
        self._distance_remaining(robot_xyz),
        min_clear,
        dropoff,
    )

  def _build_status(
      self,
      current_floor_id: int,
      cmd: VelocityCommand,
      dist_remaining_m: float,
      min_clear_m: float,
      dropoff_detected: bool,
  ) -> MissionStatus:
    return MissionStatus(
        state=self.state,
        start_landmark_id=self.start_landmark_id,
        goal_landmark_id=self.goal_landmark_id,
        current_floor_id=current_floor_id,
        active_segment_idx=self.seg_idx,
        total_segments=len(self.segments),
        gait=cmd.gait,
        vx_mps=cmd.vx_mps,
        vy_mps=cmd.vy_mps,
        vyaw_rps=cmd.vyaw_rps,
        distance_remaining_m=dist_remaining_m,
        min_front_clearance_m=min_clear_m,
        dropoff_detected=dropoff_detected,
        lookahead_xyz=cmd.lookahead_xyz,
        waypoints_xyz=self.all_waypoints(),
        message=self._last_message,
    )
