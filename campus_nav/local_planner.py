"""Smooth Pure-Pursuit + VFH obstacle avoidance local planner for Unitree Go2."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

from campus_nav.campus_graph import RouteSegment
from campus_nav.depth_perception import PerceptionSummary


class GaitMode(str, Enum):
  """High-level locomotion gait selected by the local planner."""

  STAND = "STAND"
  WALK = "WALK"
  CLIMB = "CLIMB"
  DAMP = "DAMP"


@dataclass(frozen=True)
class VelocityCommand:
  """Body-frame velocity command and target gait mode for SportMode."""

  vx_mps: float
  vy_mps: float
  vyaw_rps: float
  gait: GaitMode
  lookahead_xyz: tuple[float, float, float]


def wrap_angle(angle_rad: float) -> float:
  """Wraps an angle in radians to [-pi, pi]."""
  return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


class QuadrupedLocalPlanner:
  """Combines Pure-Pursuit path tracking, VFH avoidance, and slew limiting."""

  def __init__(
      self,
      max_walk_speed_mps: float = 0.65,
      max_climb_speed_mps: float = 0.40,
      max_lateral_speed_mps: float = 0.18,
      max_yaw_rate_rps: float = 1.05,
      emergency_stop_dist_m: float = 0.36,
      caution_dist_m: float = 1.25,
      max_accel_xy_mps2: float = 1.10,
      max_accel_yaw_rps2: float = 2.20,
  ) -> None:
    self.max_walk_speed_mps = float(max_walk_speed_mps)
    self.max_climb_speed_mps = float(max_climb_speed_mps)
    self.max_lateral_speed_mps = float(max_lateral_speed_mps)
    self.max_yaw_rate_rps = float(max_yaw_rate_rps)
    self.emergency_stop_dist_m = float(emergency_stop_dist_m)
    self.caution_dist_m = float(caution_dist_m)
    self.max_accel_xy_mps2 = float(max_accel_xy_mps2)
    self.max_accel_yaw_rps2 = float(max_accel_yaw_rps2)

    self._prev_vx = 0.0
    self._prev_vy = 0.0
    self._prev_vyaw = 0.0
    self._avoid_turn_dir = 0.0
    self._avoid_hold_timer = 0.0

  def reset(self) -> None:
    self._prev_vx = 0.0
    self._prev_vy = 0.0
    self._prev_vyaw = 0.0
    self._avoid_turn_dir = 0.0
    self._avoid_hold_timer = 0.0

  @staticmethod
  def _select_lookahead_point(
      robot_xy: tuple[float, float],
      waypoints: tuple[tuple[float, float, float], ...],
      lookahead_m: float,
      progress_idx: int,
  ) -> tuple[tuple[float, float, float], int]:
    """Projects robot onto polyline and steps lookahead_m strictly forward."""
    if not waypoints:
      return (robot_xy[0], robot_xy[1], 0.0), 0
    if len(waypoints) == 1:
      return waypoints[0], 0

    rx, ry = robot_xy
    start_i = max(0, min(progress_idx - 1, len(waypoints) - 2))
    end_i = min(len(waypoints) - 1, start_i + 12)

    best_i = start_i
    best_d2 = math.inf
    best_pt = waypoints[start_i]
    for i in range(start_i, end_i):
      ax, ay, az = waypoints[i]
      bx, by, bz = waypoints[i + 1]
      sx, sy = bx - ax, by - ay
      seg_len2 = sx * sx + sy * sy
      t = (
          0.0
          if seg_len2 < 1e-9
          else max(0.0, min(1.0, ((rx - ax) * sx + (ry - ay) * sy) / seg_len2))
      )
      px = ax + t * sx
      py = ay + t * sy
      pz = az + t * (bz - az)
      d2 = (rx - px) ** 2 + (ry - py) ** 2
      if d2 <= best_d2 + 1e-6:
        best_d2 = d2
        best_i = i
        best_pt = (px, py, pz)

    accum = 0.0
    cur_x, cur_y, cur_z = best_pt
    for j in range(best_i, len(waypoints) - 1):
      nx, ny, nz = waypoints[j + 1]
      seg_d = math.hypot(nx - cur_x, ny - cur_y)
      if accum + seg_d >= lookahead_m and seg_d > 1e-6:
        alpha = (lookahead_m - accum) / seg_d
        return (
            (
                cur_x + alpha * (nx - cur_x),
                cur_y + alpha * (ny - cur_y),
                cur_z + alpha * (nz - cur_z),
            ),
            best_i,
        )
      accum += seg_d
      cur_x, cur_y, cur_z = nx, ny, nz

    return waypoints[-1], best_i

  def _apply_slew(
      self, vx: float, vy: float, vyaw: float, dt: float
  ) -> tuple[float, float, float]:
    dt = max(1e-3, min(0.25, dt))
    dv_xy = self.max_accel_xy_mps2 * dt
    dv_yaw = self.max_accel_yaw_rps2 * dt

    vx_out = max(self._prev_vx - dv_xy, min(self._prev_vx + dv_xy, vx))
    vy_out = max(self._prev_vy - dv_xy, min(self._prev_vy + dv_xy, vy))
    vyaw_out = max(self._prev_vyaw - dv_yaw, min(self._prev_vyaw + dv_yaw, vyaw))

    self._prev_vx = vx_out
    self._prev_vy = vy_out
    self._prev_vyaw = vyaw_out
    return vx_out, vy_out, vyaw_out

  def compute_velocity(
      self,
      robot_xyz: tuple[float, float, float],
      robot_yaw_rad: float,
      segment: RouteSegment,
      perception: PerceptionSummary | None,
      dt: float,
      progress_idx: int = 0,
      *,
      align_only_to_xyz: tuple[float, float, float] | None = None,
  ) -> tuple[VelocityCommand, int]:
    is_connector = segment.kind == "connector"
    gait = GaitMode.CLIMB if is_connector else GaitMode.WALK

    if align_only_to_xyz is not None:
      dx = align_only_to_xyz[0] - robot_xyz[0]
      dy = align_only_to_xyz[1] - robot_xyz[1]
      desired_heading = math.atan2(dy, dx)
      heading_err = wrap_angle(desired_heading - robot_yaw_rad)
      vyaw_raw = max(
          -self.max_yaw_rate_rps, min(self.max_yaw_rate_rps, 1.6 * heading_err)
      )
      vx, vy, vyaw = self._apply_slew(0.0, 0.0, vyaw_raw, dt)
      return (
          VelocityCommand(
              vx_mps=vx,
              vy_mps=vy,
              vyaw_rps=vyaw,
              gait=GaitMode.WALK,
              lookahead_xyz=align_only_to_xyz,
          ),
          progress_idx,
      )

    goal_xyz = segment.waypoints_xyz[-1]
    dist_to_end = math.hypot(
        goal_xyz[0] - robot_xyz[0], goal_xyz[1] - robot_xyz[1]
    )
    lookahead_dist = (
        0.58 if is_connector else min(0.56, max(0.28, 0.65 * dist_to_end))
    )
    target_xyz, new_progress = self._select_lookahead_point(
        robot_xyz[:2], segment.waypoints_xyz, lookahead_dist, progress_idx
    )

    dx = target_xyz[0] - robot_xyz[0]
    dy = target_xyz[1] - robot_xyz[1]
    dist_to_target = math.hypot(dx, dy)

    desired_heading = math.atan2(dy, dx)
    heading_err = wrap_angle(desired_heading - robot_yaw_rad)

    # Reactive VFH-style obstacle steering on flat floor segments
    steer_heading_err = heading_err
    speed_scale = 1.0
    front_clear_val = perception.min_front_clearance_m if perception is not None else 4.5
    if perception is not None and not is_connector:
      if perception.dropoff_detected:
        vx, vy, vyaw = self._apply_slew(0.0, 0.0, 0.0, dt)
        return (
            VelocityCommand(
                vx_mps=vx,
                vy_mps=vy,
                vyaw_rps=vyaw,
                gait=GaitMode.STAND,
                lookahead_xyz=target_xyz,
            ),
            new_progress,
        )

      front_clear = perception.min_front_clearance_m
      if front_clear < self.emergency_stop_dist_m:
        if self._avoid_hold_timer <= 0.0 or self._avoid_turn_dir == 0.0:
          left_clear = sum(
              c
              for a, c in zip(
                  perception.sector_angles_rad, perception.sector_clearances_m
              )
              if a > 0.1
          )
          right_clear = sum(
              c
              for a, c in zip(
                  perception.sector_angles_rad, perception.sector_clearances_m
              )
              if a < -0.1
          )
          self._avoid_turn_dir = 1.0 if left_clear >= right_clear else -1.0
          self._avoid_hold_timer = 1.0
        self._avoid_hold_timer = max(0.0, self._avoid_hold_timer - dt)
        vx, vy, vyaw = self._apply_slew(
            -0.16,
            0.12 * self._avoid_turn_dir,
            0.75 * self._avoid_turn_dir,
            dt,
        )
        return (
            VelocityCommand(
                vx_mps=vx,
                vy_mps=vy,
                vyaw_rps=vyaw,
                gait=gait,
                lookahead_xyz=target_xyz,
            ),
            new_progress,
        )

      if self._avoid_hold_timer > 0.0:
        self._avoid_hold_timer = max(0.0, self._avoid_hold_timer - dt)
        if self._avoid_hold_timer == 0.0:
          self._avoid_turn_dir = 0.0

      if front_clear < self.caution_dist_m and abs(heading_err) < 0.9:
        # Score candidate steering directions combining path alignment + sector clearance
        best_score = -1e9
        best_ang = heading_err
        for ang, clr in zip(
            perception.sector_angles_rad, perception.sector_clearances_m
        ):
          if clr < 0.42:
            continue
          goal_cost = abs(wrap_angle(ang - heading_err))
          near_pen = 0.65 if clr < 0.70 else 0.0
          score = min(clr, 2.8) * 1.35 - goal_cost * 1.65 - near_pen
          if score > best_score:
            best_score = score
            best_ang = ang
        steer_heading_err = best_ang
        speed_scale = max(
            0.35, min(1.0, (front_clear - 0.30) / (self.caution_dist_m - 0.30))
        )

    max_v = (
        self.max_climb_speed_mps if is_connector else self.max_walk_speed_mps
    )

    # Slow down smoothly near final landmark, keep momentum across intermediate transitions
    min_brake = 0.38 if segment.target_yaw_rad is not None else 0.62
    goal_brake = min(1.0, max(min_brake, dist_to_end / 0.85))
    turn_brake = max(0.0, 1.0 - abs(steer_heading_err) / 0.85)
    if abs(steer_heading_err) > 0.70:
      vx_raw = 0.0
      vyaw_raw = math.copysign(
          min(self.max_yaw_rate_rps, max(0.55, 1.6 * abs(steer_heading_err))),
          steer_heading_err,
      )
    elif dist_to_target < 0.08:
      vx_raw = 0.0
      vyaw_raw = 0.0
    else:
      vx_raw = max_v * speed_scale * goal_brake * turn_brake
      if dist_to_end > 0.25:
        vx_raw = max(0.24, vx_raw)
      vyaw_raw = max(
          -self.max_yaw_rate_rps,
          min(self.max_yaw_rate_rps, 1.45 * steer_heading_err),
      )

    # Light lateral correction when tightly tracking connector centerline or straight hallway
    vy_raw = 0.0
    if dist_to_target > 0.12 and abs(steer_heading_err) <= 0.70:
      err_y_body = -math.sin(robot_yaw_rad) * dx + math.cos(robot_yaw_rad) * dy
      if is_connector:
        vy_raw = max(-0.08, min(0.08, 0.35 * err_y_body))
      elif (
          dist_to_end > 0.25
          and abs(steer_heading_err) < 0.45
          and front_clear_val > 0.85
      ):
        vy_raw = max(-0.08, min(0.08, 0.30 * err_y_body))

    vx, vy, vyaw = self._apply_slew(vx_raw, vy_raw, vyaw_raw, dt)
    return (
        VelocityCommand(
            vx_mps=vx,
            vy_mps=vy,
            vyaw_rps=vyaw,
            gait=gait,
            lookahead_xyz=target_xyz,
        ),
        new_progress,
    )
