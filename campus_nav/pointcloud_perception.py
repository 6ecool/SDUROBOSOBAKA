"""Unitree 4D LiDAR L1 / PointCloud2 obstacle perception (Python 3.8+ compatible)."""

from __future__ import annotations

import math
import re
import numpy as np

from campus_nav.depth_perception import PerceptionSummary


class PointCloudObstacleAnalyzer:
  """Converts odom-frame PointCloud2 scans into gravity-aligned clearance sectors."""

  def __init__(
      self,
      nominal_base_height_m: float = 0.30,
      max_range_m: float = 4.5,
      self_box_half_xy: tuple[float, float] = (0.42, 0.24),
      n_sectors: int = 9,
      fov_half_angle_rad: float = math.radians(48.0),
      preview_shape: tuple[int, int] = (24, 32),
  ) -> None:
    self.nominal_base_height_m = float(nominal_base_height_m)
    self.max_range_m = float(max_range_m)
    self.self_box_half_x = float(self_box_half_xy[0])
    self.self_box_half_y = float(self_box_half_xy[1])
    self.n_sectors = int(n_sectors)
    self.fov_half_angle_rad = float(fov_half_angle_rad)
    self.preview_h, self.preview_w = int(preview_shape[0]), int(preview_shape[1])

    angles = np.linspace(
        -self.fov_half_angle_rad, self.fov_half_angle_rad, self.n_sectors
    )
    self.sector_angles = tuple(float(a) for a in angles)
    self._sector_edges = np.linspace(
        -self.fov_half_angle_rad - 0.12,
        self.fov_half_angle_rad + 0.12,
        self.n_sectors + 1,
    )

  @staticmethod
  def parse_pointcloud2_xyz(msg: object) -> np.ndarray:
    """Extracts finite (N, 3) float32 points from unitree_sdk2py or ROS 2 PointCloud2."""
    point_step = int(getattr(msg, "point_step", 0))
    if point_step < 12:
      return np.empty((0, 3), dtype=np.float32)

    fields = getattr(msg, "fields", ())
    offsets = {str(f.name): int(f.offset) for f in fields}
    if not all(k in offsets for k in ("x", "y", "z")):
      return np.empty((0, 3), dtype=np.float32)

    raw_bytes = bytes(getattr(msg, "data", b""))
    raw = np.frombuffer(raw_bytes, dtype=np.uint8)
    n_pts = len(raw) // point_step
    if n_pts == 0:
      return np.empty((0, 3), dtype=np.float32)

    table = raw[: n_pts * point_step].reshape(n_pts, point_step)
    cols = [
        table[:, offsets[axis] : offsets[axis] + 4]
        .copy()
        .view(np.float32)
        .ravel()
        for axis in ("x", "y", "z")
    ]
    xyz = np.stack(cols, axis=1).astype(np.float32)
    finite = np.isfinite(xyz).all(axis=1) & np.any(xyz != 0.0, axis=1)
    return xyz[finite]

  def analyze_odom_cloud(
      self,
      pts_odom_xyz: np.ndarray,
      robot_xyz: tuple[float, float, float],
      robot_rpy: tuple[float, float, float],
      *,
      on_connector: bool = False,
      connector_slope_rad: float = 0.0,
      timestamp_s: float = 0.0,
  ) -> tuple[PerceptionSummary, list[list[float]], float]:
    """Filters odom PointCloud2 points into front sectors, preview grid, and rear clearance."""
    preview = np.full(
        (self.preview_h, self.preview_w), self.max_range_m, dtype=np.float32
    )
    if pts_odom_xyz.size == 0:
      summary = PerceptionSummary(
          min_front_clearance_m=self.max_range_m,
          sector_angles_rad=self.sector_angles,
          sector_clearances_m=tuple([self.max_range_m] * self.n_sectors),
          obstacle_points_body_xy=(),
          dropoff_detected=False,
          timestamp_s=float(timestamp_s),
      )
      return summary, np.round(preview, 2).tolist(), self.max_range_m

    rx, ry, rz = float(robot_xyz[0]), float(robot_xyz[1]), float(robot_xyz[2])
    yaw = float(robot_rpy[2])
    cy, sy = math.cos(yaw), math.sin(yaw)

    dx = pts_odom_xyz[:, 0] - rx
    dy = pts_odom_xyz[:, 1] - ry
    dz = pts_odom_xyz[:, 2] - rz

    # Rotate odom delta by -yaw into gravity-aligned horizontal robot body frame
    bx = cy * dx + sy * dy
    by = -sy * dx + cy * dy
    h_above_ground = dz + self.nominal_base_height_m

    not_self = ~(
        (np.abs(bx) < self.self_box_half_x)
        & (np.abs(by) < self.self_box_half_y)
    )
    ranges_xy = np.hypot(bx, by)
    in_range = not_self & (ranges_xy <= self.max_range_m)

    if on_connector:
      slope_tan = math.tan(connector_slope_rad)
      h_rel = h_above_ground - bx * slope_tan
      z_min_obs = 0.20
      max_lateral = 0.68
    else:
      h_rel = h_above_ground
      z_min_obs = 0.16
      max_lateral = 1.35

    obs_mask = (
        in_range
        & (bx >= 0.20)
        & (bx <= 3.50)
        & (np.abs(by) <= max_lateral)
        & (h_rel >= z_min_obs)
        & (h_rel <= 0.85)
    )
    obs_xy = np.stack([bx[obs_mask], by[obs_mask]], axis=1)

    # Rear safety corridor check before permitting reverse recovery
    back_mask = (
        in_range
        & (bx <= -0.38)
        & (bx >= -1.50)
        & (np.abs(by) <= 0.28)
        & (h_rel >= z_min_obs)
        & (h_rel <= 0.85)
    )
    back_clearance = (
        float(np.min(-bx[back_mask])) if np.any(back_mask) else self.max_range_m
    )

    sector_clear = np.full(self.n_sectors, self.max_range_m, dtype=np.float64)
    min_front = self.max_range_m
    if len(obs_xy) > 0:
      obs_r = np.hypot(obs_xy[:, 0], obs_xy[:, 1])
      obs_a = np.arctan2(obs_xy[:, 1], obs_xy[:, 0])
      bin_idx = np.searchsorted(self._sector_edges, obs_a) - 1
      for s in range(self.n_sectors):
        in_bin = obs_r[bin_idx == s]
        if len(in_bin) > 0:
          sector_clear[s] = float(np.min(in_bin))
      corridor_hits = obs_r[np.abs(obs_xy[:, 1]) <= 0.34]
      if len(corridor_hits) > 0:
        min_front = float(np.min(corridor_hits))

    # Build 24x32 forward depth preview heatmap for the web dashboard
    fwd_mask = in_range & (bx > 0.18) & (h_above_ground > -0.15) & (h_above_ground < 0.85)
    if np.any(fwd_mask):
      fx_pts = bx[fwd_mask]
      fy_pts = by[fwd_mask]
      fz_pts = h_above_ground[fwd_mask]
      az = np.arctan2(fy_pts, fx_pts)
      in_fov = np.abs(az) <= self.fov_half_angle_rad
      if np.any(in_fov):
        # Left (+az) -> column 0, Right (-az) -> column W-1
        u_idx = np.clip(
            ((self.fov_half_angle_rad - az[in_fov]) / (2.0 * self.fov_half_angle_rad) * (self.preview_w - 1)).astype(np.int32),
            0,
            self.preview_w - 1,
        )
        # Higher points -> row 0, ground -> row H-1
        v_idx = np.clip(
            ((0.85 - fz_pts[in_fov]) / 1.0 * (self.preview_h - 1)).astype(np.int32),
            0,
            self.preview_h - 1,
        )
        dist_pts = np.hypot(fx_pts[in_fov], fy_pts[in_fov])
        np.minimum.at(preview, (v_idx, u_idx), dist_pts)

    obs_list: list[tuple[float, float]] = []
    if len(obs_xy) > 0:
      step = max(1, len(obs_xy) // 64)
      for pt in obs_xy[::step][:64]:
        obs_list.append((float(pt[0]), float(pt[1])))

    summary = PerceptionSummary(
        min_front_clearance_m=float(min_front),
        sector_angles_rad=self.sector_angles,
        sector_clearances_m=tuple(float(v) for v in sector_clear),
        obstacle_points_body_xy=tuple(obs_list),
        dropoff_detected=False,
        timestamp_s=float(timestamp_s),
    )
    return summary, np.round(preview, 2).tolist(), back_clearance


def slugify_landmark_id(name: str) -> str:
  """Converts a human-readable landmark name into a stable YAML identifier."""
  cleaned = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
  return cleaned or "waypoint"
