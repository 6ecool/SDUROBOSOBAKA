"""RealSense D435i/D455 metric depth perception for quadruped navigation."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class PerceptionSummary:
  """Compact obstacle & terrain clearance summary from depth camera."""

  min_front_clearance_m: float
  sector_angles_rad: tuple[float, ...]
  sector_clearances_m: tuple[float, ...]
  obstacle_points_body_xy: tuple[tuple[float, float], ...]
  dropoff_detected: bool
  timestamp_s: float = 0.0


class DepthObstacleAnalyzer:
  """Converts metric D435i depth frames into gravity-aligned obstacle sectors."""

  def __init__(
      self,
      cam_pos_body: tuple[float, float, float] = (0.31, 0.0, 0.07),
      cam_pitch_down_rad: float = 0.21,
      nominal_base_height_m: float = 0.28,
      max_range_m: float = 4.5,
      min_range_m: float = 0.16,
      n_sectors: int = 9,
      fov_half_angle_rad: float = math.radians(48.0),
  ) -> None:
    self.cam_pos_body = np.asarray(cam_pos_body, dtype=np.float64)
    self.cam_pitch_down_rad = float(cam_pitch_down_rad)
    self.nominal_base_height_m = float(nominal_base_height_m)
    self.max_range_m = float(max_range_m)
    self.min_range_m = float(min_range_m)
    self.n_sectors = int(n_sectors)
    self.fov_half_angle_rad = float(fov_half_angle_rad)

    angles = np.linspace(
        -self.fov_half_angle_rad, self.fov_half_angle_rad, self.n_sectors
    )
    self.sector_angles = tuple(float(a) for a in angles)
    self._sector_edges = np.linspace(
        -self.fov_half_angle_rad - 0.12,
        self.fov_half_angle_rad + 0.12,
        self.n_sectors + 1,
    )

    ca = math.cos(self.cam_pitch_down_rad)
    sa = math.sin(self.cam_pitch_down_rad)
    # Camera optical (+X right, +Y down, +Z forward) -> body (+X fwd, +Y left, +Z up)
    # pitched nose-down by cam_pitch_down_rad around +Y_body.
    self._r_body_opt = np.array(
        [
            [0.0, sa, ca],
            [-1.0, 0.0, 0.0],
            [0.0, -ca, sa],
        ],
        dtype=np.float64,
    )
    # Note check: z_opt=[0,0,1] -> [ca, 0, -sa]? Wait: nose-down means +z_opt
    # maps to (+ca, 0, -sa)! Fix sign below carefully:
    self._r_body_opt = np.array(
        [
            [0.0, -sa, ca],
            [-1.0, 0.0, 0.0],
            [0.0, -ca, -sa],
        ],
        dtype=np.float64,
    )

  @staticmethod
  def _rotation_from_roll_pitch(roll_rad: float, pitch_rad: float) -> np.ndarray:
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    return ry @ rx

  def analyze(
      self,
      depth_m: np.ndarray,
      fx: float,
      fy: float,
      cx: float,
      cy: float,
      *,
      roll_rad: float = 0.0,
      pitch_rad: float = 0.0,
      r_horiz_body: np.ndarray | None = None,
      on_connector: bool = False,
      connector_slope_rad: float = 0.0,
      timestamp_s: float = 0.0,
  ) -> PerceptionSummary:
    depth = np.asarray(depth_m, dtype=np.float32)
    h, w = depth.shape
    u_grid, v_grid = np.meshgrid(np.arange(w), np.arange(h))

    valid = (
        np.isfinite(depth)
        & (depth >= self.min_range_m)
        & (depth <= self.max_range_m)
    )

    # Unit optical rays for all pixels (used both for obstacles and drop-offs)
    x_norm = (u_grid - cx) / fx
    y_norm = (v_grid - cy) / fy

    if r_horiz_body is None:
      r_hb = self._rotation_from_roll_pitch(roll_rad, pitch_rad)
    else:
      r_hb = np.asarray(r_horiz_body, dtype=np.float64)

    r_horiz_opt = r_hb @ self._r_body_opt
    cam_pos_h = r_hb @ self.cam_pos_body

    # Back-project valid pixels to gravity-aligned horizontal frame
    z_v = depth[valid].astype(np.float64)
    pts_opt = np.stack(
        [x_norm[valid] * z_v, y_norm[valid] * z_v, z_v], axis=1
    )  # (N, 3)
    pts_h = (pts_opt @ r_horiz_opt.T) + cam_pos_h[None, :]

    x_h = pts_h[:, 0]
    y_h = pts_h[:, 1]
    h_above_ground = pts_h[:, 2] + self.nominal_base_height_m

    if on_connector:
      slope_tan = math.tan(connector_slope_rad)
      h_rel = h_above_ground - x_h * slope_tan
      z_min_obs = 0.20
      max_lateral = 0.65
    else:
      h_rel = h_above_ground
      z_min_obs = 0.11
      max_lateral = 1.25

    obs_mask = (
        (x_h >= 0.18)
        & (x_h <= 3.20)
        & (np.abs(y_h) <= max_lateral)
        & (h_rel >= z_min_obs)
        & (h_rel <= 0.85)
    )
    obs_xy = pts_h[obs_mask, :2]

    # Drop-off detection on flat floors only
    dropoff_detected = False
    if not on_connector:
      rays_opt = np.stack(
          [x_norm, y_norm, np.ones_like(x_norm)], axis=-1
      ).reshape(-1, 3)
      rays_h = rays_opt @ r_horiz_opt.T
      dz = rays_h[:, 2]
      dx = rays_h[:, 0]
      dy = rays_h[:, 1]
      # Where ray would intersect expected ground plane z = -nominal_base_height_m
      downward = (dz < -0.18) & (dx > 0.05)
      t_ground = np.where(
          downward,
          (-self.nominal_base_height_m - cam_pos_h[2]) / np.where(downward, dz, -1.0),
          np.inf,
      )
      xg = cam_pos_h[0] + t_ground * dx
      yg = cam_pos_h[1] + t_ground * dy
      probe_mask = downward & (xg >= 0.45) & (xg <= 1.25) & (np.abs(yg) <= 0.42)
      if np.any(probe_mask):
        depth_flat = depth.reshape(-1)
        valid_flat = valid.reshape(-1)
        # Missing floor hit (at max_range / non-finite) or deeper than nominal floor
        # Note: very close positive hits (0 < depth < min_range_m) are close walls, NOT drop-offs.
        z_hit = np.where(
            valid_flat,
            cam_pos_h[2] + depth_flat * dz + self.nominal_base_height_m,
            0.0,
        )
        no_floor_return = (
            (~np.isfinite(depth_flat))
            | (depth_flat <= 0.0)
            | (depth_flat >= self.max_range_m - 0.05)
        )
        drop_hits = probe_mask & (no_floor_return | (valid_flat & (z_hit < -0.25)))
        if int(np.count_nonzero(drop_hits)) >= max(3, int(0.4 * np.count_nonzero(probe_mask))):
          dropoff_detected = True

    # Sector clearance histogram
    sector_clear = np.full(self.n_sectors, self.max_range_m, dtype=np.float64)
    min_front = self.max_range_m
    if len(obs_xy) > 0:
      ranges = np.hypot(obs_xy[:, 0], obs_xy[:, 1])
      angles = np.arctan2(obs_xy[:, 1], obs_xy[:, 0])
      bin_idx = np.searchsorted(self._sector_edges, angles) - 1
      for s in range(self.n_sectors):
        in_bin = ranges[bin_idx == s]
        if len(in_bin) > 0:
          sector_clear[s] = float(np.min(in_bin))
      corridor_hits = ranges[np.abs(obs_xy[:, 1]) <= 0.34]
      if len(corridor_hits) > 0:
        min_front = float(np.min(corridor_hits))

    # Downsample obstacle XY list for UI/ROS publishing
    obs_list: list[tuple[float, float]] = []
    if len(obs_xy) > 0:
      step = max(1, len(obs_xy) // 48)
      for pt in obs_xy[::step][:48]:
        obs_list.append((float(pt[0]), float(pt[1])))

    return PerceptionSummary(
        min_front_clearance_m=float(min_front),
        sector_angles_rad=self.sector_angles,
        sector_clearances_m=tuple(float(v) for v in sector_clear),
        obstacle_points_body_xy=tuple(obs_list),
        dropoff_detected=dropoff_detected,
        timestamp_s=float(timestamp_s),
    )
