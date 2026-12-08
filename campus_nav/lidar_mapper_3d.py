"""Offline 3D LiDAR voxel mapper, floor/wall extractor, and 3D ICP relocalizer.

Python 3.8+ compatible (uses numpy, with scipy.spatial.cKDTree acceleration when available
and a pure-NumPy fallback otherwise). Designed for the Unitree Go2 Edu 4D LiDAR L1
(`rt/utlidar/cloud_deskewed`) and also reusable in MuJoCo simulation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
import pathlib
import threading
import time
from typing import Any

import numpy as np

from campus_nav.campus_graph import CampusGraph, ConnectorSpec, FloorSpec


def _wrap_angle(a: float) -> float:
  return (a + math.pi) % (2.0 * math.pi) - math.pi


def _read_boot_id() -> str:
  p = pathlib.Path("/proc/sys/kernel/random/boot_id")
  if p.is_file():
    try:
      return p.read_text(encoding="utf-8").strip()
    except OSError:
      pass
  return "local"


def _uniform_sample(arr: np.ndarray, max_n: int) -> np.ndarray:
  """Uniformly subsamples rows across the entire array without truncating the tail."""
  if len(arr) <= max_n or max_n <= 0:
    return arr
  idxs = np.linspace(0, len(arr) - 1, max_n, dtype=np.intp)
  return arr[idxs]


@dataclass
class _LocGrid2D:
  """Cached 8 cm 2D Gaussian occupancy & distance field for ultra-fast scan matching."""

  x_min: float
  y_min: float
  res: float
  inv_res: float
  nx: int
  ny: int
  score: np.ndarray
  dist_m: np.ndarray


class LidarMapper3D:
  """Accumulates 3D LiDAR voxels, exports .ply/.npz maps, bakes 2D walls, and relocalizes."""

  def __init__(
      self,
      *,
      voxel_size_m: float = 0.10,
      max_voxels: int = 120_000,
      nominal_base_height_m: float = 0.31,
      map_path: str | pathlib.Path | None = None,
  ) -> None:
    self.voxel_size_m = float(voxel_size_m)
    self.max_voxels = int(max_voxels)
    self.nominal_base_height_m = float(nominal_base_height_m)
    self.map_path = pathlib.Path(map_path) if map_path is not None else None

    self._lock = threading.RLock()
    self._voxels: dict[tuple[int, int, int], int] = {}
    self.trajectory_xyz: list[tuple[float, float, float]] = []
    self.live_scan_map = np.empty((0, 3), dtype=np.float32)
    self.scan_count = 0
    self.recording = False
    self.has_saved_map = False
    self.relocalized = False
    self.last_match_score = 0.0

    # Rigid 4-DOF transform from odom frame -> map frame: (tx, ty, tz, dyaw)
    self.t_map_odom: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    self._last_kf_pose: tuple[float, float, float, float] | None = None
    self._last_kf_time_s = -1e9
    self._last_track_time_s = -1e9
    self._last_anchor_save_s = -1e9
    self._last_track_odom: tuple[float, float, float] | None = None
    self._scan_ring: deque[tuple[float, float, float, float, np.ndarray]] = deque(maxlen=6)
    self._cached_map_pts = np.empty((0, 3), dtype=np.float32)
    self._cached_map_hits = np.empty(0, dtype=np.uint8)
    self._cache_dirty = True
    self._loc_grids: dict[float, _LocGrid2D] = {}

    if self.map_path is not None and self.map_path.is_file():
      self.load_map_file(self.map_path)

  # ------------------------------------------------------------------
  # Coordinate transforms (odom <-> map)
  # ------------------------------------------------------------------
  def odom_to_map_pose(
      self, odom_xyz: tuple[float, float, float], odom_yaw_rad: float
  ) -> tuple[tuple[float, float, float], float]:
    with self._lock:
      tx, ty, tz, dyaw = self.t_map_odom
    c, s = math.cos(dyaw), math.sin(dyaw)
    ox, oy, oz = float(odom_xyz[0]), float(odom_xyz[1]), float(odom_xyz[2])
    mx = tx + c * ox - s * oy
    my = ty + s * ox + c * oy
    mz = tz + oz
    myaw = _wrap_angle(float(odom_yaw_rad) + dyaw)
    return (mx, my, mz), myaw

  def odom_to_map_points(self, pts_odom_xyz: np.ndarray) -> np.ndarray:
    if pts_odom_xyz.size == 0:
      return np.empty((0, 3), dtype=np.float32)
    with self._lock:
      tx, ty, tz, dyaw = self.t_map_odom
    if abs(tx) < 1e-6 and abs(ty) < 1e-6 and abs(tz) < 1e-6 and abs(dyaw) < 1e-6:
      return np.asarray(pts_odom_xyz, dtype=np.float32)
    c, s = math.cos(dyaw), math.sin(dyaw)
    x = pts_odom_xyz[:, 0]
    y = pts_odom_xyz[:, 1]
    z = pts_odom_xyz[:, 2]
    out = np.empty_like(pts_odom_xyz, dtype=np.float32)
    out[:, 0] = c * x - s * y + tx
    out[:, 1] = s * x + c * y + ty
    out[:, 2] = z + tz
    return out

  def rezero_to_odom(
      self, odom_xyz: tuple[float, float, float], odom_yaw_rad: float
  ) -> tuple[float, float, float, float]:
    """Sets map frame so current robot pose sits at (0, 0, nominal_base_height_m, yaw=0)."""
    ox, oy, oz = float(odom_xyz[0]), float(odom_xyz[1]), float(odom_xyz[2])
    dyaw = _wrap_angle(-float(odom_yaw_rad))
    c, s = math.cos(dyaw), math.sin(dyaw)
    tx = -(c * ox - s * oy)
    ty = -(s * ox + c * oy)
    tz = self.nominal_base_height_m - oz
    with self._lock:
      self.t_map_odom = (float(tx), float(ty), float(tz), float(dyaw))
      self.relocalized = False
      self.last_match_score = 0.0
      self._last_track_odom = (ox, oy, float(odom_yaw_rad))
      self._scan_ring.clear()
    self.save_pose_anchor()
    return self.t_map_odom

  # ------------------------------------------------------------------
  # Boot-session pose anchor persistence
  # ------------------------------------------------------------------
  def _anchor_path(self) -> pathlib.Path | None:
    if self.map_path is None:
      return None
    return self.map_path.with_name("pose_anchor.json")

  def save_pose_anchor(self) -> bool:
    """Persists t_map_odom alongside Linux boot_id so restarts keep exact map alignment."""
    anchor_path = self._anchor_path()
    if anchor_path is None:
      return False
    with self._lock:
      payload = {
          "boot_id": _read_boot_id(),
          "t_map_odom": [round(float(v), 6) for v in self.t_map_odom],
      }
    try:
      anchor_path.parent.mkdir(parents=True, exist_ok=True)
      anchor_path.write_text(json.dumps(payload), encoding="utf-8")
      return True
    except OSError:
      return False

  def load_pose_anchor(self) -> bool:
    """Restores t_map_odom when a saved map and matching boot_id anchor exist."""
    anchor_path = self._anchor_path()
    if anchor_path is None or not anchor_path.is_file():
      return False
    try:
      data = json.loads(anchor_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
      return False
    if data.get("boot_id") != _read_boot_id():
      return False
    vals = data.get("t_map_odom")
    if not isinstance(vals, list) or len(vals) != 4:
      return False
    with self._lock:
      if not self._voxels:
        return False
      self.t_map_odom = (float(vals[0]), float(vals[1]), float(vals[2]), float(vals[3]))
      self.relocalized = True
      self._last_track_odom = None
      self._scan_ring.clear()
      return True

  # ------------------------------------------------------------------
  # Recording lifecycle & scan ingestion
  # ------------------------------------------------------------------
  def start_recording(
      self,
      odom_xyz: tuple[float, float, float] | None = None,
      odom_yaw_rad: float | None = None,
      *,
      reset_if_empty: bool = True,
  ) -> None:
    with self._lock:
      did_rezero = (
          reset_if_empty
          and not self._voxels
          and odom_xyz is not None
          and odom_yaw_rad is not None
      )
      if did_rezero and odom_xyz is not None and odom_yaw_rad is not None:
        self.rezero_to_odom(odom_xyz, odom_yaw_rad)
      self.recording = True
      self._last_kf_pose = None
      self._last_kf_time_s = -1e9
    if did_rezero:
      self.save_pose_anchor()

  def stop_recording(self) -> None:
    with self._lock:
      self.recording = False

  def clear_map(self) -> None:
    with self._lock:
      self._voxels.clear()
      self.trajectory_xyz.clear()
      self.scan_count = 0
      self.recording = False
      self.has_saved_map = False
      self.relocalized = False
      self.last_match_score = 0.0
      self._last_kf_pose = None
      self._last_kf_time_s = -1e9
      self._last_track_time_s = -1e9
      self._last_track_odom = None
      self._scan_ring.clear()
      self._cached_map_pts = np.empty((0, 3), dtype=np.float32)
      self._cached_map_hits = np.empty(0, dtype=np.uint8)
      self._cache_dirty = True
      self._loc_grids.clear()
      if self.map_path is not None:
        for ext_p in (self.map_path, self.map_path.with_suffix(".ply"), self._anchor_path()):
          if ext_p is not None and ext_p.is_file():
            try:
              ext_p.unlink()
            except OSError:
              pass

  @staticmethod
  def _filter_odom_scan(
      pts_odom_xyz: np.ndarray,
      odom_xyz: tuple[float, float, float],
      odom_yaw_rad: float,
      *,
      max_range_m: float = 9.5,
  ) -> tuple[np.ndarray, np.ndarray]:
    """Filters self-body points and distant outliers, returning (pts_odom, pts_body_horiz)."""
    if pts_odom_xyz.size == 0:
      empty = np.empty((0, 3), dtype=np.float32)
      return empty, empty

    ox, oy, oz = float(odom_xyz[0]), float(odom_xyz[1]), float(odom_xyz[2])
    c, s = math.cos(odom_yaw_rad), math.sin(odom_yaw_rad)
    dx = pts_odom_xyz[:, 0] - ox
    dy = pts_odom_xyz[:, 1] - oy
    dz = pts_odom_xyz[:, 2] - oz
    bx = c * dx + s * dy
    by = -s * dx + c * dy

    not_self = ~((np.abs(bx) < 0.45) & (np.abs(by) < 0.26) & (np.abs(dz) < 0.40))
    r_xy = np.hypot(bx, by)
    keep = not_self & (r_xy >= 0.30) & (r_xy <= float(max_range_m)) & (dz >= -0.65) & (dz <= 2.20)
    if not np.any(keep):
      empty = np.empty((0, 3), dtype=np.float32)
      return empty, empty

    odom_kept = np.asarray(pts_odom_xyz[keep], dtype=np.float32)
    body_kept = np.stack([bx[keep], by[keep], dz[keep]], axis=1).astype(np.float32)
    return odom_kept, body_kept

  def _prune_if_needed(self) -> None:
    if len(self._voxels) <= self.max_voxels:
      return
    # Remove single-hit transient noise voxels first, then lowest hit counts.
    singles = [k for k, h in self._voxels.items() if h <= 1]
    for k in singles:
      del self._voxels[k]
      if len(self._voxels) <= int(self.max_voxels * 0.90):
        return
    if len(self._voxels) > self.max_voxels:
      items = sorted(self._voxels.items(), key=lambda kv: kv[1], reverse=True)
      keep_n = int(self.max_voxels * 0.85)
      self._voxels = dict(items[:keep_n])

  def ingest_scan(
      self,
      pts_odom_xyz: np.ndarray,
      odom_xyz: tuple[float, float, float],
      odom_rpy: tuple[float, float, float],
      timestamp_s: float | None = None,
  ) -> bool:
    """Ingests one odom PointCloud2 scan; inserts keyframe voxels when recording."""
    odom_yaw = float(odom_rpy[2])
    pts_kept_odom, _ = self._filter_odom_scan(pts_odom_xyz, odom_xyz, odom_yaw, max_range_m=9.5)
    map_pose, map_yaw = self.odom_to_map_pose(odom_xyz, odom_yaw)
    now = float(timestamp_s) if timestamp_s is not None else time.monotonic()

    should_record = False
    with self._lock:
      if len(pts_kept_odom) > 0:
        if self._scan_ring and now < self._scan_ring[-1][0] - 0.5:
          self._scan_ring.clear()
        self._scan_ring.append((now, float(odom_xyz[0]), float(odom_xyz[1]), odom_yaw, pts_kept_odom))
      pts_map_preview = self.odom_to_map_points(pts_kept_odom)
      if len(pts_map_preview) > 500:
        self.live_scan_map = _uniform_sample(pts_map_preview, 500).copy()
      else:
        self.live_scan_map = pts_map_preview.copy()

      if self.recording and len(pts_kept_odom) > 0:
        if self._last_kf_time_s > -1e8 and now < self._last_kf_time_s - 0.5:
          self._last_kf_time_s = -1e9
        dt = now - self._last_kf_time_s
        if dt >= 0.25:
          if self._last_kf_pose is None:
            should_record = True
          else:
            lx, ly, lz, lyaw = self._last_kf_pose
            moved = math.sqrt(
                (map_pose[0] - lx) ** 2 + (map_pose[1] - ly) ** 2 + (map_pose[2] - lz) ** 2
            )
            turned = abs(_wrap_angle(map_yaw - lyaw))
            should_record = moved >= 0.06 or turned >= 0.06 or dt >= 0.80

    if not should_record:
      return False

    # Prevent turnaround yaw slip during active 3D mapping via tight scan-to-submap alignment
    if self.scan_count >= 12 and self.scan_count % 3 == 0:
      self._correct_mapping_drift(pts_odom_xyz, odom_xyz, odom_yaw)

    pts_map = self.odom_to_map_points(pts_kept_odom)
    map_pose, map_yaw = self.odom_to_map_pose(odom_xyz, odom_yaw)

    with self._lock:
      if len(pts_map) > 500:
        self.live_scan_map = _uniform_sample(pts_map, 500).copy()
      else:
        self.live_scan_map = pts_map.copy()

      ijk = np.floor(pts_map / self.voxel_size_m).astype(np.int32)
      uniq, counts = np.unique(ijk, axis=0, return_counts=True)
      for key_arr, cnt in zip(uniq.tolist(), counts.tolist()):
        key = (int(key_arr[0]), int(key_arr[1]), int(key_arr[2]))
        prev = self._voxels.get(key, 0)
        inc = 1 if cnt == 1 else min(3, int(cnt))
        self._voxels[key] = min(255, prev + inc)

      self._prune_if_needed()
      self.scan_count += 1
      self._last_kf_pose = (map_pose[0], map_pose[1], map_pose[2], map_yaw)
      self._last_kf_time_s = now
      self._cache_dirty = True

      foot_xyz = (
          round(float(map_pose[0]), 3),
          round(float(map_pose[1]), 3),
          round(float(map_pose[2] - self.nominal_base_height_m), 3),
      )
      if not self.trajectory_xyz or math.sqrt(
          (foot_xyz[0] - self.trajectory_xyz[-1][0]) ** 2
          + (foot_xyz[1] - self.trajectory_xyz[-1][1]) ** 2
          + (foot_xyz[2] - self.trajectory_xyz[-1][2]) ** 2
      ) >= 0.15:
        self.trajectory_xyz.append(foot_xyz)
      return True

  def _ensure_cache(self) -> tuple[np.ndarray, np.ndarray]:
    with self._lock:
      if not self._cache_dirty:
        return self._cached_map_pts, self._cached_map_hits
      self._loc_grids.clear()
      if not self._voxels:
        self._cached_map_pts = np.empty((0, 3), dtype=np.float32)
        self._cached_map_hits = np.empty(0, dtype=np.uint8)
        self._cache_dirty = False
        return self._cached_map_pts, self._cached_map_hits

      ijk = np.array(list(self._voxels.keys()), dtype=np.float32)
      hits = np.array(list(self._voxels.values()), dtype=np.uint8)
      self._cached_map_pts = (ijk + 0.5) * self.voxel_size_m
      self._cached_map_hits = hits
      self._cache_dirty = False
      return self._cached_map_pts, self._cached_map_hits

  # ------------------------------------------------------------------
  # Persistence (.npz and ASCII .ply)
  # ------------------------------------------------------------------
  def save_map_files(
      self,
      npz_path: str | pathlib.Path | None = None,
      ply_path: str | pathlib.Path | None = None,
  ) -> pathlib.Path:
    target_npz = pathlib.Path(npz_path) if npz_path is not None else self.map_path
    if target_npz is None:
      raise ValueError("No npz_path specified for saving 3D map")
    target_ply = (
        pathlib.Path(ply_path) if ply_path is not None else target_npz.with_suffix(".ply")
    )

    with self._lock:
      if self._voxels:
        ijk = np.array(list(self._voxels.keys()), dtype=np.int32)
        hits = np.array(list(self._voxels.values()), dtype=np.uint8)
      else:
        ijk = np.empty((0, 3), dtype=np.int32)
        hits = np.empty(0, dtype=np.uint8)
      traj = (
          np.array(self.trajectory_xyz, dtype=np.float32)
          if self.trajectory_xyz
          else np.empty((0, 3), dtype=np.float32)
      )
      voxel_size = np.array([self.voxel_size_m], dtype=np.float32)
      scan_count = np.array([self.scan_count], dtype=np.int32)

    target_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(target_npz),
        ijk=ijk,
        hits=hits,
        trajectory=traj,
        voxel_size_m=voxel_size,
        scan_count=scan_count,
    )
    ply_bytes = self.to_ply_bytes()
    target_ply.write_bytes(ply_bytes)

    with self._lock:
      self.has_saved_map = True
    self.save_pose_anchor()
    return target_npz

  def load_map_file(self, npz_path: str | pathlib.Path) -> bool:
    path = pathlib.Path(npz_path)
    if not path.is_file():
      return False
    data = np.load(str(path), allow_pickle=False)
    ijk = np.asarray(data["ijk"], dtype=np.int32)
    hits = np.asarray(data["hits"], dtype=np.uint8)
    traj = np.asarray(data["trajectory"], dtype=np.float32) if "trajectory" in data else np.empty((0, 3), dtype=np.float32)
    if "voxel_size_m" in data and data["voxel_size_m"].size > 0:
      self.voxel_size_m = float(data["voxel_size_m"][0])
    loaded_scans = int(data["scan_count"][0]) if "scan_count" in data and data["scan_count"].size > 0 else 0

    new_voxels = {
        (int(row[0]), int(row[1]), int(row[2])): int(h)
        for row, h in zip(ijk.tolist(), hits.tolist())
    }
    with self._lock:
      self._voxels = new_voxels
      self.trajectory_xyz = [(float(p[0]), float(p[1]), float(p[2])) for p in traj.tolist()]
      self.scan_count = max(loaded_scans, 1 if new_voxels else 0)
      self.has_saved_map = len(new_voxels) > 0
      self._cache_dirty = True
      self._ensure_cache()
    self.load_pose_anchor()
    return True

  def to_ply_bytes(self) -> bytes:
    """Serializes accumulated 3D voxels to an ASCII RGB .ply file (Viewable in MeshLab/CloudCompare)."""
    pts, hits = self._ensure_cache()
    if len(pts) > 0:
      keep = hits >= (2 if self.scan_count >= 5 else 1)
      if np.any(keep):
        pts = pts[keep]
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    if len(pts) == 0:
      return header.encode("ascii")

    z = pts[:, 2]
    z_min = float(np.min(z))
    z_span = max(1.0, float(np.max(z) - z_min))
    t = np.clip((z - z_min) / z_span, 0.0, 1.0)
    r = np.clip((1.5 * t - 0.35) * 255.0, 40.0, 255.0).astype(np.uint8)
    g = np.clip((1.0 - np.abs(t - 0.5) * 1.8) * 235.0, 60.0, 245.0).astype(np.uint8)
    b = np.clip((1.1 - t) * 245.0, 40.0, 255.0).astype(np.uint8)

    lines = [
        f"{x:.3f} {y:.3f} {zv:.3f} {rv} {gv} {bv}"
        for (x, y, zv), rv, gv, bv in zip(pts.tolist(), r.tolist(), g.tolist(), b.tolist())
    ]
    return (header + "\n".join(lines) + "\n").encode("ascii")

  # ------------------------------------------------------------------
  # Bake 3D map -> 2D floor occupancy grids, walls & connectors
  # ------------------------------------------------------------------
  def bake_into_graph(
      self,
      graph: CampusGraph,
      yaml_path: str | pathlib.Path | None = None,
  ) -> dict[str, Any]:
    """Slices 3D voxels into per-floor wall rectangles & connectors and rebuilds CampusGraph."""
    pts, hits = self._ensure_cache()
    with self._lock:
      traj = (
          np.array(self.trajectory_xyz, dtype=np.float64)
          if self.trajectory_xyz
          else np.empty((0, 3), dtype=np.float64)
      )
      min_hits = (
          1
          if self.scan_count < 3
          else (2 if self.scan_count < 10 else min(6, max(3, self.scan_count // 80)))
      )

    if len(pts) > 0:
      stable_mask = hits >= min_hits
      if not np.any(stable_mask):
        stable_mask = hits >= 1
      pts_stable = pts[stable_mask].astype(np.float64)
      hits_stable = hits[stable_mask]
    else:
      pts_stable = np.empty((0, 3), dtype=np.float64)
      hits_stable = np.empty(0, dtype=np.uint8)

    # Determine Floor 1 & Floor 2 Z elevations
    base_floor_1 = graph.floors[1] if 1 in graph.floors else sorted(graph.floors.values(), key=lambda f: f.floor_id)[0]
    z_floor_1 = float(base_floor_1.z_m)
    if len(traj) > 0:
      low_band = traj[:, 2] <= (float(np.min(traj[:, 2])) + 0.45)
      if np.any(low_band):
        z_est = float(np.median(traj[low_band, 2]))
        z_floor_1 = 0.0 if abs(z_est) < 0.08 else round(z_est, 3)

    has_multi_floor = False
    z_floor_2 = graph.floors[2].z_m if 2 in graph.floors else round(z_floor_1 + 3.2, 3)
    new_connectors = list(graph.connectors)

    if len(traj) >= 4:
      z_span = float(np.max(traj[:, 2]) - np.min(traj[:, 2]))
      if z_span >= 0.75:
        has_multi_floor = True
        upper_band = traj[:, 2] >= (float(np.max(traj[:, 2])) - 0.45)
        z_floor_2 = round(float(np.median(traj[upper_band, 2])), 3)

        # Auto-extract ramp/stairs connector from climbing trajectory segment
        low_idxs = np.where(traj[:, 2] <= z_floor_1 + 0.14)[0]
        high_idxs = np.where(traj[:, 2] >= z_floor_2 - 0.14)[0]
        if len(low_idxs) > 0 and len(high_idxs) > 0:
          i_high = int(high_idxs[0])
          prev_low = low_idxs[low_idxs < i_high]
          if len(prev_low) > 0:
            i_low = int(prev_low[-1])
            p0 = traj[i_low]
            p1 = traj[i_high]
            dx = float(p1[0] - p0[0])
            dy = float(p1[1] - p0[1])
            horiz = math.hypot(dx, dy)
            if horiz >= 0.50:
              ux, uy = dx / horiz, dy / horiz
              mapped_conn = ConnectorSpec(
                  connector_id="mapped_ramp_1f_2f",
                  name="Mapped Ramp / Stairs (1F-2F)",
                  connector_type="ramp",
                  from_floor=1,
                  to_floor=2,
                  width_m=1.20,
                  entry_xyz=(round(float(p0[0] - 0.55 * ux), 3), round(float(p0[1] - 0.55 * uy), 3), round(z_floor_1, 3)),
                  start_xyz=(round(float(p0[0]), 3), round(float(p0[1]), 3), round(z_floor_1, 3)),
                  end_xyz=(round(float(p1[0]), 3), round(float(p1[1]), 3), round(z_floor_2, 3)),
                  exit_xyz=(round(float(p1[0] + 0.55 * ux), 3), round(float(p1[1] + 0.55 * uy), 3), round(z_floor_2, 3)),
                  approach_radius_m=0.45,
                  climb_speed_mps=0.35,
              )
              new_connectors = [
                  c for c in new_connectors if c.connector_id != "mapped_ramp_1f_2f"
              ]
              new_connectors.append(mapped_conn)

    res = float(graph.resolution_m)
    new_floors: dict[int, FloorSpec] = {}
    floor_ids = sorted(set(graph.floors.keys()) | ({1, 2} if has_multi_floor else {1}))

    total_walls = 0
    for fid in floor_ids:
      existing = graph.floors.get(fid)
      z_f = z_floor_1 if fid == 1 else (z_floor_2 if fid == 2 else (existing.z_m if existing else 0.0))
      fname = existing.name if existing else f"Floor {fid}"

      # Collect points relevant to bounds on this floor
      bound_pts: list[np.ndarray] = [np.array([[0.0, 0.0]], dtype=np.float64)]
      for lm in graph.landmarks.values():
        if lm.floor_id == fid:
          bound_pts.append(np.array([[lm.xyz[0], lm.xyz[1]]], dtype=np.float64))
      if len(traj) > 0:
        f_traj = traj[np.abs(traj[:, 2] - z_f) <= 0.70]
        if len(f_traj) > 0:
          bound_pts.append(f_traj[:, :2])
      wall_pts = np.empty((0, 3), dtype=np.float64)
      wall_hits = np.empty(0, dtype=np.uint8)
      if len(pts_stable) > 0:
        w_mask = (pts_stable[:, 2] >= z_f + 0.22) & (pts_stable[:, 2] <= z_f + 1.35)
        wall_pts = pts_stable[w_mask]
        wall_hits = hits_stable[w_mask]
        if len(wall_pts) > 0:
          bound_pts.append(wall_pts[:, :2])

      all_xy = np.vstack(bound_pts)
      pad = 3.5
      x_min = round(min(-10.0, float(np.min(all_xy[:, 0])) - pad), 2)
      x_max = round(max(10.0, float(np.max(all_xy[:, 0])) + pad), 2)
      y_min = round(min(-10.0, float(np.min(all_xy[:, 1])) - pad), 2)
      y_max = round(max(10.0, float(np.max(all_xy[:, 1])) + pad), 2)

      nx = max(1, int(math.ceil((x_max - x_min) / res)))
      ny = max(1, int(math.ceil((y_max - y_min) / res)))
      occ = np.zeros((ny, nx), dtype=bool)
      cell_max_hits = np.zeros((ny, nx), dtype=np.uint16)

      if len(wall_pts) > 0:
        ixs = np.clip(np.floor((wall_pts[:, 0] - x_min) / res).astype(np.int32), 0, nx - 1)
        iys = np.clip(np.floor((wall_pts[:, 1] - y_min) / res).astype(np.int32), 0, ny - 1)
        occ[iys, ixs] = True
        np.maximum.at(cell_max_hits, (iys, ixs), wall_hits.astype(np.uint16))

      # Remove isolated dynamic speckles (e.g., walking operator legs) on dense multi-scan maps
      if self.scan_count >= 15 and np.any(occ):
        occ_i = occ.astype(np.int32)
        nbr_sum = np.zeros_like(occ_i)
        padded = np.pad(occ_i, 1, mode="constant", constant_values=0)
        for dy_n in (-1, 0, 1):
          for dx_n in (-1, 0, 1):
            if dx_n == 0 and dy_n == 0:
              continue
            nbr_sum += padded[1 + dy_n : 1 + dy_n + ny, 1 + dx_n : 1 + dx_n + nx]
        high_hit_thr = max(10, min_hits * 2)
        speckle = occ & (nbr_sum <= 1) & (cell_max_hits < high_hit_thr)
        occ[speckle] = False

      def _carve_disk(wx: float, wy: float, radius_m: float) -> None:
        r_cells = int(math.ceil(radius_m / res))
        cx_i = int(math.floor((wx - x_min) / res))
        cy_i = int(math.floor((wy - y_min) / res))
        for dy_i in range(-r_cells, r_cells + 1):
          ny_i = cy_i + dy_i
          if not (0 <= ny_i < ny):
            continue
          for dx_i in range(-r_cells, r_cells + 1):
            nx_i = cx_i + dx_i
            if not (0 <= nx_i < nx):
              continue
            if math.hypot(dx_i * res, dy_i * res) <= radius_m:
              occ[ny_i, nx_i] = False

      def _carve_segment(x0: float, y0: float, x1: float, y1: float, radius_m: float) -> None:
        seg_d = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(math.ceil(seg_d / (0.5 * res))))
        for s_i in range(steps + 1):
          t = s_i / steps
          _carve_disk(x0 + t * (x1 - x0), y0 + t * (y1 - y0), radius_m)

      # Carve walkable corridor strictly wider than planning inflation so walked paths stay navigable
      corridor_r = max(0.56, float(graph.inflation_m) + 1.25 * res)
      landmark_r = max(0.62, float(graph.inflation_m) + 1.5 * res)
      walk_pts = np.empty((0, 3), dtype=np.float64)
      if len(traj) > 0:
        walk_pts = traj[np.abs(traj[:, 2] - z_f) <= 0.55]
        for wx, wy, _ in walk_pts.tolist():
          _carve_disk(wx, wy, corridor_r)
        for p0, p1 in zip(walk_pts[:-1].tolist(), walk_pts[1:].tolist()):
          if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) <= 1.5:
            _carve_segment(p0[0], p0[1], p1[0], p1[1], corridor_r)

      # Carve around named landmarks and connect them cleanly to nearest walked path point
      for lm in graph.landmarks.values():
        if lm.floor_id == fid:
          _carve_disk(lm.xyz[0], lm.xyz[1], landmark_r)
          if len(walk_pts) > 0:
            d_lm = np.hypot(walk_pts[:, 0] - lm.xyz[0], walk_pts[:, 1] - lm.xyz[1])
            near_i = int(np.argmin(d_lm))
            if float(d_lm[near_i]) <= 2.5:
              _carve_segment(
                  float(walk_pts[near_i, 0]),
                  float(walk_pts[near_i, 1]),
                  float(lm.xyz[0]),
                  float(lm.xyz[1]),
                  corridor_r,
              )

      for c in new_connectors:
        if c.from_floor == fid:
          _carve_disk(c.entry_xyz[0], c.entry_xyz[1], 0.72)
          _carve_disk(c.start_xyz[0], c.start_xyz[1], 0.72)
        if c.to_floor == fid:
          _carve_disk(c.end_xyz[0], c.end_xyz[1], 0.72)
          _carve_disk(c.exit_xyz[0], c.exit_xyz[1], 0.72)

      # Compress occupied grid rows into clean (cx, cy, hx, hy, height) boxes
      walls_out: list[tuple[float, float, float, float, float]] = []
      for iy in range(ny):
        row = occ[iy]
        if not np.any(row):
          continue
        ix = 0
        cy_w = y_min + (iy + 0.5) * res
        while ix < nx:
          if not row[ix]:
            ix += 1
            continue
          ix1 = ix
          while ix1 + 1 < nx and row[ix1 + 1]:
            ix1 += 1
          n_cells = ix1 - ix + 1
          cx_w = x_min + (0.5 * (ix + ix1) + 0.5) * res
          hx_w = max(0.06, (0.5 * n_cells - 0.02) * res)
          hy_w = (0.5 - 0.02) * res
          walls_out.append((
              round(cx_w, 3),
              round(cy_w, 3),
              round(hx_w, 3),
              round(hy_w, 3),
              1.0,
          ))
          ix = ix1 + 1

      total_walls += len(walls_out)
      new_floors[fid] = FloorSpec(
          floor_id=fid,
          name=fname,
          z_m=round(z_f, 3),
          x_min=x_min,
          x_max=x_max,
          y_min=y_min,
          y_max=y_max,
          walls=tuple(walls_out),
          deck_slabs=existing.deck_slabs if (existing and not len(walls_out) and not len(traj)) else (),
          grid_blockers=(),
      )

    graph.rebuild_geometry(new_floors, new_connectors)
    if yaml_path is not None:
      graph.save_to_yaml(yaml_path)

    return {
        "floors": len(new_floors),
        "wall_boxes": total_walls,
        "connectors": len(new_connectors),
        "has_multi_floor": has_multi_floor,
    }

  # ------------------------------------------------------------------
  # 2D Gaussian Occupancy-Grid Scan Matching, Drift Correction & Snap
  # ------------------------------------------------------------------
  def _floor_z_levels(self) -> list[float]:
    with self._lock:
      traj = (
          np.array(self.trajectory_xyz, dtype=np.float64)
          if self.trajectory_xyz
          else np.empty((0, 3), dtype=np.float64)
      )
    if len(traj) == 0:
      return [0.0]
    z_min = float(np.min(traj[:, 2]))
    z_max = float(np.max(traj[:, 2]))
    low = traj[traj[:, 2] <= z_min + 0.45, 2]
    z1 = 0.0 if abs(float(np.median(low))) < 0.08 else float(np.median(low))
    if z_max - z_min >= 0.75:
      high = traj[traj[:, 2] >= z_max - 0.45, 2]
      return [z1, float(np.median(high))]
    return [z1]

  def _effective_base_height(self, base_height_m: float | None) -> float:
    if base_height_m is not None and 0.05 <= float(base_height_m) <= 0.50:
      return float(base_height_m)
    return self.nominal_base_height_m

  def _extract_wall_source(
      self,
      pts_odom_xyz: np.ndarray,
      odom_xyz: tuple[float, float, float],
      oyaw: float,
      max_pts: int,
      *,
      max_range_m: float = 14.5,
      base_height_m: float | None = None,
      timestamp_s: float | None = None,
  ) -> np.ndarray:
    """Combines recent non-repetitive L1 rosette packets (<=0.45s) when stationary/moving slowly."""
    now = float(timestamp_s) if timestamp_s is not None else time.monotonic()
    ox, oy = float(odom_xyz[0]), float(odom_xyz[1])
    merged_list: list[np.ndarray] = []
    if pts_odom_xyz.size > 0:
      merged_list.append(np.asarray(pts_odom_xyz, dtype=np.float32))
    with self._lock:
      for ts, rx, ry, ryaw, pkt in self._scan_ring:
        if (
            abs(now - ts) <= 0.45
            and math.hypot(ox - rx, oy - ry) <= 0.15
            and abs(_wrap_angle(oyaw - ryaw)) <= 0.15
        ):
          merged_list.append(pkt)
    merged = (
        merged_list[0]
        if len(merged_list) == 1
        else (np.vstack(merged_list) if merged_list else np.empty((0, 3), dtype=np.float32))
    )

    _, body_pts = self._filter_odom_scan(
        merged, odom_xyz, oyaw, max_range_m=max_range_m
    )
    if len(body_pts) < 15:
      return np.empty((0, 3), dtype=np.float32)
    src = body_pts.copy()
    src[:, 2] += self._effective_base_height(base_height_m)
    wall_src = src[(src[:, 2] >= 0.20) & (src[:, 2] <= 1.45)]
    if len(wall_src) >= 25:
      return _uniform_sample(wall_src, max_pts)
    return _uniform_sample(src, max_pts)

  def _ensure_loc_grid2d(self, z_floor: float = 0.0) -> _LocGrid2D | None:
    """Builds and caches an 8 cm 2D chamfer-distance & Gaussian likelihood field."""
    key = round(float(z_floor), 1)
    map_pts, map_hits = self._ensure_cache()
    with self._lock:
      if key in self._loc_grids:
        return self._loc_grids[key]
      traj = (
          np.array(self.trajectory_xyz, dtype=np.float64)
          if self.trajectory_xyz
          else np.empty((0, 3), dtype=np.float64)
      )
      scan_count = self.scan_count

    if len(map_pts) < 15:
      return None

    min_h = 1 if scan_count < 3 else (2 if scan_count < 10 else min(5, max(2, scan_count // 120)))
    hit_ok = map_hits >= min_h
    if not np.any(hit_ok):
      hit_ok = map_hits >= 1

    wall_mask = hit_ok & (map_pts[:, 2] >= z_floor + 0.20) & (map_pts[:, 2] <= z_floor + 1.35)
    if int(np.count_nonzero(wall_mask)) < 25:
      wall_mask = hit_ok & (map_pts[:, 2] >= z_floor + 0.08)
    wall_xy = map_pts[wall_mask, :2] if int(np.count_nonzero(wall_mask)) >= 15 else map_pts[:, :2]

    g_res = 0.08
    pad = 2.0
    x_min = float(np.min(wall_xy[:, 0])) - pad
    x_max = float(np.max(wall_xy[:, 0])) + pad
    y_min = float(np.min(wall_xy[:, 1])) - pad
    y_max = float(np.max(wall_xy[:, 1])) + pad

    nx = max(16, min(1200, int(math.ceil((x_max - x_min) / g_res))))
    ny = max(16, min(1200, int(math.ceil((y_max - y_min) / g_res))))
    inv_res = 1.0 / g_res

    dist_m = np.full((ny, nx), 1.0, dtype=np.float32)
    ix = np.clip(np.floor((wall_xy[:, 0] - x_min) * inv_res).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.floor((wall_xy[:, 1] - y_min) * inv_res).astype(np.int32), 0, ny - 1)
    dist_m[iy, ix] = 0.0

    # 7 vectorized 3x3 chamfer passes -> exact Euclidean-like field up to 0.56 m
    diag_step = np.float32(g_res * 1.41421356)
    ortho_step = np.float32(g_res)
    for _ in range(7):
      p = np.pad(dist_m, 1, mode="constant", constant_values=1.0)
      ortho = np.minimum(
          np.minimum(p[:-2, 1:-1], p[2:, 1:-1]),
          np.minimum(p[1:-1, :-2], p[1:-1, 2:]),
      ) + ortho_step
      diag = np.minimum(
          np.minimum(p[:-2, :-2], p[:-2, 2:]),
          np.minimum(p[2:, :-2], p[2:, 2:]),
      ) + diag_step
      dist_m = np.minimum(dist_m, np.minimum(ortho, diag))

    score = np.where(
        dist_m <= 0.48, np.exp(-0.5 * (dist_m / 0.14) ** 2), 0.0
    ).astype(np.float32)

    # Penalize placing observed walls onto known walked free-space corridor cells
    if len(traj) > 0:
      f_traj = traj[np.abs(traj[:, 2] - z_floor) <= 0.55]
      if len(f_traj) > 0:
        free = np.zeros((ny, nx), dtype=bool)
        offsets = [
            (dx_i, dy_i)
            for dy_i in range(-3, 4)
            for dx_i in range(-3, 4)
            if math.hypot(dx_i * g_res, dy_i * g_res) <= 0.28
        ]
        t_ix = np.clip(np.floor((f_traj[:, 0] - x_min) * inv_res).astype(np.int32), 0, nx - 1)
        t_iy = np.clip(np.floor((f_traj[:, 1] - y_min) * inv_res).astype(np.int32), 0, ny - 1)
        for tx_i, ty_i in zip(t_ix.tolist(), t_iy.tolist()):
          for dx_i, dy_i in offsets:
            nx_i = tx_i + dx_i
            ny_i = ty_i + dy_i
            if 0 <= nx_i < nx and 0 <= ny_i < ny:
              free[ny_i, nx_i] = True
        score = np.where(free & (dist_m > 0.28), score - np.float32(0.55), score)

    grid = _LocGrid2D(
        x_min=x_min,
        y_min=y_min,
        res=g_res,
        inv_res=inv_res,
        nx=nx,
        ny=ny,
        score=score,
        dist_m=dist_m,
    )
    with self._lock:
      self._loc_grids[key] = grid
    return grid

  @staticmethod
  def _score_poses_2d(
      grid: _LocGrid2D, xy_src: np.ndarray, poses: np.ndarray
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized likelihood, inlier ratio, and matched dists over (B, 3) poses."""
    p = np.asarray(poses, dtype=np.float32)
    pts = np.asarray(xy_src, dtype=np.float32)
    c = np.cos(p[:, 2])[:, None]
    s = np.sin(p[:, 2])[:, None]
    wx = c * pts[None, :, 0] - s * pts[None, :, 1] + p[:, 0:1]
    wy = s * pts[None, :, 0] + c * pts[None, :, 1] + p[:, 1:2]
    ix = np.floor((wx - grid.x_min) * grid.inv_res).astype(np.int32)
    iy = np.floor((wy - grid.y_min) * grid.inv_res).astype(np.int32)
    valid = (ix >= 0) & (ix < grid.nx) & (iy >= 0) & (iy < grid.ny)
    ix_c = np.clip(ix, 0, grid.nx - 1)
    iy_c = np.clip(iy, 0, grid.ny - 1)
    s_mat = np.where(valid, grid.score[iy_c, ix_c], np.float32(0.0))
    d_mat = np.where(valid, grid.dist_m[iy_c, ix_c], np.float32(1.0))
    return np.mean(s_mat, axis=1), np.mean(d_mat < 0.35, axis=1), d_mat

  @classmethod
  def _refine_pose_2d(
      cls,
      grid: _LocGrid2D,
      xy_src: np.ndarray,
      init_rx: float,
      init_ry: float,
      init_yaw: float,
      *,
      xy_window: float,
      yaw_window: float,
      prior_xy_weight: float,
      prior_yaw_weight: float,
      anchor_rx: float | None = None,
      anchor_ry: float | None = None,
      anchor_yaw: float | None = None,
  ) -> tuple[float, float, float, float, float, float]:
    """3-stage coarse-to-fine 2D grid scan matcher down to ~1 cm and ~0.3 deg."""
    ref_x = init_rx if anchor_rx is None else anchor_rx
    ref_y = init_ry if anchor_ry is None else anchor_ry
    ref_yaw = init_yaw if anchor_yaw is None else anchor_yaw

    cur_x, cur_y, cur_yaw = float(init_rx), float(init_ry), float(init_yaw)
    stages = (
        (xy_window, yaw_window, 11, 11),
        (min(0.16, xy_window * 0.45), min(0.08, yaw_window * 0.45), 7, 9),
        (0.035, 0.018, 7, 7),
    )

    best_raw = -1e9
    best_ratio = 0.0
    best_rmse = 9.99
    for n_idx, (xw, yw, nxy, nyaw) in enumerate(stages):
      dx_v = np.linspace(-xw, xw, nxy, dtype=np.float32) + np.float32(cur_x)
      dy_v = np.linspace(-xw, xw, nxy, dtype=np.float32) + np.float32(cur_y)
      dw_v = np.linspace(-yw, yw, nyaw, dtype=np.float32) + np.float32(cur_yaw)
      gx, gy, gw = np.meshgrid(dx_v, dy_v, dw_v, indexing="ij")
      cand = np.stack([gx.ravel(), gy.ravel(), gw.ravel()], axis=1)

      raw_s, ratios, d_mat = cls._score_poses_2d(grid, xy_src, cand)
      if prior_xy_weight > 0.0 or prior_yaw_weight > 0.0:
        dpx = cand[:, 0] - np.float32(ref_x)
        dpy = cand[:, 1] - np.float32(ref_y)
        dpw = np.arctan2(
            np.sin(cand[:, 2] - np.float32(ref_yaw)),
            np.cos(cand[:, 2] - np.float32(ref_yaw)),
        )
        obj = (
            raw_s
            - np.float32(prior_xy_weight) * (dpx * dpx + dpy * dpy)
            - np.float32(prior_yaw_weight) * (dpw * dpw)
        )
      else:
        obj = raw_s

      best_i = int(np.argmax(obj))
      cur_x = float(cand[best_i, 0])
      cur_y = float(cand[best_i, 1])
      cur_yaw = _wrap_angle(float(cand[best_i, 2]))
      best_raw = float(raw_s[best_i])
      best_ratio = float(ratios[best_i])
      if n_idx == len(stages) - 1:
        d_win = d_mat[best_i]
        in_w = d_win < 0.35
        best_rmse = (
            float(np.sqrt(np.mean(np.square(d_win[in_w])))) if np.any(in_w) else 9.99
        )

    return cur_x, cur_y, cur_yaw, best_raw, best_ratio, best_rmse

  def _correct_mapping_drift(
      self,
      pts_odom_xyz: np.ndarray,
      odom_xyz: tuple[float, float, float],
      oyaw: float,
  ) -> None:
    """Tight yaw-focused scan-to-submap correction preventing turnaround slip during mapping."""
    cur_map_pose, cur_map_yaw = self.odom_to_map_pose(odom_xyz, oyaw)
    z_floor = 0.0 if abs(cur_map_pose[2] - self.nominal_base_height_m) < 0.45 else round(cur_map_pose[2] - self.nominal_base_height_m, 2)
    grid = self._ensure_loc_grid2d(z_floor)
    if grid is None:
      return
    src = self._extract_wall_source(pts_odom_xyz, odom_xyz, oyaw, max_pts=200, max_range_m=14.5)
    if len(src) < 25:
      return
    xy_src = src[:, :2]
    s0_arr, _, _ = self._score_poses_2d(
        grid, xy_src, np.array([[cur_map_pose[0], cur_map_pose[1], cur_map_yaw]], dtype=np.float32)
    )
    s0 = float(s0_arr[0])
    rx, ry, ryaw, s_best, ratio, rmse = self._refine_pose_2d(
        grid,
        xy_src,
        cur_map_pose[0],
        cur_map_pose[1],
        cur_map_yaw,
        xy_window=0.08,
        yaw_window=0.12,
        prior_xy_weight=0.80,
        prior_yaw_weight=0.15,
    )
    if s_best - s0 < 0.03 or ratio < 0.45 or rmse > 0.24:
      return
    alpha = 0.50
    bx = cur_map_pose[0] + alpha * (rx - cur_map_pose[0])
    by = cur_map_pose[1] + alpha * (ry - cur_map_pose[1])
    byaw = _wrap_angle(cur_map_yaw + alpha * _wrap_angle(ryaw - cur_map_yaw))
    dyaw = _wrap_angle(byaw - oyaw)
    ox, oy, _ = float(odom_xyz[0]), float(odom_xyz[1]), float(odom_xyz[2])
    c, s = math.cos(dyaw), math.sin(dyaw)
    tx = bx - (c * ox - s * oy)
    ty = by - (s * ox + c * oy)
    with self._lock:
      tz_keep = float(self.t_map_odom[2])
      self.t_map_odom = (float(tx), float(ty), tz_keep, float(dyaw))

  def relocalize(
      self,
      pts_odom_xyz: np.ndarray,
      odom_xyz: tuple[float, float, float],
      odom_rpy: tuple[float, float, float],
      *,
      landmarks: list[tuple[float, float, float]] | None = None,
      full_yaw_search: bool = True,
      base_height_m: float | None = None,
  ) -> tuple[bool, float, float, str]:
    """Aligns live 3D LiDAR scan against saved 3D map via 72-angle 2D likelihood + multi-stage refinement."""
    map_pts, _ = self._ensure_cache()
    if len(map_pts) < 20:
      return False, 0.0, 9.99, "No saved 3D map voxels available to relocalize"

    oyaw = float(odom_rpy[2])
    ox, oy, oz = float(odom_xyz[0]), float(odom_xyz[1]), float(odom_xyz[2])
    src = self._extract_wall_source(
        pts_odom_xyz,
        odom_xyz,
        oyaw,
        max_pts=240,
        max_range_m=14.5,
        base_height_m=base_height_m,
    )
    min_src = 60 if len(map_pts) >= 2000 else 15
    if len(src) < min_src:
      return (
          False,
          0.0,
          9.99,
          f"Too few live LiDAR wall points ({len(src)}/{min_src}) for relocalization",
      )
    xy_src = src[:, :2]

    cur_map_pose, cur_map_yaw = self.odom_to_map_pose(odom_xyz, oyaw)
    floor_zs = self._floor_z_levels()
    multi_floor = len(floor_zs) > 1
    default_dz_g = 0.0 if not multi_floor else float(floor_zs[0])
    cur_dz_g = default_dz_g if not multi_floor else (cur_map_pose[2] - self.nominal_base_height_m)

    grid = self._ensure_loc_grid2d(default_dz_g)
    if grid is None:
      return False, 0.0, 9.99, "Saved 3D map has too few wall features to relocalize"

    seeds: list[tuple[float, float, float, float]] = [
        (cur_map_pose[0], cur_map_pose[1], cur_dz_g, cur_map_yaw),
        (0.0, 0.0, default_dz_g, 0.0),
    ]
    if full_yaw_search:
      anchors: list[tuple[float, float, float]] = [(cur_map_pose[0], cur_map_pose[1], cur_dz_g)]
      if math.hypot(cur_map_pose[0], cur_map_pose[1]) > 0.5:
        anchors.append((0.0, 0.0, default_dz_g))
      if self.trajectory_xyz:
        n_anchors = min(18, len(self.trajectory_xyz))
        idxs_t = np.linspace(0, len(self.trajectory_xyz) - 1, n_anchors, dtype=np.intp)
        for ti in idxs_t.tolist():
          pt = self.trajectory_xyz[ti]
          az_i = default_dz_g if not multi_floor else float(pt[2])
          anchors.append((float(pt[0]), float(pt[1]), az_i))
      anchors.append((float(grid.x_min + 0.5 * grid.nx * grid.res), float(grid.y_min + 0.5 * grid.ny * grid.res), default_dz_g))
      if landmarks:
        for lxyz in landmarks[:4]:
          az_i = default_dz_g if not multi_floor else float(lxyz[2])
          anchors.append((float(lxyz[0]), float(lxyz[1]), az_i))

      # Deduplicate close anchors (within 0.25 m) before 72-angle (5 deg) yaw fan
      uniq_anchors: list[tuple[float, float, float]] = []
      for ax, ay, az in anchors:
        if all(math.hypot(ax - ux, ay - uy) >= 0.25 for ux, uy, _ in uniq_anchors):
          uniq_anchors.append((ax, ay, az))
          if len(uniq_anchors) >= 20:
            break
      for ax, ay, az in uniq_anchors:
        for k in range(72):
          ang = -math.pi + k * (2.0 * math.pi / 72.0)
          seeds.append((ax, ay, az, ang))

    cand_arr = np.array([(s[0], s[1], s[3]) for s in seeds], dtype=np.float32)
    coarse_scores, _, _ = self._score_poses_2d(grid, _uniform_sample(xy_src, 140), cand_arr)
    order = np.argsort(-coarse_scores)

    # Greedy NMS across top diverse peaks so refinement explores distinct hypotheses
    picked_indices: list[int] = []
    for idx_i in order.tolist():
      px, py, pw = float(cand_arr[idx_i, 0]), float(cand_arr[idx_i, 1]), float(cand_arr[idx_i, 2])
      if all(
          math.hypot(px - float(cand_arr[j, 0]), py - float(cand_arr[j, 1])) >= 0.45
          or abs(_wrap_angle(pw - float(cand_arr[j, 2]))) >= 0.35
          for j in picked_indices
      ):
        picked_indices.append(idx_i)
        if len(picked_indices) >= 8:
          break
    if len(picked_indices) < min(8, len(order)):
      for idx_i in order.tolist():
        if idx_i not in picked_indices:
          picked_indices.append(idx_i)
          if len(picked_indices) >= 8:
            break

    best_score = -1e9
    best_inlier = 0.0
    best_rmse = 9.99
    best_pose = (cur_map_pose[0], cur_map_pose[1], default_dz_g, cur_map_yaw)

    for idx_i in picked_indices:
      sx, sy, s_dz, syaw = seeds[idx_i]
      rx, ry, ryaw, raw_s, ratio, rmse = self._refine_pose_2d(
          grid,
          xy_src,
          sx,
          sy,
          syaw,
          xy_window=0.65,
          yaw_window=0.22,
          prior_xy_weight=0.01,
          prior_yaw_weight=0.01,
      )
      if raw_s > best_score or (abs(raw_s - best_score) < 1e-4 and ratio > best_inlier):
        best_score = raw_s
        best_inlier = ratio
        best_rmse = rmse
        best_pose = (rx, ry, s_dz, ryaw)

    if best_inlier < 0.30:
      return (
          False,
          best_inlier,
          best_rmse,
          f"Scan match low ({best_inlier * 100:.0f}% inliers < 30%); move near mapped walls",
      )

    prx, pry, pdz, pyaw = best_pose
    eff_h = self._effective_base_height(base_height_m)
    dyaw = _wrap_angle(pyaw - oyaw)
    c, s = math.cos(dyaw), math.sin(dyaw)
    tx = prx - (c * ox - s * oy)
    ty = pry - (s * ox + c * oy)
    tz = (pdz + eff_h) - oz
    with self._lock:
      self.t_map_odom = (float(tx), float(ty), float(tz), float(dyaw))
      self.relocalized = True
      self.last_match_score = float(best_inlier)
      self._last_track_odom = (ox, oy, oyaw)
    self.save_pose_anchor()

    return (
        True,
        best_inlier,
        best_rmse,
        f"Relocalized to 3D map ({best_inlier * 100:.0f}% inliers, RMSE={best_rmse:.2f}m)",
    )

  def calibrate_at_pose(
      self,
      pts_odom_xyz: np.ndarray,
      odom_xyz: tuple[float, float, float],
      odom_rpy: tuple[float, float, float],
      target_xyz: tuple[float, float, float],
      target_yaw_rad: float,
      *,
      base_height_m: float | None = None,
  ) -> str:
    """Anchors robot to a known landmark pose and snaps cleanly (+/-35 cm, +/-15 deg) to local walls."""
    ox, oy, oz = float(odom_xyz[0]), float(odom_xyz[1]), float(odom_xyz[2])
    oyaw = float(odom_rpy[2])
    rx = float(target_xyz[0])
    ry = float(target_xyz[1])
    z_floor = float(target_xyz[2])
    ryaw = float(target_yaw_rad)

    snapped_note = "anchored exactly at landmark pose"
    match_ratio = 1.0
    if len(self._voxels) >= 40:
      grid = self._ensure_loc_grid2d(z_floor)
      src = self._extract_wall_source(
          pts_odom_xyz,
          odom_xyz,
          oyaw,
          max_pts=240,
          max_range_m=14.5,
          base_height_m=base_height_m,
      )
      if grid is not None and len(src) >= 20:
        srx, sry, sryaw, _, ratio, rmse = self._refine_pose_2d(
            grid,
            src[:, :2],
            rx,
            ry,
            ryaw,
            xy_window=0.35,
            yaw_window=0.26,
            prior_xy_weight=0.15,
            prior_yaw_weight=0.20,
        )
        if ratio >= 0.30:
          rx, ry, ryaw = srx, sry, sryaw
          match_ratio = ratio
          snapped_note = f"snapped to walls ({ratio * 100:.0f}% inliers, RMSE={rmse:.2f}m)"

    eff_h = self._effective_base_height(base_height_m)
    dyaw = _wrap_angle(ryaw - oyaw)
    c, s = math.cos(dyaw), math.sin(dyaw)
    tx = rx - (c * ox - s * oy)
    ty = ry - (s * ox + c * oy)
    tz = (z_floor + eff_h) - oz
    with self._lock:
      self.t_map_odom = (float(tx), float(ty), float(tz), float(dyaw))
      self.relocalized = True
      self.last_match_score = float(match_ratio)
      self._last_track_odom = (ox, oy, oyaw)
    self.save_pose_anchor()
    return f"Pose calibrated to ({rx:.2f}, {ry:.2f}) — {snapped_note}"

  def evaluate_current_match(
      self,
      pts_odom_xyz: np.ndarray,
      odom_xyz: tuple[float, float, float],
      odom_rpy: tuple[float, float, float],
      *,
      base_height_m: float | None = None,
      timestamp_s: float | None = None,
  ) -> float:
    """Scores the current scan-to-map alignment without mutating t_map_odom."""
    if len(self._voxels) < 20 or not self.relocalized or self.recording:
      return self.last_match_score
    oyaw = float(odom_rpy[2])
    src = self._extract_wall_source(
        pts_odom_xyz,
        odom_xyz,
        oyaw,
        max_pts=240,
        max_range_m=14.5,
        base_height_m=base_height_m,
        timestamp_s=timestamp_s,
    )
    if len(src) < 20:
      return self.last_match_score

    cur_map_pose, cur_map_yaw = self.odom_to_map_pose(odom_xyz, oyaw)
    floor_zs = self._floor_z_levels()
    z_floor = (
        0.0
        if len(floor_zs) <= 1
        else min(
            floor_zs,
            key=lambda zf: abs((cur_map_pose[2] - self.nominal_base_height_m) - zf),
        )
    )
    grid = self._ensure_loc_grid2d(z_floor)
    if grid is None:
      return self.last_match_score

    _, r0_arr, _ = self._score_poses_2d(
        grid,
        src[:, :2],
        np.array([[cur_map_pose[0], cur_map_pose[1], cur_map_yaw]], dtype=np.float32),
    )
    score_val = float(r0_arr[0])
    with self._lock:
      self.last_match_score = score_val
    return score_val

  def track_pose(
      self,
      pts_odom_xyz: np.ndarray,
      odom_xyz: tuple[float, float, float],
      odom_rpy: tuple[float, float, float],
      timestamp_s: float | None = None,
      *,
      base_height_m: float | None = None,
  ) -> bool:
    """Motion-gated, zero-slide ~1 Hz local scan-to-map tracking."""
    if len(self._voxels) < 20 or not self.relocalized or self.recording:
      return False
    oyaw = float(odom_rpy[2])
    ox, oy, _ = float(odom_xyz[0]), float(odom_xyz[1]), float(odom_xyz[2])
    if self._last_track_odom is None:
      self._last_track_odom = (ox, oy, oyaw)
      return False
    lx, ly, lyaw = self._last_track_odom
    if math.hypot(ox - lx, oy - ly) < 0.08 and abs(_wrap_angle(oyaw - lyaw)) < 0.06:
      return False

    now = float(timestamp_s) if timestamp_s is not None else time.monotonic()
    if self._last_track_time_s > -1e8 and now < self._last_track_time_s - 0.5:
      self._last_track_time_s = -1e9
    if now - self._last_track_time_s < 0.85:
      return False
    self._last_track_time_s = now
    self._last_track_odom = (ox, oy, oyaw)

    src = self._extract_wall_source(
        pts_odom_xyz,
        odom_xyz,
        oyaw,
        max_pts=240,
        max_range_m=14.5,
        base_height_m=base_height_m,
        timestamp_s=now,
    )
    if len(src) < 20:
      return False
    xy_src = src[:, :2]

    cur_map_pose, cur_map_yaw = self.odom_to_map_pose(odom_xyz, oyaw)
    floor_zs = self._floor_z_levels()
    z_floor = 0.0 if len(floor_zs) <= 1 else min(floor_zs, key=lambda zf: abs((cur_map_pose[2] - self.nominal_base_height_m) - zf))
    grid = self._ensure_loc_grid2d(z_floor)
    if grid is None:
      return False

    s0_arr, r0_arr, _ = self._score_poses_2d(
        grid, xy_src, np.array([[cur_map_pose[0], cur_map_pose[1], cur_map_yaw]], dtype=np.float32)
    )
    s0 = float(s0_arr[0])

    prx, pry, pyaw, s_best, ratio, rmse = self._refine_pose_2d(
        grid,
        xy_src,
        cur_map_pose[0],
        cur_map_pose[1],
        cur_map_yaw,
        xy_window=0.16,
        yaw_window=0.10,
        prior_xy_weight=0.35,
        prior_yaw_weight=0.45,
    )
    # Strong zero-slide guard: ignore flat-wall noise when stationary or along straight walls
    if s_best - s0 < 0.045 or ratio < 0.45 or rmse > 0.22:
      with self._lock:
        self.last_match_score = float(r0_arr[0])
      return False

    corr_x = prx - cur_map_pose[0]
    corr_y = pry - cur_map_pose[1]
    corr_yaw = _wrap_angle(pyaw - cur_map_yaw)
    if math.hypot(corr_x, corr_y) > 0.30 or abs(corr_yaw) > 0.22:
      return False

    alpha = 0.35
    bx = cur_map_pose[0] + alpha * corr_x
    by = cur_map_pose[1] + alpha * corr_y
    byaw = _wrap_angle(cur_map_yaw + alpha * corr_yaw)
    dyaw = _wrap_angle(byaw - oyaw)
    c, s = math.cos(dyaw), math.sin(dyaw)
    tx = bx - (c * ox - s * oy)
    ty = by - (s * ox + c * oy)
    with self._lock:
      tz_keep = float(self.t_map_odom[2])
      self.t_map_odom = (float(tx), float(ty), tz_keep, float(dyaw))
      self.last_match_score = float(ratio)
    if self._last_anchor_save_s > -1e8 and now < self._last_anchor_save_s - 0.5:
      self._last_anchor_save_s = -1e9
    if now - self._last_anchor_save_s >= 5.0:
      self._last_anchor_save_s = now
      self.save_pose_anchor()
    return True

  # ------------------------------------------------------------------
  # Web dashboard / API 3D snapshot
  # ------------------------------------------------------------------
  def get_viewer_payload(
      self, max_map_pts: int = 4000, max_scan_pts: int = 450
  ) -> dict[str, Any]:
    map_pts, hits = self._ensure_cache()
    with self._lock:
      scan_pts = self.live_scan_map
      traj = list(self.trajectory_xyz)
      recording = self.recording
      voxel_count = len(self._voxels)
      scan_count = self.scan_count
      has_saved_map = self.has_saved_map
      relocalized = self.relocalized
      match_score = self.last_match_score
      t_map_odom = list(self.t_map_odom)

    vis_pts = map_pts
    if len(vis_pts) > 0:
      min_h = 2 if scan_count >= 5 else 1
      filt = vis_pts[hits >= min_h]
      if len(filt) >= 16:
        vis_pts = filt
      vis_pts = _uniform_sample(vis_pts, max_map_pts)

    scan_pts = _uniform_sample(scan_pts, max_scan_pts)

    if len(traj) > 600:
      t_idxs = np.linspace(0, len(traj) - 1, 600, dtype=np.intp)
      traj = [traj[i] for i in t_idxs.tolist()]

    return {
        "recording": recording,
        "voxel_count": voxel_count,
        "scan_count": scan_count,
        "has_saved_map": has_saved_map,
        "relocalized": relocalized,
        "match_score": round(float(match_score), 3),
        "t_map_odom": [round(float(v), 4) for v in t_map_odom],
        "map_points": np.round(vis_pts, 2).tolist() if len(vis_pts) > 0 else [],
        "live_scan": np.round(scan_pts, 2).tolist() if len(scan_pts) > 0 else [],
        "trajectory": [[round(p[0], 2), round(p[1], 2), round(p[2], 2)] for p in traj],
    }
