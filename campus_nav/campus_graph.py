"""Multi-floor topological graph and per-floor 2D occupancy grid A* planner."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import math
import pathlib
from typing import Any

import numpy as np
import yaml


@dataclass(frozen=True)
class Landmark:
  """Named navigable campus destination on a specific floor."""

  landmark_id: str
  name: str
  floor_id: int
  xyz: tuple[float, float, float]
  yaw_rad: float
  color: tuple[float, float, float] = (0.2, 0.7, 0.9)


@dataclass(frozen=True)
class FloorSpec:
  """Static geometry and occupancy bounds for one building floor."""

  floor_id: int
  name: str
  z_m: float
  x_min: float
  x_max: float
  y_min: float
  y_max: float
  walls: tuple[tuple[float, float, float, float, float], ...]
  deck_slabs: tuple[tuple[float, float, float, float], ...]
  grid_blockers: tuple[tuple[float, float, float, float], ...]


@dataclass(frozen=True)
class ConnectorSpec:
  """Inter-floor transition such as an indoor ramp or stair flight."""

  connector_id: str
  name: str
  connector_type: str
  from_floor: int
  to_floor: int
  width_m: float
  entry_xyz: tuple[float, float, float]
  start_xyz: tuple[float, float, float]
  end_xyz: tuple[float, float, float]
  exit_xyz: tuple[float, float, float]
  approach_radius_m: float = 0.42
  climb_speed_mps: float = 0.40


@dataclass(frozen=True)
class RouteSegment:
  """Single-floor or inter-floor segment of a complete Point-A to Point-B route."""

  kind: str  # "floor" | "connector"
  floor_id: int
  waypoints_xyz: tuple[tuple[float, float, float], ...]
  connector_id: str | None = None
  connector_type: str | None = None
  target_yaw_rad: float | None = None


class _FloorGrid:
  """Cached 2D occupancy grid with wall inflation and clearance cost field."""

  def __init__(
      self,
      floor: FloorSpec,
      resolution_m: float,
      inflation_m: float,
  ) -> None:
    self.floor = floor
    self.res = float(resolution_m)
    self.nx = max(1, int(math.ceil((floor.x_max - floor.x_min) / self.res)))
    self.ny = max(1, int(math.ceil((floor.y_max - floor.y_min) / self.res)))

    xs = floor.x_min + (np.arange(self.nx) + 0.5) * self.res
    ys = floor.y_min + (np.arange(self.ny) + 0.5) * self.res
    gx, gy = np.meshgrid(xs, ys)  # shape (ny, nx)

    raw_blocked = np.zeros((self.ny, self.nx), dtype=bool)
    if floor.deck_slabs:
      on_deck = np.zeros((self.ny, self.nx), dtype=bool)
      for cx, cy, hx, hy in floor.deck_slabs:
        on_deck |= (np.abs(gx - cx) <= hx) & (np.abs(gy - cy) <= hy)
      raw_blocked |= ~on_deck

    for cx, cy, hx, hy, _ in floor.walls:
      raw_blocked |= (np.abs(gx - cx) <= hx) & (np.abs(gy - cy) <= hy)

    for cx, cy, hx, hy in floor.grid_blockers:
      raw_blocked |= (np.abs(gx - cx) <= hx) & (np.abs(gy - cy) <= hy)

    # Multi-source BFS for exact Euclidean-like cell distance to obstacles
    dist_cells = np.full((self.ny, self.nx), np.inf, dtype=np.float32)
    queue: deque[tuple[int, int]] = deque()
    blocked_y, blocked_x = np.nonzero(raw_blocked)
    for iy, ix in zip(blocked_y.tolist(), blocked_x.tolist()):
      dist_cells[iy, ix] = 0.0
      queue.append((iy, ix))

    neighbors = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, 1.4142),
        (-1, 1, 1.4142),
        (1, -1, 1.4142),
        (1, 1, 1.4142),
    )
    while queue:
      cy_i, cx_i = queue.popleft()
      d0 = float(dist_cells[cy_i, cx_i])
      for dy, dx, step_d in neighbors:
        ny_i, nx_i = cy_i + dy, cx_i + dx
        if 0 <= ny_i < self.ny and 0 <= nx_i < self.nx:
          nd = d0 + step_d
          if nd < dist_cells[ny_i, nx_i]:
            dist_cells[ny_i, nx_i] = nd
            queue.append((ny_i, nx_i))

    self.dist_m = dist_cells * self.res
    self.blocked = self.dist_m < float(inflation_m)
    self.static_dist_m = self.dist_m.copy()
    self.static_blocked = self.blocked.copy()
    self.dynamic_hits = np.zeros((self.ny, self.nx), dtype=np.uint8)
    self._dynamic_marked = np.zeros((self.ny, self.nx), dtype=bool)

  def clear_dynamic_obstacles(self) -> None:
    self.dynamic_hits.fill(0)
    self._dynamic_marked.fill(False)
    self.dist_m = self.static_dist_m.copy()
    self.blocked = self.static_blocked.copy()

  def register_dynamic_points(
      self,
      world_xy_pts: list[tuple[float, float]],
      dynamic_inflation_m: float = 0.38,
      min_hits: int = 2,
  ) -> bool:
    """Marks confirmed dynamic obstacles in the floor grid and inflates around them."""
    newly_blocked = False
    r_inf = int(math.ceil(dynamic_inflation_m / self.res))
    r_field = r_inf + 3
    for wx, wy in world_xy_pts:
      if (
          wx < self.floor.x_min
          or wx >= self.floor.x_max
          or wy < self.floor.y_min
          or wy >= self.floor.y_max
      ):
        continue
      ix, iy = self.world_to_grid(wx, wy)
      if self.static_dist_m[iy, ix] < 0.24:
        continue
      if self.dynamic_hits[iy, ix] < 10:
        self.dynamic_hits[iy, ix] += 1
      if self.dynamic_hits[iy, ix] < min_hits or self._dynamic_marked[iy, ix]:
        continue

      self._dynamic_marked[iy, ix] = True
      for dy in range(-r_field, r_field + 1):
        ny_i = iy + dy
        if not (0 <= ny_i < self.ny):
          continue
        for dx in range(-r_field, r_field + 1):
          nx_i = ix + dx
          if not (0 <= nx_i < self.nx):
            continue
          d_m = math.hypot(dx * self.res, dy * self.res)
          if d_m < self.dist_m[ny_i, nx_i]:
            self.dist_m[ny_i, nx_i] = d_m
          if d_m <= dynamic_inflation_m and not self.blocked[ny_i, nx_i]:
            self.blocked[ny_i, nx_i] = True
            newly_blocked = True
    return newly_blocked

  def path_is_blocked(
      self,
      waypoints_xyz: tuple[tuple[float, float, float], ...],
      start_idx: int,
      horizon_m: float = 2.4,
  ) -> bool:
    if not waypoints_xyz:
      return False
    idx0 = max(0, min(start_idx, len(waypoints_xyz) - 1))
    accum = 0.0
    for i in range(idx0, len(waypoints_xyz)):
      wx, wy, _ = waypoints_xyz[i]
      ix, iy = self.world_to_grid(wx, wy)
      if self.blocked[iy, ix]:
        return True
      if i + 1 < len(waypoints_xyz):
        nx_w, ny_w, _ = waypoints_xyz[i + 1]
        mx, my = 0.5 * (wx + nx_w), 0.5 * (wy + ny_w)
        mix, miy = self.world_to_grid(mx, my)
        if self.blocked[miy, mix]:
          return True
        accum += math.hypot(nx_w - wx, ny_w - wy)
        if accum >= horizon_m:
          break
    return False

  def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
    ix = int(math.floor((x - self.floor.x_min) / self.res))
    iy = int(math.floor((y - self.floor.y_min) / self.res))
    ix = max(0, min(self.nx - 1, ix))
    iy = max(0, min(self.ny - 1, iy))
    return ix, iy

  def grid_to_world(self, ix: int, iy: int) -> tuple[float, float]:
    x = self.floor.x_min + (ix + 0.5) * self.res
    y = self.floor.y_min + (iy + 0.5) * self.res
    return float(x), float(y)

  def nearest_free_cell(
      self, ix: int, iy: int, max_radius_cells: int = 12
  ) -> tuple[int, int]:
    if not self.blocked[iy, ix]:
      return ix, iy
    visited = {(ix, iy)}
    q = deque([(ix, iy)])
    while q:
      cx, cy = q.popleft()
      if abs(cx - ix) > max_radius_cells or abs(cy - iy) > max_radius_cells:
        continue
      if not self.blocked[cy, cx]:
        return cx, cy
      for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        nx_i, ny_i = cx + dx, cy + dy
        if (
            0 <= nx_i < self.nx
            and 0 <= ny_i < self.ny
            and (nx_i, ny_i) not in visited
        ):
          visited.add((nx_i, ny_i))
          q.append((nx_i, ny_i))
    raise ValueError(
        f"No free grid cell near ({ix}, {iy}) on floor {self.floor.floor_id}"
    )

  def line_of_sight(
      self, p0: tuple[float, float], p1: tuple[float, float]
  ) -> bool:
    dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    steps = max(2, int(math.ceil(dist / (0.35 * self.res))))
    for s in range(steps + 1):
      t = s / steps
      x = p0[0] + t * (p1[0] - p0[0])
      y = p0[1] + t * (p1[1] - p0[1])
      ix, iy = self.world_to_grid(x, y)
      if self.blocked[iy, ix]:
        return False
    return True

  def astar(
      self, start_xy: tuple[float, float], goal_xy: tuple[float, float]
  ) -> list[tuple[float, float]]:
    start_ix, start_iy = self.world_to_grid(*start_xy)
    sx, sy = self.nearest_free_cell(start_ix, start_iy)
    gx, gy = self.nearest_free_cell(*self.world_to_grid(*goal_xy))
    start_safe = self.grid_to_world(sx, sy) if self.blocked[start_iy, start_ix] else start_xy

    if (sx, sy) == (gx, gy):
      return [start_safe, goal_xy]

    g_score: dict[tuple[int, int], float] = {(sx, sy): 0.0}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    heap: list[tuple[float, int, int]] = [
        (math.hypot(gx - sx, gy - sy), sx, sy)
    ]
    closed: set[tuple[int, int]] = set()
    moves = (
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, 1.41421356),
        (1, -1, 1.41421356),
        (-1, 1, 1.41421356),
        (-1, -1, 1.41421356),
    )

    found = False
    while heap:
      _, cx, cy = heapq.heappop(heap)
      if (cx, cy) in closed:
        continue
      closed.add((cx, cy))
      if (cx, cy) == (gx, gy):
        found = True
        break

      cur_g = g_score[(cx, cy)]
      for dx, dy, step_cost in moves:
        nx_i, ny_i = cx + dx, cy + dy
        if not (0 <= nx_i < self.nx and 0 <= ny_i < self.ny):
          continue
        if self.blocked[ny_i, nx_i] or (nx_i, ny_i) in closed:
          continue
        # Prevent diagonal corner cutting across blocked orthogonal neighbors.
        if dx != 0 and dy != 0:
          if self.blocked[cy, nx_i] or self.blocked[ny_i, cx]:
            continue
        clearance = float(self.dist_m[ny_i, nx_i])
        clearance_penalty = max(0.0, 0.85 - clearance) * 0.6
        tentative_g = cur_g + step_cost * self.res + clearance_penalty
        if tentative_g < g_score.get((nx_i, ny_i), math.inf):
          g_score[(nx_i, ny_i)] = tentative_g
          came_from[(nx_i, ny_i)] = (cx, cy)
          h = math.hypot(gx - nx_i, gy - ny_i) * self.res
          heapq.heappush(heap, (tentative_g + h, nx_i, ny_i))

    if not found:
      raise RuntimeError(
          f"No path on floor {self.floor.floor_id} from {start_xy} to {goal_xy}"
      )

    raw_cells = [(gx, gy)]
    cur = (gx, gy)
    while cur in came_from:
      cur = came_from[cur]
      raw_cells.append(cur)
    raw_cells.reverse()

    pts = [start_safe] + [self.grid_to_world(ix, iy) for ix, iy in raw_cells[1:-1]] + [goal_xy]
    # String-pull shortcutting on inflated occupancy grid
    smoothed: list[tuple[float, float]] = [pts[0]]
    idx = 0
    while idx < len(pts) - 1:
      far = len(pts) - 1
      while far > idx + 1:
        if self.line_of_sight(pts[idx], pts[far]):
          break
        far -= 1
      smoothed.append(pts[far])
      idx = far

    # Resample segments cleanly at <= 0.45 m spacing
    dense: list[tuple[float, float]] = [smoothed[0]]
    for a, b in zip(smoothed[:-1], smoothed[1:]):
      seg_len = math.hypot(b[0] - a[0], b[1] - a[1])
      n_sub = max(1, int(math.ceil(seg_len / 0.45)))
      for k in range(1, n_sub + 1):
        t = k / n_sub
        dense.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return dense


class CampusGraph:
  """Multi-floor campus map combining 2D floor grids and inter-floor connectors."""

  def __init__(
      self,
      floors: dict[int, FloorSpec],
      connectors: list[ConnectorSpec],
      landmarks: dict[str, Landmark],
      resolution_m: float = 0.20,
      inflation_m: float = 0.44,
  ) -> None:
    self.floors = floors
    self.connectors = connectors
    self.landmarks = landmarks
    self.resolution_m = resolution_m
    self.inflation_m = inflation_m
    self._grids: dict[int, _FloorGrid] = {
        fid: _FloorGrid(floor, resolution_m, inflation_m)
        for fid, floor in floors.items()
    }

  @classmethod
  def from_yaml(cls, path: str | pathlib.Path) -> CampusGraph:
    raw: dict[str, Any] = yaml.safe_load(
        pathlib.Path(path).read_text(encoding="utf-8")
    )
    robot_cfg = raw.get("robot", {})
    resolution_m = float(robot_cfg.get("grid_resolution_m", 0.20))
    inflation_m = float(robot_cfg.get("planning_inflation_m", 0.44))

    floors: dict[int, FloorSpec] = {}
    for item in raw["floors"]:
      fid = int(item["floor_id"])
      b = item["bounds"]
      floors[fid] = FloorSpec(
          floor_id=fid,
          name=str(item["name"]),
          z_m=float(item["z_m"]),
          x_min=float(b["x_min"]),
          x_max=float(b["x_max"]),
          y_min=float(b["y_min"]),
          y_max=float(b["y_max"]),
          walls=tuple(tuple(float(v) for v in w) for w in item.get("walls", [])),
          deck_slabs=tuple(
              tuple(float(v) for v in s) for s in item.get("deck_slabs", [])
          ),
          grid_blockers=tuple(
              tuple(float(v) for v in g) for g in item.get("grid_blockers", [])
          ),
      )

    connectors: list[ConnectorSpec] = []
    for c in raw.get("connectors", []):
      connectors.append(
          ConnectorSpec(
              connector_id=str(c["connector_id"]),
              name=str(c["name"]),
              connector_type=str(c["type"]),
              from_floor=int(c["from_floor"]),
              to_floor=int(c["to_floor"]),
              width_m=float(c["width_m"]),
              entry_xyz=tuple(float(v) for v in c["entry_xyz"]),
              start_xyz=tuple(float(v) for v in c["start_xyz"]),
              end_xyz=tuple(float(v) for v in c["end_xyz"]),
              exit_xyz=tuple(float(v) for v in c["exit_xyz"]),
              approach_radius_m=float(c.get("approach_radius_m", 0.42)),
              climb_speed_mps=float(c.get("climb_speed_mps", 0.40)),
          )
      )

    landmarks: dict[str, Landmark] = {}
    for lid, lm in raw["landmarks"].items():
      landmarks[str(lid)] = Landmark(
          landmark_id=str(lid),
          name=str(lm["name"]),
          floor_id=int(lm["floor_id"]),
          xyz=tuple(float(v) for v in lm["xyz"]),
          yaw_rad=float(lm.get("yaw_rad", 0.0)),
          color=tuple(float(v) for v in lm.get("color", (0.2, 0.7, 0.9))),
      )

    return cls(
        floors=floors,
        connectors=connectors,
        landmarks=landmarks,
        resolution_m=resolution_m,
        inflation_m=inflation_m,
    )

  def infer_floor(self, z_m: float) -> int:
    return min(
        self.floors.keys(),
        key=lambda fid: abs(self.floors[fid].z_m - z_m),
    )

  def plan_floor_path(
      self,
      floor_id: int,
      start_xy: tuple[float, float],
      goal_xy: tuple[float, float],
  ) -> list[tuple[float, float]]:
    if floor_id not in self._grids:
      raise KeyError(f"Unknown floor_id={floor_id}")
    return self._grids[floor_id].astar(start_xy, goal_xy)

  def clear_dynamic_obstacles(self) -> None:
    for grid in self._grids.values():
      grid.clear_dynamic_obstacles()

  def register_obstacles_from_body(
      self,
      floor_id: int,
      robot_xyz: tuple[float, float, float],
      robot_yaw_rad: float,
      obstacle_points_body_xy: tuple[tuple[float, float], ...],
      *,
      min_hits: int = 2,
  ) -> bool:
    if floor_id not in self._grids or not obstacle_points_body_xy:
      return False
    cy, sy = math.cos(robot_yaw_rad), math.sin(robot_yaw_rad)
    rx, ry, _ = robot_xyz
    world_pts = [
        (rx + cy * bx - sy * by, ry + sy * bx + cy * by)
        for bx, by in obstacle_points_body_xy
    ]
    return self._grids[floor_id].register_dynamic_points(
        world_pts, min_hits=min_hits
    )

  def is_segment_blocked(
      self, segment: RouteSegment | None, progress_idx: int
  ) -> bool:
    if segment is None or segment.kind != "floor" or segment.floor_id not in self._grids:
      return False
    return self._grids[segment.floor_id].path_is_blocked(
        segment.waypoints_xyz, progress_idx
    )

  @staticmethod
  def _resample_waypoints_3d(
      pts_xyz: tuple[tuple[float, float, float], ...], max_step_m: float = 0.40
  ) -> tuple[tuple[float, float, float], ...]:
    """Resamples 3D polyline vertices so adjacent waypoints are <= max_step_m apart."""
    if len(pts_xyz) <= 1:
      return pts_xyz
    dense: list[tuple[float, float, float]] = [pts_xyz[0]]
    for a, b in zip(pts_xyz[:-1], pts_xyz[1:]):
      seg_len = math.sqrt(
          (b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2
      )
      n_sub = max(1, int(math.ceil(seg_len / max_step_m)))
      for k in range(1, n_sub + 1):
        t = k / n_sub
        dense.append((
            a[0] + t * (b[0] - a[0]),
            a[1] + t * (b[1] - a[1]),
            a[2] + t * (b[2] - a[2]),
        ))
    return tuple(dense)

  def connector_slope_rad(
      self,
      segment: RouteSegment | None,
      robot_xyz: tuple[float, float, float],
  ) -> float:
    """Returns signed ramp pitch (>0 uphill, <0 downhill) when robot is on connector."""
    if segment is None or segment.kind != "connector" or not segment.connector_id:
      return 0.0
    conn = next(
        (c for c in self.connectors if c.connector_id == segment.connector_id),
        None,
    )
    if conn is None:
      return 0.0

    descending = segment.waypoints_xyz[-1][2] < segment.waypoints_xyz[0][2]
    p_start = conn.end_xyz if descending else conn.start_xyz
    p_end = conn.start_xyz if descending else conn.end_xyz
    dx = p_end[0] - p_start[0]
    dy = p_end[1] - p_start[1]
    dz = p_end[2] - p_start[2]
    L_xy = math.hypot(dx, dy)
    if L_xy < 1e-3:
      return 0.0
    proj = ((robot_xyz[0] - p_start[0]) * dx + (robot_xyz[1] - p_start[1]) * dy) / L_xy
    if -0.25 <= proj <= L_xy + 0.25:
      return math.atan2(dz, L_xy)
    return 0.0

  def _find_connector(self, src_floor: int, dst_floor: int) -> tuple[ConnectorSpec, bool]:
    for c in self.connectors:
      if c.from_floor == src_floor and c.to_floor == dst_floor:
        return c, False
      if c.to_floor == src_floor and c.from_floor == dst_floor:
        return c, True
    raise RuntimeError(
        f"No connector links floor {src_floor} and floor {dst_floor}"
    )

  def _plan_leg(
      self,
      start_xyz: tuple[float, float, float],
      start_floor: int,
      goal_xyz: tuple[float, float, float],
      goal_floor: int,
      goal_yaw_rad: float | None = None,
  ) -> list[RouteSegment]:
    if start_floor == goal_floor:
      z_floor = self.floors[start_floor].z_m
      pts_2d = self.plan_floor_path(start_floor, start_xyz[:2], goal_xyz[:2])
      return [
          RouteSegment(
              kind="floor",
              floor_id=start_floor,
              waypoints_xyz=tuple((x, y, z_floor) for x, y in pts_2d),
              target_yaw_rad=goal_yaw_rad,
          )
      ]

    conn, reversed_dir = self._find_connector(start_floor, goal_floor)
    if not reversed_dir:
      c_entry = conn.entry_xyz
      c_waypoints = self._resample_waypoints_3d(
          (conn.entry_xyz, conn.start_xyz, conn.end_xyz, conn.exit_xyz),
          max_step_m=0.40,
      )
      c_exit = conn.exit_xyz
    else:
      c_entry = conn.exit_xyz
      c_waypoints = self._resample_waypoints_3d(
          (conn.exit_xyz, conn.end_xyz, conn.start_xyz, conn.entry_xyz),
          max_step_m=0.40,
      )
      c_exit = conn.entry_xyz

    z_start = self.floors[start_floor].z_m
    z_goal = self.floors[goal_floor].z_m

    leg1_2d = self.plan_floor_path(start_floor, start_xyz[:2], c_entry[:2])
    leg2_2d = self.plan_floor_path(goal_floor, c_exit[:2], goal_xyz[:2])

    return [
        RouteSegment(
            kind="floor",
            floor_id=start_floor,
            waypoints_xyz=tuple((x, y, z_start) for x, y in leg1_2d),
        ),
        RouteSegment(
            kind="connector",
            floor_id=start_floor,
            waypoints_xyz=c_waypoints,
            connector_id=conn.connector_id,
            connector_type=conn.connector_type,
        ),
        RouteSegment(
            kind="floor",
            floor_id=goal_floor,
            waypoints_xyz=tuple((x, y, z_goal) for x, y in leg2_2d),
            target_yaw_rad=goal_yaw_rad,
        ),
    ]

  def plan_mission(
      self,
      current_xyz: tuple[float, float, float],
      current_floor: int,
      start_landmark_id: str | None,
      goal_landmark_id: str,
  ) -> list[RouteSegment]:
    if goal_landmark_id not in self.landmarks:
      raise KeyError(f"Unknown goal landmark: {goal_landmark_id!r}")
    goal_lm = self.landmarks[goal_landmark_id]

    segments: list[RouteSegment] = []
    leg_start_xyz = current_xyz
    leg_start_floor = current_floor

    if start_landmark_id and start_landmark_id != "current":
      if start_landmark_id not in self.landmarks:
        raise KeyError(f"Unknown start landmark: {start_landmark_id!r}")
      start_lm = self.landmarks[start_landmark_id]
      dist_to_start = math.hypot(
          current_xyz[0] - start_lm.xyz[0], current_xyz[1] - start_lm.xyz[1]
      )
      if current_floor != start_lm.floor_id or dist_to_start > 0.55:
        segments.extend(
            self._plan_leg(
                current_xyz,
                current_floor,
                start_lm.xyz,
                start_lm.floor_id,
                goal_yaw_rad=start_lm.yaw_rad,
            )
        )
        leg_start_xyz = start_lm.xyz
        leg_start_floor = start_lm.floor_id

    if (
        leg_start_floor == goal_lm.floor_id
        and math.hypot(
            leg_start_xyz[0] - goal_lm.xyz[0], leg_start_xyz[1] - goal_lm.xyz[1]
        )
        < 0.25
        and segments
    ):
      return segments

    segments.extend(
        self._plan_leg(
            leg_start_xyz,
            leg_start_floor,
            goal_lm.xyz,
            goal_lm.floor_id,
            goal_yaw_rad=goal_lm.yaw_rad,
        )
    )
    return segments

  def to_summary_dict(self) -> dict[str, Any]:
    return {
        "floors": [
            {
                "floor_id": f.floor_id,
                "name": f.name,
                "z_m": f.z_m,
                "bounds": {
                    "x_min": f.x_min,
                    "x_max": f.x_max,
                    "y_min": f.y_min,
                    "y_max": f.y_max,
                },
                "walls": [list(w) for w in f.walls],
                "deck_slabs": [list(s) for s in f.deck_slabs],
            }
            for f in sorted(self.floors.values(), key=lambda x: x.floor_id)
        ],
        "connectors": [
            {
                "connector_id": c.connector_id,
                "name": c.name,
                "type": c.connector_type,
                "from_floor": c.from_floor,
                "to_floor": c.to_floor,
                "width_m": c.width_m,
                "entry_xyz": list(c.entry_xyz),
                "start_xyz": list(c.start_xyz),
                "end_xyz": list(c.end_xyz),
                "exit_xyz": list(c.exit_xyz),
            }
            for c in self.connectors
        ],
        "landmarks": [
            {
                "landmark_id": lm.landmark_id,
                "name": lm.name,
                "floor_id": lm.floor_id,
                "xyz": list(lm.xyz),
                "yaw_rad": lm.yaw_rad,
                "color": list(lm.color),
            }
            for lm in self.landmarks.values()
        ],
    }

  def upsert_landmark(
      self,
      landmark_id: str,
      name: str,
      floor_id: int,
      xyz: tuple[float, float, float],
      yaw_rad: float,
      color: tuple[float, float, float] = (0.22, 0.78, 0.48),
  ) -> Landmark:
    """Adds or updates a named campus landmark in memory."""
    lm = Landmark(
        landmark_id=str(landmark_id),
        name=str(name),
        floor_id=int(floor_id),
        xyz=(round(float(xyz[0]), 3), round(float(xyz[1]), 3), round(float(xyz[2]), 3)),
        yaw_rad=round(float(yaw_rad), 4),
        color=(float(color[0]), float(color[1]), float(color[2])),
    )
    self.landmarks[lm.landmark_id] = lm
    return lm

  def rebuild_geometry(
      self,
      floors: dict[int, FloorSpec],
      connectors: list[ConnectorSpec],
  ) -> None:
    """Replaces floor/connector geometry and rebuilds planning grids while preserving landmarks."""
    self.floors = dict(floors)
    self.connectors = list(connectors)
    self._grids = {
        fid: _FloorGrid(floor, self.resolution_m, self.inflation_m)
        for fid, floor in self.floors.items()
    }

  def save_to_yaml(self, yaml_path: str | pathlib.Path) -> None:
    """Persists full campus config (robot, floors, connectors, landmarks) cleanly to YAML."""
    path = pathlib.Path(yaml_path)
    raw: dict[str, Any] = {}
    if path.is_file():
      loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
      if isinstance(loaded, dict):
        raw = loaded

    robot_cfg = raw.get("robot", {}) if isinstance(raw.get("robot"), dict) else {}
    robot_cfg.setdefault("name", "unitree_go2_edu")
    robot_cfg.setdefault("footprint_radius_m", 0.36)
    robot_cfg["planning_inflation_m"] = round(float(self.inflation_m), 3)
    robot_cfg["grid_resolution_m"] = round(float(self.resolution_m), 3)
    raw["robot"] = robot_cfg

    floors_out: list[dict[str, Any]] = []
    for fid in sorted(self.floors.keys()):
      f = self.floors[fid]
      f_dict: dict[str, Any] = {
          "floor_id": int(f.floor_id),
          "name": str(f.name),
          "z_m": round(float(f.z_m), 3),
          "bounds": {
              "x_min": round(float(f.x_min), 3),
              "x_max": round(float(f.x_max), 3),
              "y_min": round(float(f.y_min), 3),
              "y_max": round(float(f.y_max), 3),
          },
          "walls": [[round(float(v), 3) for v in w] for w in f.walls],
      }
      if f.deck_slabs:
        f_dict["deck_slabs"] = [
            [round(float(v), 3) for v in s] for s in f.deck_slabs
        ]
      if f.grid_blockers:
        f_dict["grid_blockers"] = [
            [round(float(v), 3) for v in g] for g in f.grid_blockers
        ]
      floors_out.append(f_dict)
    raw["floors"] = floors_out

    raw["connectors"] = [
        {
            "connector_id": str(c.connector_id),
            "name": str(c.name),
            "type": str(c.connector_type),
            "from_floor": int(c.from_floor),
            "to_floor": int(c.to_floor),
            "width_m": round(float(c.width_m), 3),
            "entry_xyz": [round(float(v), 3) for v in c.entry_xyz],
            "start_xyz": [round(float(v), 3) for v in c.start_xyz],
            "end_xyz": [round(float(v), 3) for v in c.end_xyz],
            "exit_xyz": [round(float(v), 3) for v in c.exit_xyz],
            "approach_radius_m": round(float(c.approach_radius_m), 3),
            "climb_speed_mps": round(float(c.climb_speed_mps), 3),
        }
        for c in self.connectors
    ]

    raw["landmarks"] = {
        lid: {
            "name": lm.name,
            "floor_id": int(lm.floor_id),
            "xyz": [round(float(v), 3) for v in lm.xyz],
            "yaw_rad": round(float(lm.yaw_rad), 4),
            "color": [round(float(v), 3) for v in lm.color],
        }
        for lid, lm in self.landmarks.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")

  def save_landmarks_to_yaml(self, yaml_path: str | pathlib.Path) -> None:
    """Persists current landmarks into yaml_path while preserving floors and connectors."""
    path = pathlib.Path(yaml_path)
    raw: dict[str, Any] = {}
    if path.is_file():
      loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
      if isinstance(loaded, dict):
        raw = loaded
    raw["landmarks"] = {
        lid: {
            "name": lm.name,
            "floor_id": int(lm.floor_id),
            "xyz": [round(float(v), 3) for v in lm.xyz],
            "yaw_rad": round(float(lm.yaw_rad), 4),
            "color": [round(float(v), 3) for v in lm.color],
        }
        for lid, lm in self.landmarks.items()
    }
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
