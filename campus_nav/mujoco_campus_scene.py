"""Procedural MuJoCo MjSpec builder for the 2-floor indoor campus + Go2 Edu."""

from __future__ import annotations

import math
import pathlib
import mujoco
import numpy as np
from robot_descriptions import go2_mj_description

from campus_nav.campus_graph import CampusGraph


MAX_PATH_MARKERS = 20


def build_campus_spec(
    graph: CampusGraph,
    *,
    obstacle_count: int = 2,
    obstacle_seed: int = 0,
    spawn_landmark_id: str = "1f_lobby",
    go2_prefix: str = "go2_",
) -> mujoco.MjSpec:
  """Builds the 2-floor indoor campus building with Unitree Go2 + D435i."""
  spec = mujoco.MjSpec()
  spec.modelname = "go2_campus_multifloor"
  spec.option.timestep = 0.002
  spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
  spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  spec.option.impratio = 100.0

  spec.visual.headlight.diffuse = [0.65, 0.65, 0.65]
  spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
  spec.visual.headlight.specular = [0.1, 0.1, 0.1]
  spec.visual.global_.azimuth = 128
  spec.visual.global_.elevation = -28
  spec.visual.map.zfar = 60.0

  spec.add_texture(
      type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
      rgb1=[0.22, 0.32, 0.45],
      rgb2=[0.06, 0.08, 0.12],
      width=512,
      height=2048,
  )
  spec.add_texture(
      name="campus_tile",
      type=mujoco.mjtTexture.mjTEXTURE_2D,
      builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
      mark=mujoco.mjtMark.mjMARK_EDGE,
      rgb1=[0.84, 0.85, 0.87],
      rgb2=[0.77, 0.79, 0.82],
      markrgb=[0.62, 0.65, 0.70],
      width=300,
      height=300,
  )
  tile_mat = spec.add_material(
      name="campus_tile_mat",
      texrepeat=[10, 10],
      texuniform=True,
      reflectance=0.08,
  )
  tile_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "campus_tile"

  spec.add_material(name="wall_mat", rgba=[0.90, 0.91, 0.93, 1.0])
  spec.add_material(name="glass_rail_mat", rgba=[0.35, 0.68, 0.88, 0.32])
  spec.add_material(name="ramp_mat", rgba=[0.30, 0.36, 0.44, 1.0])
  spec.add_material(name="obstacle_mat", rgba=[0.95, 0.46, 0.14, 1.0])

  world = spec.worldbody
  world.add_light(
      pos=[0.0, 1.0, 9.0],
      dir=[0.0, 0.0, -1.0],
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
      diffuse=[0.75, 0.75, 0.75],
  )
  world.add_light(
      pos=[-4.0, -2.0, 6.0],
      dir=[0.3, 0.2, -1.0],
      type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
      diffuse=[0.35, 0.35, 0.40],
  )

  # Group 0 holds all campus environment & obstacle geometry (hit by D435i raycast).
  # Floor 1 ground plane (z = 0)
  world.add_geom(
      name="floor1_ground",
      type=mujoco.mjtGeom.mjGEOM_PLANE,
      size=[0, 0, 0.1],
      material="campus_tile_mat",
      friction=[0.95, 0.01, 0.005],
      group=0,
  )

  # Build floors, deck slabs, and partition walls from shared YAML topology
  for fid, floor in sorted(graph.floors.items()):
    if floor.deck_slabs:
      slab_half_t = 0.04
      for idx, (cx, cy, hx, hy) in enumerate(floor.deck_slabs):
        world.add_geom(
            name=f"floor{fid}_slab_{idx}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[cx, cy, floor.z_m - slab_half_t],
            size=[hx, hy, slab_half_t],
            material="campus_tile_mat",
            friction=[0.95, 0.01, 0.005],
            group=0,
        )

    for w_idx, (cx, cy, hx, hy, height) in enumerate(floor.walls):
      mat = "glass_rail_mat" if height <= 0.70 else "wall_mat"
      world.add_geom(
          name=f"floor{fid}_wall_{w_idx}",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[cx, cy, floor.z_m + height * 0.5],
          size=[hx, hy, height * 0.5],
          material=mat,
          group=0,
      )

  # Build inter-floor connectors (ramp deck + flush top landing + safety curbs)
  for conn in graph.connectors:
    dx = conn.end_xyz[0] - conn.start_xyz[0]
    dy = conn.end_xyz[1] - conn.start_xyz[1]
    dz = conn.end_xyz[2] - conn.start_xyz[2]
    horiz_len = math.hypot(dx, dy)
    slope_len = math.hypot(horiz_len, dz)
    yaw_rad = math.atan2(dy, dx)
    pitch_rad = math.atan2(dz, horiz_len)
    half_t = 0.04
    half_w = conn.width_m * 0.5

    # Local Z normal points [-sin(pitch)*cos(yaw), -sin(pitch)*sin(yaw), cos(pitch)]?
    # Note euler='zyx' with [yaw, -pitch, 0] pitches local +X upward by +pitch_rad.
    mid_x = 0.5 * (conn.start_xyz[0] + conn.end_xyz[0])
    mid_y = 0.5 * (conn.start_xyz[1] + conn.end_xyz[1])
    mid_z = 0.5 * (conn.start_xyz[2] + conn.end_xyz[2])
    # Shift center along local -Z by half_t so top face lies exactly on start_xyz -> end_xyz
    nz = math.cos(pitch_rad)
    nx = -math.sin(pitch_rad) * math.cos(yaw_rad)
    ny = -math.sin(pitch_rad) * math.sin(yaw_rad)
    # Wait: local +Z after yaw(psi) then pitch(-theta) around Y tilts toward -X_local!
    # Check: R_y(-theta) @ [0,0,1] = [-sin(theta), 0, cos(theta)]. Yes!
    center_pos = [
        mid_x - half_t * nx,
        mid_y - half_t * ny,
        mid_z - half_t * nz,
    ]
    cy, sy = math.cos(0.5 * yaw_rad), math.sin(0.5 * yaw_rad)
    cp, sp = math.cos(-0.5 * pitch_rad), math.sin(-0.5 * pitch_rad)
    # qz(yaw) * qy(-pitch) tilts local +X upward by +pitch_rad along ramp yaw
    ramp_quat = [cy * cp, -sy * sp, cy * sp, sy * cp]
    ramp_body = world.add_body(
        name=f"{conn.connector_id}_body",
        pos=center_pos,
        quat=ramp_quat,
    )

    ramp_body.add_geom(
        name=f"{conn.connector_id}_deck",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[slope_len * 0.5, half_w, half_t],
        material="ramp_mat",
        friction=[1.15, 0.015, 0.005],
        group=0,
    )
    # Low side safety curbs along the ramp edges
    for side_tag, side_y in (("L", half_w + 0.04), ("R", -(half_w + 0.04))):
      ramp_body.add_geom(
          name=f"{conn.connector_id}_curb_{side_tag}",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          pos=[0.0, side_y, half_t + 0.14],
          size=[slope_len * 0.5, 0.04, 0.14],
          material="glass_rail_mat",
          group=0,
      )

    # Flush horizontal bridge cap at top of ramp connecting seamlessly to Floor 2 landing
    cap_len = 0.42
    cap_body = world.add_body(
        name=f"{conn.connector_id}_top_cap",
        pos=[
            conn.end_xyz[0] + 0.5 * cap_len * math.cos(yaw_rad),
            conn.end_xyz[1] + 0.5 * cap_len * math.sin(yaw_rad),
            conn.end_xyz[2] - half_t,
        ],
        quat=[cy, 0.0, 0.0, sy],
    )
    cap_body.add_geom(
        name=f"{conn.connector_id}_top_cap_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.5 * cap_len, half_w, half_t],
        material="ramp_mat",
        friction=[1.1, 0.015, 0.005],
        group=0,
    )

  # Visual floor landmark discs (non-colliding so feet step smoothly)
  for lid, lm in graph.landmarks.items():
    world.add_geom(
        name=f"landmark_pad_{lid}",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[lm.xyz[0], lm.xyz[1], lm.xyz[2] + 0.004],
        size=[0.36, 0.004],
        rgba=[lm.color[0], lm.color[1], lm.color[2], 0.85],
        contype=0,
        conaffinity=0,
        group=2,
    )

  # Spawn movable corridor obstacles for D435i perception & local avoidance
  rng = np.random.default_rng(obstacle_seed)
  candidate_spots = [
      (-2.4, -0.50, 0.0),
      (1.8, -0.45, 0.0),
      (1.8, 5.15, 1.08),
      (-1.4, 5.10, 1.08),
      (-0.3, -0.55, 0.0),
      (3.1, -0.40, 0.0),
  ]
  if obstacle_count > 0:
    idxs = rng.permutation(len(candidate_spots))[: min(obstacle_count, len(candidate_spots))]
    for obs_i, spot_idx in enumerate(idxs):
      ox, oy, oz = candidate_spots[int(spot_idx)]
      ox += float(rng.uniform(-0.22, 0.22))
      oy += float(rng.uniform(-0.10, 0.10))
      half_h = 0.20
      obs_body = world.add_body(
          name=f"corridor_obstacle_{obs_i}",
          pos=[ox, oy, oz + half_h + 0.002],
      )
      obs_body.add_geom(
          name=f"corridor_obstacle_{obs_i}_geom",
          type=mujoco.mjtGeom.mjGEOM_BOX,
          size=[0.18, 0.18, half_h],
          material="obstacle_mat",
          group=0,
      )

  # Non-colliding mocap route & beacon markers (visible natively in WebViewer)
  beacon_specs = (
      ("start_beacon", [0.15, 0.65, 1.0, 0.85], 0.09),
      ("goal_beacon", [0.98, 0.25, 0.30, 0.90], 0.10),
      ("carrot_beacon", [0.20, 0.95, 0.50, 0.95], 0.07),
  )
  for b_name, rgba, rad in beacon_specs:
    mb = world.add_body(name=b_name, pos=[0.0, 0.0, -5.0], mocap=True)
    mb.add_geom(
        name=f"{b_name}_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[rad],
        rgba=rgba,
        contype=0,
        conaffinity=0,
        group=2,
    )

  for i in range(MAX_PATH_MARKERS):
    mb = world.add_body(name=f"path_wp_{i:02d}", pos=[0.0, 0.0, -5.0], mocap=True)
    mb.add_geom(
        name=f"path_wp_{i:02d}_geom",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.045],
        rgba=[0.20, 0.82, 0.98, 0.88],
        contype=0,
        conaffinity=0,
        group=2,
    )

  # Load official Unitree Go2 from MuJoCo Menagerie and attach RealSense D435i
  go2_xml = pathlib.Path(go2_mj_description.PACKAGE_PATH) / "go2.xml"
  go2_spec = mujoco.MjSpec.from_file(str(go2_xml))
  go2_base = go2_spec.worldbody.first_body()
  go2_base.pos = [0.0, 0.0, 0.0]
  # Name the freejoint so controllers can access it cleanly by name
  for jnt in go2_base.joints:
    if jnt.type == mujoco.mjtJoint.mjJNT_FREE:
      jnt.name = "root_free"
      break

  # Attach Intel RealSense D435i module + optical site onto Go2 nose
  d435i = go2_base.add_body(name="d435i_mount", pos=[0.31, 0.0, 0.07])
  d435i.add_geom(
      name="d435i_housing",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=[0.012, 0.045, 0.014],
      rgba=[0.18, 0.20, 0.24, 1.0],
      contype=0,
      conaffinity=0,
      mass=0.072,
      group=2,
  )
  # Optical site pitched 12 deg nose-down around +Y_body (+X=right, +Y=down, +Z=forward)
  # Wait: optical Z forward = [cos(a), 0, -sin(a)], optical X right = [0, -1, 0],
  # optical Y down = [-sin(a), 0, -cos(a)].
  alpha = 0.21
  ca, sa = math.cos(alpha), math.sin(alpha)
  # Site xyaxes = [X_axis(3), Y_axis(3)]:
  d435i.add_site(
      name="d435i_optical",
      pos=[0.015, 0.0, 0.0],
      xyaxes=[0.0, -1.0, 0.0, -sa, 0.0, -ca],
      size=[0.008],
      group=4,
  )
  # Also add a MuJoCo camera matching D435i forward view for Studio inspection
  d435i.add_camera(
      name="d435i_fpv",
      pos=[0.015, 0.0, 0.01],
      xyaxes=[0.0, -1.0, 0.0, sa, 0.0, ca],
      fovy=58.0,
  )

  spawn_lm = graph.landmarks[spawn_landmark_id]
  syaw = spawn_lm.yaw_rad
  mount_frame = world.add_frame(
      name="go2_spawn_frame",
      pos=[spawn_lm.xyz[0], spawn_lm.xyz[1], spawn_lm.xyz[2] + 0.285],
      quat=[math.cos(0.5 * syaw), 0.0, 0.0, math.sin(0.5 * syaw)],
  )
  spec.attach(go2_spec, frame=mount_frame, prefix=go2_prefix)
  return spec


def place_go2_at_landmark(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    graph: CampusGraph,
    landmark_id: str,
    prefix: str = "go2_",
) -> None:
  """Resets Go2 root freejoint and leg joints cleanly at a named landmark."""
  lm = graph.landmarks[landmark_id]
  cy = math.cos(0.5 * lm.yaw_rad)
  sy = math.sin(0.5 * lm.yaw_rad)
  root = data.joint(f"{prefix}root_free")
  root.qpos[:] = [lm.xyz[0], lm.xyz[1], lm.xyz[2] + 0.285, cy, 0.0, 0.0, sy]
  root.qvel[:] = 0.0
  for leg in ("FL", "FR", "RL", "RR"):
    for part, q_ref in zip(("hip", "thigh", "calf"), (0.0, 0.90, -1.80)):
      data.joint(f"{prefix}{leg}_{part}_joint").qpos[0] = q_ref
      data.joint(f"{prefix}{leg}_{part}_joint").qvel[0] = 0.0
      data.actuator(f"{prefix}{leg}_{part}").ctrl[0] = 0.0
  data.body(f"{prefix}base").xfrc_applied[:] = 0.0
  mujoco.mj_forward(model, data)


class D435iRayCamera:
  """Fast CPU metric depth sensor using MuJoCo mj_multiRay on group 0 geometry."""

  def __init__(
      self,
      width: int = 32,
      height: int = 24,
      fov_y_deg: float = 58.0,
      max_range_m: float = 4.5,
  ) -> None:
    self.width = int(width)
    self.height = int(height)
    self.max_range_m = float(max_range_m)

    self.cy = (height - 1) * 0.5
    self.cx = (width - 1) * 0.5
    self.fy = (height * 0.5) / math.tan(0.5 * math.radians(fov_y_deg))
    self.fx = self.fy

    u_grid, v_grid = np.meshgrid(np.arange(width), np.arange(height))
    x_norm = (u_grid - self.cx) / self.fx
    y_norm = (v_grid - self.cy) / self.fy
    rays_opt = np.stack([x_norm, y_norm, np.ones_like(x_norm)], axis=-1).reshape(
        -1, 3
    )
    norms = np.linalg.norm(rays_opt, axis=1, keepdims=True)
    self._unit_rays_opt = np.ascontiguousarray(rays_opt / norms, dtype=np.float64)
    self._cos_z = np.ascontiguousarray((1.0 / norms).reshape(height, width), dtype=np.float32)

    n_rays = width * height
    self._geomid = np.empty(n_rays, dtype=np.int32)
    self._dist = np.empty(n_rays, dtype=np.float64)
    # Hit ONLY geomgroup 0 (campus floors, walls, ramp, obstacles) -> zero self-hits
    self._geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    self.last_points_world = np.empty((0, 3), dtype=np.float32)

  def capture_depth(
      self, model: mujoco.MjModel, data: mujoco.MjData, prefix: str = "go2_"
  ) -> np.ndarray:
    site = data.site(f"{prefix}d435i_optical")
    pnt = np.ascontiguousarray(site.xpos, dtype=np.float64)
    r_ws = site.xmat.reshape(3, 3)
    # site.xmat maps site local -> world; verify site Z_optical points forward
    rays_world = np.ascontiguousarray(self._unit_rays_opt @ r_ws.T, dtype=np.float64)

    mujoco.mj_multiRay(
        model,
        data,
        pnt,
        rays_world.reshape(-1),
        self._geomgroup,
        True,
        -1,
        self._geomid,
        self._dist,
        None,
        self.width * self.height,
        self.max_range_m,
    )
    hit_mask = (
        (self._geomid >= 0)
        & (self._dist > 0.0)
        & (self._dist < self.max_range_m - 1e-3)
    )
    if np.any(hit_mask):
      self.last_points_world = (
          pnt + rays_world[hit_mask] * self._dist[hit_mask, None]
      ).astype(np.float32)
    else:
      self.last_points_world = np.empty((0, 3), dtype=np.float32)

    raw = self._dist.reshape(self.height, self.width).astype(np.float32)
    z_depth = raw * self._cos_z
    valid = (
        (self._geomid.reshape(self.height, self.width) >= 0)
        & (raw > 0.0)
        & (z_depth <= self.max_range_m)
    )
    depth_m = np.where(valid, z_depth, self.max_range_m).astype(np.float32)
    return depth_m
