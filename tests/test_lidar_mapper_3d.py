"""Unit tests for LidarMapper3D, disarmed/Z-arrival executive fixes, and 3D dashboard APIs."""

import json
import math
from pathlib import Path
import queue
import urllib.request

import numpy as np

from campus_nav.campus_graph import CampusGraph
from campus_nav.dashboard_server import DashboardServer
from campus_nav.depth_perception import PerceptionSummary
from campus_nav.lidar_mapper_3d import LidarMapper3D
from campus_nav.local_planner import GaitMode
from campus_nav.mission_executive import MissionState, MultiFloorMissionExecutive
from campus_nav.pointcloud_perception import PointCloudObstacleAnalyzer


ROOT = Path(__file__).resolve().parents[1]
REAL_CONFIG = ROOT / "config" / "real_campus_landmarks.yaml"


def _make_corridor_cloud(robot_xyz, y_wall: float = 1.6, z_floor: float = 0.0) -> np.ndarray:
  """Synthesizes side walls + pillar points in world/map frame around robot_xyz."""
  rx, ry, rz = robot_xyz
  pts = []
  xs = np.linspace(rx - 2.0, rx + 3.0, 22)
  zs = np.linspace(z_floor + 0.28, z_floor + 1.05, 6)
  for x in xs:
    for z in zs:
      pts.append([x, y_wall, z])
      pts.append([x, -y_wall, z])
  # Add end wall behind origin so scan has X constraints too
  for y in np.linspace(-y_wall, y_wall, 12):
    for z in zs:
      pts.append([-1.4, y, z])
      pts.append([12.2, y, z])
  return np.array(pts, dtype=np.float32)


def test_3d_voxel_ingestion_save_load_and_bake_multifloor(tmp_path):
  graph = CampusGraph.from_yaml(REAL_CONFIG)
  mapper = LidarMapper3D(voxel_size_m=0.15, nominal_base_height_m=0.31)

  # Walk Floor 1 corridor, climb a ramp from (2.0, 0, 0) -> (8.0, 0, 1.2), walk Floor 2
  path_pts = [
      (0.0, 0.0, 0.31, 0.0),
      (0.5, 0.0, 0.31, 0.5),
      (1.2, 0.0, 0.31, 1.2),
      (2.0, 0.0, 0.31, 2.0),
      (4.0, 0.0, 0.71, 3.0),
      (6.0, 0.0, 1.11, 4.0),
      (8.0, 0.0, 1.51, 5.0),
      (9.0, 0.0, 1.51, 6.0),
      (10.0, 0.0, 1.51, 7.0),
  ]
  mapper.start_recording(path_pts[0][:3], 0.0, reset_if_empty=True)
  for rx, ry, rz, ts in path_pts:
    zf = rz - 0.31
    cloud = _make_corridor_cloud((rx, ry, rz), y_wall=1.6, z_floor=zf)
    mapper.ingest_scan(cloud, (rx, ry, rz), (0.0, 0.0, 0.0), timestamp_s=ts)

  assert mapper.scan_count == len(path_pts)
  assert len(mapper._voxels) > 100

  npz_path = tmp_path / "campus_3d_map.npz"
  ply_path = tmp_path / "campus_3d_map.ply"
  mapper.save_map_files(npz_path, ply_path)
  assert npz_path.is_file()
  assert ply_path.is_file()
  ply_text = ply_path.read_text(encoding="ascii")
  assert "format ascii 1.0" in ply_text and "element vertex" in ply_text

  reloaded = LidarMapper3D(voxel_size_m=0.15, map_path=npz_path)
  assert reloaded.has_saved_map
  assert len(reloaded._voxels) == len(mapper._voxels)

  baked_yaml = tmp_path / "baked_campus.yaml"
  stats = reloaded.bake_into_graph(graph, yaml_path=baked_yaml)
  assert stats["has_multi_floor"] is True
  assert stats["wall_boxes"] > 0
  assert any(c.connector_id == "mapped_ramp_1f_2f" for c in graph.connectors)

  graph_reloaded = CampusGraph.from_yaml(baked_yaml)
  graph_reloaded.upsert_landmark("f2_goal", "Floor 2 Goal", 2, (10.0, 0.0, graph_reloaded.floors[2].z_m), 0.0)
  segs = graph_reloaded.plan_mission((0.0, 0.0, 0.31), 1, "current", "f2_goal")
  assert len(segs) == 3
  assert segs[1].kind == "connector"


def test_3d_icp_relocalize_recovers_shifted_rotated_pose():
  mapper = LidarMapper3D(voxel_size_m=0.10, nominal_base_height_m=0.31)
  # Build a distinctive asymmetric 3D room map
  room_pts = []
  zs = np.linspace(0.15, 1.15, 7)
  for x in np.linspace(-1.0, 5.0, 35):
    for z in zs:
      room_pts.append([x, 2.2, z])
      room_pts.append([x, -1.8, z])
  for y in np.linspace(-1.8, 2.2, 24):
    for z in zs:
      room_pts.append([-1.0, y, z])
      room_pts.append([5.0, y, z])
  # Asymmetric pillar near (3.2, 0.8)
  for a in np.linspace(0.0, 2.0 * math.pi, 14, endpoint=False):
    for z in zs:
      room_pts.append([3.2 + 0.35 * math.cos(a), 0.8 + 0.35 * math.sin(a), z])
  room_arr = np.array(room_pts, dtype=np.float32)

  mapper.start_recording()
  mapper.ingest_scan(room_arr, (1.5, 0.2, 0.31), (0.0, 0.0, 0.0), timestamp_s=1.0)
  mapper.ingest_scan(room_arr, (1.8, 0.3, 0.31), (0.0, 0.0, 0.1), timestamp_s=2.0)
  mapper.stop_recording()

  # True pose in map: (2.1, 0.7, 0.31), yaw = 0.75 rad
  true_x, true_y, true_z, true_yaw = 2.1, 0.7, 0.31, 0.75
  # Simulated rebooted odom pose: (0.4, -0.8, 0.28), odom_yaw = -0.35 rad
  ox, oy, oz, oyaw = 0.4, -0.8, 0.28, -0.35

  # Express room_arr in rebooted odom frame as would come from rt/utlidar/cloud_deskewed
  # p_body = R(-true_yaw) @ (p_map - true_pos)
  # p_odom = odom_pos + R(oyaw) @ p_body
  c_t, s_t = math.cos(true_yaw), math.sin(true_yaw)
  dx_m = room_arr[:, 0] - true_x
  dy_m = room_arr[:, 1] - true_y
  dz_m = room_arr[:, 2] - true_z
  bx = c_t * dx_m + s_t * dy_m
  by = -s_t * dx_m + c_t * dy_m

  c_o, s_o = math.cos(oyaw), math.sin(oyaw)
  scan_odom = np.empty_like(room_arr)
  scan_odom[:, 0] = ox + c_o * bx - s_o * by
  scan_odom[:, 1] = oy + s_o * bx + c_o * by
  scan_odom[:, 2] = oz + dz_m

  ok, inlier_ratio, rmse, msg = mapper.relocalize(
      scan_odom, (ox, oy, oz), (0.0, 0.0, oyaw), landmarks=[(0.0, 0.0, 0.0)]
  )
  assert ok, msg
  assert inlier_ratio >= 0.75
  assert rmse <= 0.15

  est_xyz, est_yaw = mapper.odom_to_map_pose((ox, oy, oz), oyaw)
  assert math.hypot(est_xyz[0] - true_x, est_xyz[1] - true_y) <= 0.15
  yaw_err = abs((est_yaw - true_yaw + math.pi) % (2.0 * math.pi) - math.pi)
  assert yaw_err <= 0.12


def test_disarmed_executive_no_false_replan_and_z_arrival():
  graph = CampusGraph.from_yaml(REAL_CONFIG)
  exec_fsm = MultiFloorMissionExecutive(graph)
  exec_fsm.dispatch((2.9, 1.7, 0.36), "current", "origin_dock")

  perc = PerceptionSummary(
      min_front_clearance_m=1.1,
      sector_angles_rad=(0.0,),
      sector_clearances_m=(1.1,),
      obstacle_points_body_xy=((1.1, 0.0),),
      dropoff_detected=False,
      timestamp_s=0.0,
  )

  # Simulate 4.0s (80 ticks) while DISARMED: must never stall-replan
  for _ in range(80):
    cmd, st = exec_fsm.step((2.9, 1.7, 0.36), -1.2, perc, 0.05, motion_enabled=False)
    assert cmd.vx_mps == 0.0
    assert cmd.gait == GaitMode.STAND
    assert st.state == MissionState.NAVIGATING_FLOOR
    assert st.message != "Replanning around obstacle"

  # Arrival check with realistic Go2 standing height z=0.36 m over z_floor=0.0 m
  _, st_arr = exec_fsm.step((0.05, 0.05, 0.36), 0.0, perc, 0.05, motion_enabled=True)
  assert st_arr.state == MissionState.ARRIVED


def test_pointcloud_floor_ripple_threshold():
  analyzer = PointCloudObstacleAnalyzer(nominal_base_height_m=0.30)
  # Points at h_above_ground = 0.12 m (dz = -0.18 m) should be ignored as floor ripple
  ripple_pts = np.array([[1.2, 0.0, 0.12], [1.8, 0.1, 0.12]], dtype=np.float32)
  perc_clear, _, _ = analyzer.analyze_odom_cloud(ripple_pts, (0.0, 0.0, 0.30), (0.0, 0.0, 0.0))
  assert perc_clear.min_front_clearance_m >= 4.4

  # Real obstacle at h_above_ground = 0.28 m must be detected
  obs_pts = np.array([[1.2, 0.0, 0.28]], dtype=np.float32)
  perc_hit, _, _ = analyzer.analyze_odom_cloud(obs_pts, (0.0, 0.0, 0.30), (0.0, 0.0, 0.0))
  assert perc_hit.min_front_clearance_m <= 1.25

  # Zero-padded (0, 0, 0) PointCloud2 slots from Unitree L1 must be stripped
  class _Field:
    def __init__(self, name: str, offset: int) -> None:
      self.name = name
      self.offset = offset

  raw_pts = np.array(
      [[0.0, 0.0, 0.0], [1.5, -0.4, 0.35], [0.0, 0.0, 0.0], [2.1, 0.8, 0.65]],
      dtype="<f4",
  )

  class _Msg:
    point_step = 12
    fields = (_Field("x", 0), _Field("y", 4), _Field("z", 8))
    data = raw_pts.tobytes()

  parsed = PointCloudObstacleAnalyzer.parse_pointcloud2_xyz(_Msg())
  assert parsed.shape == (2, 3)
  assert np.allclose(parsed, [[1.5, -0.4, 0.35], [2.1, 0.8, 0.65]])


def test_dashboard_3d_map_endpoints_and_auto_arm():
  graph = CampusGraph.from_yaml(REAL_CONFIG)
  cmd_q: queue.SimpleQueue[dict] = queue.SimpleQueue()
  srv = DashboardServer(graph, cmd_q, host="127.0.0.1", port=0)
  mapper = LidarMapper3D()
  mapper.start_recording()
  mapper.ingest_scan(_make_corridor_cloud((0.0, 0.0, 0.31)), (0.0, 0.0, 0.31), (0.0, 0.0, 0.0), 1.0)
  srv.set_ply_provider(mapper.to_ply_bytes)
  srv.update_map3d(mapper.get_viewer_payload())

  port = srv.start()
  try:
    base = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    with opener.open(f"{base}/api/map3d", timeout=3.0) as resp:
      assert resp.status == 200
      m3d = json.loads(resp.read().decode("utf-8"))
      assert m3d["recording"] is True
      assert m3d["voxel_count"] > 0

    with opener.open(f"{base}/api/map3d.ply", timeout=3.0) as resp:
      assert resp.status == 200
      ply_body = resp.read().decode("ascii")
      assert ply_body.startswith("ply\n")

    req = urllib.request.Request(
        f"{base}/api/mission",
        data=json.dumps({
            "start_landmark_id": "current",
            "goal_landmark_id": "origin_dock",
            "auto_arm": True,
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(req, timeout=3.0) as resp:
      assert resp.status == 202

    msg = cmd_q.get(timeout=1.0)
    assert msg == {
        "type": "dispatch",
        "start_landmark_id": "current",
        "goal_landmark_id": "origin_dock",
        "auto_arm": True,
    }
  finally:
    srv.stop()


def test_doorway_corridor_baking_floor_z_snap_and_track_pose():
  graph = CampusGraph.from_yaml(REAL_CONFIG)
  mapper = LidarMapper3D(voxel_size_m=0.10, nominal_base_height_m=0.31)

  # Build two rooms connected by a narrow 0.84 m doorway at x = 2.0 (y in [-0.42, 0.42])
  # Plus dense floor points z=0.0 that previously pulled relocalize Z upward onto walls
  pts = []
  zs = np.linspace(0.25, 1.25, 6)
  for y in np.concatenate([np.linspace(-2.5, -0.42, 12), np.linspace(0.42, 2.5, 12)]):
    for z in zs:
      pts.append([2.0, y, z])
  for x in np.linspace(-0.5, 5.0, 26):
    for z in zs:
      pts.append([x, 2.5, z])
      pts.append([x, -2.5, z])
  for y in np.linspace(-2.5, 2.5, 22):
    for z in zs:
      pts.append([-0.5, y, z])
      pts.append([5.0, y, z])
  # Asymmetric room baffle so ICP has zero symmetry ambiguity
  for a in np.linspace(0.0, 2.0 * math.pi, 14, endpoint=False):
    for z in zs:
      pts.append([3.6 + 0.30 * math.cos(a), 1.2 + 0.30 * math.sin(a), z])
  # Floor points z = 0.0
  for x in np.linspace(-0.3, 4.8, 18):
    for y in np.linspace(-2.3, 2.3, 16):
      pts.append([x, y, 0.0])
  cloud_map = np.array(pts, dtype=np.float32)

  # Walk straight through the narrow doorway from (0.0, 0) -> (4.2, 0)
  walk_xs = [0.0, 0.6, 1.2, 1.8, 2.2, 2.8, 3.5, 4.2]
  mapper.start_recording((0.0, 0.0, 0.31), 0.0, reset_if_empty=True)
  for i, wx in enumerate(walk_xs):
    mapper.ingest_scan(cloud_map, (wx, 0.0, 0.31), (0.0, 0.0, 0.0), timestamp_s=float(i + 1))
  mapper.stop_recording()

  graph.upsert_landmark("room2_goal", "Room 2 Goal", 1, (4.2, 0.0, 0.0), 0.0)
  stats = mapper.bake_into_graph(graph, yaml_path=None)
  assert stats["wall_boxes"] > 0

  # Narrow doorway must remain navigable under real_campus_landmarks inflation (0.32 m)
  segs = graph.plan_mission((0.0, 0.0, 0.31), 1, "origin_dock", "room2_goal")
  assert len(segs) == 1
  assert len(segs[0].waypoints_xyz) >= 4

  # Simulate scan at (3.0, 0.4, 0.31), yaw=0.40 while odom reports (0.2, -0.5, 0.31), yaw=0.0
  true_x, true_y, true_z, true_yaw = 3.0, 0.4, 0.31, 0.40
  ox, oy, oz, oyaw = 0.2, -0.5, 0.31, 0.0
  c_t, s_t = math.cos(true_yaw), math.sin(true_yaw)
  dx_m = cloud_map[:, 0] - true_x
  dy_m = cloud_map[:, 1] - true_y
  dz_m = cloud_map[:, 2] - true_z
  bx = c_t * dx_m + s_t * dy_m
  by = -s_t * dx_m + c_t * dy_m
  scan_odom = np.stack([ox + bx, oy + by, oz + dz_m], axis=1).astype(np.float32)

  ok, ratio, _, msg = mapper.relocalize(scan_odom, (ox, oy, oz), (0.0, 0.0, oyaw))
  assert ok, msg
  assert ratio >= 0.70
  est_xyz, est_yaw = mapper.odom_to_map_pose((ox, oy, oz), oyaw)
  assert abs(est_xyz[2] - 0.31) <= 0.06
  assert math.hypot(est_xyz[0] - true_x, est_xyz[1] - true_y) <= 0.15

  # Now inject 0.15 m + 0.08 rad odom drift (moving both reported odom and odom scan)
  ox_d, oy_d, oyaw_d = ox + 0.15, oy - 0.05, oyaw + 0.08
  c_d, s_d = math.cos(oyaw_d), math.sin(oyaw_d)
  scan_odom_d = np.stack(
      [ox_d + c_d * bx - s_d * by, oy_d + s_d * bx + c_d * by, oz + dz_m], axis=1
  ).astype(np.float32)
  err_before = math.hypot(
      mapper.odom_to_map_pose((ox_d, oy_d, oz), oyaw_d)[0][0] - true_x,
      mapper.odom_to_map_pose((ox_d, oy_d, oz), oyaw_d)[0][1] - true_y,
  )
  tracked = mapper.track_pose(scan_odom_d, (ox_d, oy_d, oz), (0.0, 0.0, oyaw_d), timestamp_s=10.0)
  assert tracked is True
  est_after, _ = mapper.odom_to_map_pose((ox_d, oy_d, oz), oyaw_d)
  err_after = math.hypot(est_after[0] - true_x, est_after[1] - true_y)
  assert err_after < err_before


def test_stationary_zero_slide_calibrate_snap_and_pose_anchor(tmp_path):
  npz_path = tmp_path / "campus_3d_map.npz"
  mapper = LidarMapper3D(voxel_size_m=0.10, nominal_base_height_m=0.31, map_path=npz_path)

  # Parallel straight hallway (featureless along X -> high tangential ambiguity for naive ICP)
  # Use 1.54 / -1.54 so 0.10 m voxelization produces symmetric +1.55 / -1.55 wall centers.
  hall_pts = []
  zs = np.linspace(0.25, 1.20, 6)
  for x in np.linspace(-4.0, 8.0, 65):
    for z in zs:
      hall_pts.append([x, 1.54, z])
      hall_pts.append([x, -1.54, z])
  hall_arr = np.array(hall_pts, dtype=np.float32)

  mapper.start_recording((0.0, 0.0, 0.31), 0.0, reset_if_empty=True)
  for k, wx in enumerate([0.0, 1.0, 2.0, 3.0]):
    mapper.ingest_scan(hall_arr, (wx, 0.0, 0.31), (0.0, 0.0, 0.0), timestamp_s=float(k + 1))
  mapper.stop_recording()
  mapper.relocalized = True

  # 1. Zero-slide guard: calling track_pose 20 times in a featureless hallway must cause 0.000 m drift
  pose0, yaw0 = mapper.odom_to_map_pose((1.5, 0.0, 0.31), 0.0)
  for step_i in range(20):
    updated = mapper.track_pose(
        hall_arr, (1.5, 0.0, 0.31), (0.0, 0.0, 0.0), timestamp_s=10.0 + step_i * 1.0
    )
    assert updated is False
  pose1, yaw1 = mapper.odom_to_map_pose((1.5, 0.0, 0.31), 0.0)
  assert math.hypot(pose1[0] - pose0[0], pose1[1] - pose0[1]) == 0.0
  assert abs(yaw1 - yaw0) == 0.0

  # 2. calibrate_at_pose snaps rough placement (+/-0.25 m, +/-10 deg) onto true walls + saves anchor
  corner_pts = _make_corridor_cloud((0.0, 0.0, 0.31), y_wall=1.6, z_floor=0.0)
  m2 = LidarMapper3D(voxel_size_m=0.10, nominal_base_height_m=0.31, map_path=npz_path)
  m2.start_recording((0.0, 0.0, 0.31), 0.0, reset_if_empty=True)
  m2.ingest_scan(corner_pts, (0.0, 0.0, 0.31), (0.0, 0.0, 0.0), timestamp_s=1.0)
  m2.ingest_scan(corner_pts, (0.4, 0.0, 0.31), (0.0, 0.0, 0.0), timestamp_s=2.0)
  m2.stop_recording()
  m2.save_map_files()

  # True pose is (0.25, -0.20, 0.31), yaw = 0.16 rad; operator claims roughly (0.0, 0.0, 0.0), yaw = 0.0
  true_x, true_y, true_yaw = 0.25, -0.20, 0.16
  ox, oy, oz, oyaw = 2.0, 1.0, 0.31, -0.5
  c_t, s_t = math.cos(true_yaw), math.sin(true_yaw)
  bx = c_t * (corner_pts[:, 0] - true_x) + s_t * (corner_pts[:, 1] - true_y)
  by = -s_t * (corner_pts[:, 0] - true_x) + c_t * (corner_pts[:, 1] - true_y)
  c_o, s_o = math.cos(oyaw), math.sin(oyaw)
  scan_odom = np.stack(
      [ox + c_o * bx - s_o * by, oy + s_o * bx + c_o * by, oz + (corner_pts[:, 2] - 0.31)],
      axis=1,
  ).astype(np.float32)

  cmsg = m2.calibrate_at_pose(scan_odom, (ox, oy, oz), (0.0, 0.0, oyaw), (0.0, 0.0, 0.0), 0.0)
  assert "snapped to walls" in cmsg
  est_xyz, est_yaw = m2.odom_to_map_pose((ox, oy, oz), oyaw)
  assert math.hypot(est_xyz[0] - true_x, est_xyz[1] - true_y) <= 0.12
  assert abs((est_yaw - true_yaw + math.pi) % (2.0 * math.pi) - math.pi) <= 0.08

  # 3. pose_anchor.json persists t_map_odom across fresh LidarMapper3D loads on same boot
  m3 = LidarMapper3D(voxel_size_m=0.10, nominal_base_height_m=0.31, map_path=npz_path)
  assert m3.has_saved_map is True
  assert m3.relocalized is True
  assert np.allclose(m3.t_map_odom, m2.t_map_odom, atol=1e-4)


def test_cold_boot_sparse_fragment_rejected_and_prone_base_height():
  mapper = LidarMapper3D(voxel_size_m=0.10, nominal_base_height_m=0.31)
  pts = []
  zs = np.linspace(0.25, 1.35, 12)
  for x in np.linspace(-1.5, 8.5, 101):
    for z in zs:
      pts.append([x, 1.6, z])
      pts.append([x, -1.6, z])
  for y in np.linspace(-1.6, 1.6, 33):
    for z in zs:
      pts.append([-1.5, y, z])
      pts.append([8.5, y, z])
  wall_map = np.array(pts, dtype=np.float32)

  mapper.start_recording((0.0, 0.0, 0.31), 0.0, reset_if_empty=True)
  mapper.ingest_scan(wall_map, (0.0, 0.0, 0.31), (0.0, 0.0, 0.0), timestamp_s=1.0)
  mapper.ingest_scan(wall_map, (0.5, 0.0, 0.31), (0.0, 0.0, 0.0), timestamp_s=2.0)
  mapper.stop_recording()
  assert len(mapper._voxels) >= 2200

  # 1. Tiny 25-point cold-boot fragment must be rejected rather than locking on garbage
  frag = wall_map[:25].copy()
  frag[:, 2] = frag[:, 2] - 0.31 + 0.09
  ok_frag, _, _, msg_frag = mapper.relocalize(
      frag, (0.0, 0.0, 0.09), (0.0, 0.0, 0.0), base_height_m=0.09
  )
  assert ok_frag is False
  assert "Too few live LiDAR wall points" in msg_frag

  # 2. Lying prone (base_height_m=0.09) with floor points at z=0.0: walls match, tz ~ 0.0
  true_x, true_y, true_yaw = 1.0, -0.2, 0.35
  c_t, s_t = math.cos(true_yaw), math.sin(true_yaw)
  floor_pts = np.array(
      [[x, y, 0.0] for x in np.linspace(-0.5, 6.0, 18) for y in np.linspace(-1.3, 1.3, 10)],
      dtype=np.float32,
  )
  full_map = np.vstack([wall_map, floor_pts])
  dx = full_map[:, 0] - true_x
  dy = full_map[:, 1] - true_y
  prone_scan = np.stack(
      [c_t * dx + s_t * dy, -s_t * dx + c_t * dy, full_map[:, 2]], axis=1
  ).astype(np.float32)

  ok, ratio, _, msg = mapper.relocalize(
      prone_scan, (0.0, 0.0, 0.09), (0.0, 0.0, 0.0), base_height_m=0.09
  )
  assert ok is True, msg
  assert ratio >= 0.80
  assert abs(mapper.t_map_odom[2]) <= 0.05
  # Standing up later to oz=0.31 yields map_z ~ 0.31 (no +0.22 m offset)
  stood_xyz, stood_yaw = mapper.odom_to_map_pose((0.0, 0.0, 0.31), 0.0)
  assert abs(stood_xyz[2] - 0.31) <= 0.05
  assert math.hypot(stood_xyz[0] - true_x, stood_xyz[1] - true_y) <= 0.12
  assert abs((stood_yaw - true_yaw + math.pi) % (2.0 * math.pi) - math.pi) <= 0.08

  # 3. evaluate_current_match scores >= 0.80 without mutating t_map_odom
  t_before = mapper.t_map_odom
  score = mapper.evaluate_current_match(
      prone_scan, (0.0, 0.0, 0.09), (0.0, 0.0, 0.0), base_height_m=0.09
  )
  assert score >= 0.80
  assert mapper.t_map_odom == t_before


def test_cyclonedds_wedged_subscriber_drain_and_invalid_sample_guard():
  from types import SimpleNamespace
  from go2_robot_nav import Go2RobotRunner, LiveSensorBuffer

  buf = LiveSensorBuffer()
  invalid = object()
  broken = SimpleNamespace(position=None, imu_state=SimpleNamespace(rpy=None))
  buf.on_sport_state(None)
  buf.on_sport_state(invalid)
  buf.on_sport_state(broken)
  buf.on_cloud(None)
  buf.on_cloud(invalid)
  assert buf.state_stamp == 0.0
  assert buf.cloud_stamp == 0.0

  class FakeSub:
    def __init__(self, samples):
      self._samples = list(samples)

    def Read(self):
      if not self._samples:
        return None
      return self._samples.pop(0)

  fields = (
      SimpleNamespace(name="x", offset=0),
      SimpleNamespace(name="y", offset=4),
      SimpleNamespace(name="z", offset=8),
  )
  c_old = SimpleNamespace(
      point_step=12,
      fields=fields,
      data=np.array([[1.0, 0.0, 0.3]], dtype=np.float32).tobytes(),
  )
  c_new = SimpleNamespace(
      point_step=12,
      fields=fields,
      data=np.array([[2.5, -0.4, 0.5]], dtype=np.float32).tobytes(),
  )
  cloud_sub = FakeSub([c_old, c_new, invalid])
  assert Go2RobotRunner._drain_subscriber(cloud_sub, buf.on_cloud, "point_step") is True
  assert cloud_sub.Read() is None
  assert buf.cloud_stamp > 0.0
  assert np.allclose(buf.cloud_pts, np.array([[2.5, -0.4, 0.5]], dtype=np.float32))

  s_old = SimpleNamespace(
      position=(0.1, 0.2, 0.31),
      imu_state=SimpleNamespace(rpy=(0.0, 0.0, 0.1)),
      body_height=0.31,
      mode=0,
  )
  s_new = SimpleNamespace(
      position=(1.2, -0.3, 0.33),
      imu_state=SimpleNamespace(rpy=(0.0, 0.0, 0.45)),
      body_height=0.33,
      mode=1,
  )
  state_sub = FakeSub([invalid, s_old, s_new])
  assert Go2RobotRunner._drain_subscriber(state_sub, buf.on_sport_state, "position") is True
  assert state_sub.Read() is None
  assert buf.state_stamp > 0.0
  assert buf.robot_xyz == (1.2, -0.3, 0.33)
  assert buf.robot_rpy == (0.0, 0.0, 0.45)
  assert Go2RobotRunner._drain_subscriber(state_sub, buf.on_sport_state, "position") is False



