"""Unit tests for multi-floor campus topology and A* route planning."""

from pathlib import Path

from campus_nav.campus_graph import CampusGraph


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "campus_landmarks.yaml"


def test_load_campus_graph():
  graph = CampusGraph.from_yaml(CONFIG_PATH)
  assert set(graph.floors.keys()) == {1, 2}
  assert len(graph.landmarks) == 6
  assert len(graph.connectors) == 1
  assert graph.infer_floor(0.02) == 1
  assert graph.infer_floor(1.06) == 2


def test_same_floor_path_avoids_walls():
  graph = CampusGraph.from_yaml(CONFIG_PATH)
  lobby = graph.landmarks["1f_lobby"]
  cafe = graph.landmarks["1f_cafe"]
  segs = graph.plan_mission(lobby.xyz, 1, "1f_lobby", "1f_cafe")
  assert len(segs) == 1
  assert segs[0].kind == "floor"
  assert segs[0].floor_id == 1
  # Must exit lobby doorway into main corridor (y > -1.75) rather than cutting through partition walls
  assert any(wp[1] > -1.5 for wp in segs[0].waypoints_xyz)


def test_multifloor_mission_ascend_and_descend():
  graph = CampusGraph.from_yaml(CONFIG_PATH)
  lobby = graph.landmarks["1f_lobby"]
  lab = graph.landmarks["2f_robotics_lab"]

  # 1F -> 2F
  up_segs = graph.plan_mission(lobby.xyz, 1, "1f_lobby", "2f_robotics_lab")
  assert [s.kind for s in up_segs] == ["floor", "connector", "floor"]
  assert up_segs[0].floor_id == 1
  assert up_segs[1].waypoints_xyz[0][2] == 0.0
  assert up_segs[1].waypoints_xyz[-1][2] == 1.08
  assert up_segs[2].floor_id == 2

  # 2F -> 1F
  down_segs = graph.plan_mission(lab.xyz, 2, "2f_robotics_lab", "1f_cafe")
  assert [s.kind for s in down_segs] == ["floor", "connector", "floor"]
  assert down_segs[0].floor_id == 2
  assert down_segs[1].waypoints_xyz[0][2] == 1.08
  assert down_segs[1].waypoints_xyz[-1][2] == 0.0
  assert down_segs[2].floor_id == 1


def test_point_a_to_point_b_from_offset_pose():
  graph = CampusGraph.from_yaml(CONFIG_PATH)
  cafe = graph.landmarks["1f_cafe"]
  # Robot currently at Cafe, commanded Point A = 1F Lobby -> Point B = 2F Library
  segs = graph.plan_mission(cafe.xyz, 1, "1f_cafe" if False else "1f_lobby", "2f_library")
  kinds = [s.kind for s in segs]
  assert kinds == ["floor", "floor", "connector", "floor"]
  # First leg ends at 1f_lobby, second reaches ramp entry, third climbs, fourth enters 2f_library
  assert segs[0].waypoints_xyz[-1][:2] == graph.landmarks["1f_lobby"].xyz[:2]
  assert segs[-1].waypoints_xyz[-1][:2] == graph.landmarks["2f_library"].xyz[:2]
