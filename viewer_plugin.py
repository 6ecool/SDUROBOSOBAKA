"""Viewer-side Dear ImGui Studio plugin for Go2 Campus Navigation."""

from __future__ import annotations

import os
import pathlib
import sys

_WORKSPACE_DIR = pathlib.Path(os.path.abspath(__file__)).parent
if str(_WORKSPACE_DIR) not in sys.path:
  sys.path.insert(0, str(_WORKSPACE_DIR))

import messages as user_messages  # noqa: E402
from mujoco.studio import messages  # noqa: E402
from mujoco.studio import plugin  # noqa: E402
from mujoco.studio.app import plugins as app_plugins  # noqa: E402
import yaml  # noqa: E402

imgui = app_plugins.imgui
LANDMARKS_YAML = _WORKSPACE_DIR / "config" / "campus_landmarks.yaml"


def _load_landmark_options() -> tuple[tuple[str, str], ...]:
  raw = yaml.safe_load(LANDMARKS_YAML.read_text(encoding="utf-8"))
  return tuple(
      (str(lid), str(info["name"])) for lid, info in raw["landmarks"].items()
  )


class ViewerPlugin(plugin.ViewerPlugin):
  """Go2 Campus Navigator Dear ImGui panel."""

  window_open: bool = True
  start_idx: int = 0  # 0 => "Current Location"
  goal_idx: int = 3   # Defaults to 2f_robotics_lab
  spawn_idx: int = 0
  obstacle_count: int = 2
  obstacle_seed: int = 0
  max_walk_speed_mps: float = 0.65
  telemetry: user_messages.NavTelemetry = user_messages.NavTelemetry()
  landmarks: tuple[tuple[str, str], ...] = _load_landmark_options()

  @messages.handler
  def on_telemetry(self, snapshot: user_messages.NavTelemetry) -> None:
    self.telemetry = snapshot

  @messages.handler
  def on_hot_reload(self, event: messages.HotReloadEvent) -> None:
    if self in event.plugins:
      self.landmarks = _load_landmark_options()

  def _send_config(self, *, rebuild_scene: bool = False) -> None:
    spawn_id = (
        self.landmarks[self.spawn_idx][0]
        if 0 <= self.spawn_idx < len(self.landmarks)
        else "1f_lobby"
    )
    self.viewer.send_to_sim(
        user_messages.NavConfig(
            obstacle_count=self.obstacle_count,
            obstacle_seed=self.obstacle_seed,
            spawn_landmark_id=spawn_id,
            max_walk_speed_mps=self.max_walk_speed_mps,
            rebuild_scene=rebuild_scene,
        )
    )

  def _build_combo(
      self, label: str, items: list[tuple[str, str]], current_idx: int
  ) -> tuple[bool, int]:
    idx = max(0, min(current_idx, len(items) - 1)) if items else 0
    preview = items[idx][1] if items else "--"
    changed = False
    if imgui.BeginCombo(label, preview):
      try:
        for i, (_, title) in enumerate(items):
          if imgui.Selectable(f"{title}##{label}_{i}", i == idx):
            idx = i
            changed = True
      finally:
        imgui.EndCombo()
    return changed, idx

  @messages.handler
  def on_build_gui(self, event: messages.BuildGuiEvent) -> None:
    del event
    if not self.window_open:
      return
    expanded, self.window_open = imgui.Begin(
        "Go2 Campus Navigator###Go2CampusNavWindow", self.window_open
    )
    try:
      if not expanded:
        return

      lm_list = list(self.landmarks)
      point_a_options = [("current", "Current Robot Location"), *lm_list]

      _, self.start_idx = self._build_combo(
          "Point A (Start)", point_a_options, self.start_idx
      )
      _, self.goal_idx = self._build_combo(
          "Point B (Goal)", lm_list, self.goal_idx
      )

      if imgui.Button("Dispatch Point A -> Point B###DispatchBtn"):
        start_id = point_a_options[self.start_idx][0]
        goal_id = lm_list[self.goal_idx][0] if lm_list else "2f_robotics_lab"
        self.viewer.send_to_sim(
            user_messages.DispatchMissionEvent(
                start_landmark_id=start_id, goal_landmark_id=goal_id
            )
        )

      t = self.telemetry
      is_paused = t.mission_state == "PAUSED"
      pause_lbl = "Resume###PauseResumeBtn" if is_paused else "Pause###PauseResumeBtn"
      if imgui.Button(pause_lbl):
        self.viewer.send_to_sim(
            user_messages.NavControlEvent(
                action="resume" if is_paused else "pause"
            )
        )
      imgui.SameLine()
      if imgui.Button("E-STOP###EstopBtn"):
        self.viewer.send_to_sim(user_messages.NavControlEvent(action="estop"))
      imgui.SameLine()
      if imgui.Button("Clear E-Stop###ClearEstopBtn"):
        self.viewer.send_to_sim(
            user_messages.NavControlEvent(action="clear_estop")
        )
      imgui.SameLine()
      if imgui.Button("Reset Pose###ResetPoseBtn"):
        self.viewer.send_to_sim(user_messages.NavControlEvent(action="reset"))

      imgui.TextUnformatted(f"Status: {t.message}")
      imgui.Separator()

      if imgui.BeginTable("Go2TelemetryTable", 2):
        try:
          rows = (
              ("Floor", f"{t.current_floor_id}F"),
              ("FSM State", t.mission_state),
              ("Gait", t.gait),
              ("Pose XYZ", f"({t.robot_x:.2f}, {t.robot_y:.2f}, {t.robot_z:.2f}) m"),
              ("Cmd Vel", f"vx={t.vx_mps:.2f} m/s, w={t.vyaw_rps:.2f} r/s"),
              ("Clearance", f"{t.min_front_clearance_m:.2f} m (drop={t.dropoff_detected})"),
              ("Remaining", f"{t.distance_remaining_m:.2f} m"),
              ("Web UI", f"http://127.0.0.1:{t.dashboard_port}"),
          )
          for k, v in rows:
            imgui.TableNextRow()
            imgui.TableNextColumn()
            imgui.TextUnformatted(k)
            imgui.TableNextColumn()
            imgui.TextUnformatted(v)
        finally:
          imgui.EndTable()

      imgui.Separator()
      spd_changed, self.max_walk_speed_mps = imgui.SliderFloat(
          "Max Walk Speed (m/s)", self.max_walk_speed_mps, 0.25, 0.85
      )
      obs_changed, self.obstacle_count = imgui.SliderInt(
          "Corridor Obstacles", self.obstacle_count, 0, 6
      )
      seed_changed, raw_seed = imgui.InputInt("Obstacle Seed", self.obstacle_seed)
      if seed_changed:
        self.obstacle_seed = max(0, raw_seed)
      spawn_changed, self.spawn_idx = self._build_combo(
          "Spawn Landmark", lm_list, self.spawn_idx
      )

      if spd_changed or obs_changed or seed_changed or spawn_changed:
        self._send_config(
            rebuild_scene=(obs_changed or seed_changed or spawn_changed)
        )

      imgui.Separator()
      if imgui.Button("Bake to scene.xml###BakeBtn"):
        self.viewer.send_to_sim(user_messages.BakeEvent())
      imgui.SetItemTooltip(
          "Exports the current procedural campus scene to scene.xml in the workspace."
      )
    finally:
      imgui.End()
