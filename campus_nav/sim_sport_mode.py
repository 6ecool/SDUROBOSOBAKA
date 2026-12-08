"""12-DOF Go2 analytical leg IK trot + SportMode balance/velocity controller."""

from __future__ import annotations

import math
import mujoco
import numpy as np

from campus_nav.local_planner import GaitMode


_LEG_PARAMS = (
    ("FL", +1.0, +1.0, 0.0),
    ("FR", -1.0, +1.0, math.pi),
    ("RL", +1.0, -1.0, math.pi),
    ("RR", -1.0, -1.0, 0.0),
)
_L_HIP = 0.0955
_L_THIGH = 0.213
_L_CALF = 0.213
_STAND_ANGLES = (0.0, 0.90, -1.80)


def solve_leg_ik(
    px: float,
    py: float,
    pz: float,
    side_sign: float,
) -> tuple[float, float, float]:
  """Analytical 3-DOF leg IK in hip frame (+X fwd, +Y left, +Z up)."""
  r_yz = math.hypot(py, pz)
  d_yz = math.sqrt(max(1e-5, r_yz * r_yz - _L_HIP * _L_HIP))
  q_hip = math.atan2(py, -pz) - math.atan2(side_sign * _L_HIP, d_yz)
  q_hip = max(-0.85, min(0.85, q_hip))

  r = min(_L_THIGH + _L_CALF - 0.008, max(0.09, math.hypot(px, d_yz)))
  cos_k = (r * r - _L_THIGH * _L_THIGH - _L_CALF * _L_CALF) / (
      2.0 * _L_THIGH * _L_CALF
  )
  cos_k = max(-0.985, min(0.985, cos_k))
  q_calf = -math.acos(cos_k)
  q_calf = max(-2.65, min(-0.88, q_calf))

  alpha = math.atan2(-px, d_yz)
  cos_b = (_L_THIGH * _L_THIGH + r * r - _L_CALF * _L_CALF) / (
      2.0 * _L_THIGH * r
  )
  cos_b = max(-0.985, min(0.985, cos_b))
  q_thigh = alpha + math.acos(cos_b)
  return q_hip, q_thigh, q_calf


class SimSportModeController:
  """Mimics Unitree Go2 high-level SportMode over MuJoCo 12-DOF torque motors."""

  def __init__(self, prefix: str = "go2_") -> None:
    self.prefix = prefix
    self._phase = 0.0
    self._settled_vx = 0.0
    self._settled_vy = 0.0

  def reset(self, data: mujoco.MjData) -> None:
    self._phase = 0.0
    self._settled_vx = 0.0
    self._settled_vy = 0.0
    data.body(f"{self.prefix}base").xfrc_applied[:] = 0.0
    for leg, _, _, _ in _LEG_PARAMS:
      for part, q_ref in zip(("hip", "thigh", "calf"), _STAND_ANGLES):
        data.joint(f"{self.prefix}{leg}_{part}_joint").qpos[0] = q_ref
        data.joint(f"{self.prefix}{leg}_{part}_joint").qvel[0] = 0.0
        data.actuator(f"{self.prefix}{leg}_{part}").ctrl[0] = 0.0

  def step(
      self,
      model: mujoco.MjModel,
      data: mujoco.MjData,
      vx_cmd: float,
      vy_cmd: float,
      vyaw_cmd: float,
      gait: GaitMode,
      expected_slope_rad: float = 0.0,
  ) -> None:
    dt = float(model.opt.timestep)
    base_body = data.body(f"{self.prefix}base")
    root_joint = data.joint(f"{self.prefix}root_free")

    if gait == GaitMode.DAMP:
      base_body.xfrc_applied[:] = 0.0
      for leg, _, _, _ in _LEG_PARAMS:
        for part in ("hip", "thigh", "calf"):
          qd = float(data.joint(f"{self.prefix}{leg}_{part}_joint").qvel[0])
          lim = 45.43 if part == "calf" else 23.7
          data.actuator(f"{self.prefix}{leg}_{part}").ctrl[0] = max(
              -lim, min(lim, -1.5 * qd)
          )
      return

    speed = math.hypot(vx_cmd, vy_cmd)
    is_moving = gait in (GaitMode.WALK, GaitMode.CLIMB) and (
        speed > 0.015 or abs(vyaw_cmd) > 0.04
    )

    if is_moving:
      freq_hz = 2.40 if gait == GaitMode.CLIMB else 2.75
      self._phase = (self._phase + 2.0 * math.pi * freq_hz * dt) % (
          2.0 * math.pi
      )
      lift_m = 0.105 if gait == GaitMode.CLIMB else 0.088
    else:
      self._phase = 0.0
      lift_m = 0.0

    # Joint-level diagonal trot leg IK + PD torque servo
    for leg, side_sign, front_sign, phase_off in _LEG_PARAMS:
      if is_moving:
        leg_s = ((self._phase + phase_off) % (2.0 * math.pi)) / (2.0 * math.pi)
        # Half-period T_half = 1 / (2 * freq_hz); match kinematic foot speed to cmd
        t_half = 0.5 / freq_hz
        step_x = max(-0.10, min(0.10, (vx_cmd - side_sign * 0.15 * vyaw_cmd) * t_half * 0.72))
        step_y = max(-0.07, min(0.07, (vy_cmd + front_sign * 0.22 * vyaw_cmd) * t_half * 0.72))
        if leg_s < 0.5:
          u = leg_s / 0.5
          px = -step_x + 2.0 * step_x * u
          py_off = -step_y + 2.0 * step_y * u
          pz = -0.285 + lift_m * math.sin(math.pi * u)
        else:
          u = (leg_s - 0.5) / 0.5
          px = step_x - 2.0 * step_x * u
          py_off = step_y - 2.0 * step_y * u
          pz = -0.285
        q_des = solve_leg_ik(px, side_sign * _L_HIP + py_off, pz, side_sign)
      else:
        q_des = _STAND_ANGLES

      for idx, (part, q_ref) in enumerate(zip(("hip", "thigh", "calf"), q_des)):
        jnt = data.joint(f"{self.prefix}{leg}_{part}_joint")
        q_cur = float(jnt.qpos[0])
        qd_cur = float(jnt.qvel[0])
        kp = 115.0 if idx == 2 else 95.0
        kd = 2.2 if idx == 2 else 1.8
        tau = kp * (q_ref - q_cur) - kd * qd_cur
        lim = 45.43 if part == "calf" else 23.7
        data.actuator(f"{self.prefix}{leg}_{part}").ctrl[0] = max(
            -lim, min(lim, tau)
        )

    # Virtual SportMode torso stabilization & planar velocity assist
    r_wb = base_body.xmat.reshape(3, 3)
    yaw = math.atan2(float(r_wb[1, 0]), float(r_wb[0, 0]))
    cy, sy = math.cos(yaw), math.sin(yaw)

    slope = max(-0.30, min(0.30, expected_slope_rad))
    z_des = np.array(
        [-cy * math.sin(slope), -sy * math.sin(slope), math.cos(slope)],
        dtype=np.float64,
    )
    z_cur = r_wb[:, 2]
    att_err_world = np.cross(z_cur, z_des)

    free_qvel = root_joint.qvel
    vx_w, vy_w, vz_w = float(free_qvel[0]), float(free_qvel[1]), float(free_qvel[2])
    omega_world = r_wb @ free_qvel[3:6]
    omega_rp = omega_world - float(np.dot(omega_world, z_cur)) * z_cur

    vx_des_w = cy * vx_cmd - sy * vy_cmd
    vy_des_w = sy * vx_cmd + cy * vy_cmd
    vz_des_w = vx_cmd * math.sin(slope)

    f_grav_slope = 15.0 * 9.81 * math.sin(slope)
    fx_w = max(-110.0, min(110.0, 210.0 * (vx_des_w - vx_w) + f_grav_slope * cy))
    fy_w = max(-110.0, min(110.0, 210.0 * (vy_des_w - vy_w) + f_grav_slope * sy))
    # Mild vertical damping only so feet remain naturally loaded on terrain
    fz_w = max(-35.0, min(35.0, 22.0 * (vz_des_w - vz_w)))

    tau_att = 95.0 * att_err_world - 11.0 * omega_rp
    tau_yaw = 45.0 * (vyaw_cmd - float(free_qvel[5])) * z_cur
    tau_w = np.clip(tau_att + tau_yaw, -45.0, 45.0)

    base_body.xfrc_applied[:] = [
        fx_w,
        fy_w,
        fz_w,
        float(tau_w[0]),
        float(tau_w[1]),
        float(tau_w[2]),
    ]
