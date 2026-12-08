"""Non-blocking Campus Dispatch Web Dashboard (:8090) shared by Sim, ROS 2, and Go2."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import queue
import threading
from typing import Any, Callable

from campus_nav.campus_graph import CampusGraph


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Unitree Go2 Edu • Campus Dispatch</title>
<style>
  :root {
    --bg: #0b111a; --panel: #131c2a; --border: #233247;
    --text: #e6eef8; --muted: #8ea2bd; --accent: #38bdf8;
    --green: #22c55e; --amber: #f59e0b; --red: #ef4444;
  }
  * { box-sizing: border-box; font-family: system-ui, -apple-system, Segoe UI, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 12px 20px; border-bottom: 1px solid var(--border); background: #0f1724;
  }
  .brand { font-weight: 700; font-size: 18px; letter-spacing: 0.2px; }
  .badges { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
  .badge {
    padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;
    background: #1d2a3d; border: 1px solid var(--border);
  }
  .badge.ok { border-color: #166534; color: #86efac; background: #0d2818; }
  .badge.warn { border-color: #92400e; color: #fcd34d; background: #2c1c08; }
  .badge.err { border-color: #991b1b; color: #fca5a5; background: #2d0c0c; }
  main { display: grid; grid-template-columns: 355px 1fr; gap: 16px; padding: 16px 20px; align-items: start; }
  @media (max-width: 980px) { main { grid-template-columns: 1fr; } }
  .col-right { display: flex; flex-direction: column; gap: 16px; min-width: 0; }
  .card {
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 12px; padding: 16px;
  }
  .card-hdr { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 10px; }
  h2 { margin: 0 0 10px; font-size: 13px; text-transform: uppercase; letter-spacing: 0.8px; color: var(--muted); }
  .card-hdr h2 { margin: 0; }
  label { display: block; font-size: 12px; color: var(--muted); margin: 8px 0 4px; }
  select, input, button {
    width: 100%; padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border);
    background: #0d1420; color: var(--text); font-size: 13px;
  }
  button { cursor: pointer; font-weight: 600; transition: 0.15s; }
  button.primary { background: #0284c7; border-color: #0ea5e9; margin-top: 10px; padding: 10px 12px; font-size: 14px; }
  button.primary:hover { background: #0369a1; }
  button.arm-btn { background: #166534; border-color: #22c55e; }
  button.arm-btn:hover { background: #15803d; }
  button.rec-on { background: #b45309; border-color: #f59e0b; color: #fffbeb; }
  .btn-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 8px; }
  .btn-sm-row { display: flex; gap: 6px; flex-wrap: wrap; }
  .btn-sm { width: auto; padding: 5px 10px; font-size: 12px; background: #172233; }
  .btn-sm:hover { border-color: var(--accent); }
  button.warn { background: #92400e; border-color: #d97706; }
  button.danger { background: #991b1b; border-color: #ef4444; }
  button.ghost { background: #172233; }
  button.ghost:hover { border-color: #38bdf8; }
  .arm-banner {
    border-radius: 10px; padding: 10px 12px; margin-bottom: 10px;
    border: 1px solid #92400e; background: #221707;
  }
  .arm-banner.armed { border-color: #166534; background: #0b2314; }
  .arm-banner-title { font-size: 12px; font-weight: 700; display: flex; justify-content: space-between; align-items: center; }
  .arm-banner-sub { font-size: 11px; color: var(--muted); margin: 4px 0 8px; }
  .divider { border-top: 1px solid var(--border); margin: 12px 0; padding-top: 12px; }
  .telemetry { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 10px; }
  .telemetry-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-top: 8px; }
  .metric { background: #0d1420; border: 1px solid var(--border); border-radius: 8px; padding: 7px 9px; }
  .metric .k { font-size: 11px; color: var(--muted); }
  .metric .v { font-size: 14px; font-weight: 700; margin-top: 2px; }
  .maps { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  @media (max-width: 1240px) { .maps { grid-template-columns: 1fr; } }
  .map-box { background: #0b111a; border: 1px solid var(--border); border-radius: 10px; padding: 10px; }
  .map-title { font-size: 12px; color: var(--muted); margin-bottom: 6px; display: flex; justify-content: space-between; }
  svg { width: 100%; height: 270px; display: block; }
  #map3d-wrap {
    position: relative; background: #070b12; border: 1px solid var(--border);
    border-radius: 10px; overflow: hidden;
  }
  #map3d-canvas { width: 100%; height: 340px; display: block; cursor: grab; }
  #map3d-canvas:active { cursor: grabbing; }
  .legend-3d {
    display: flex; gap: 14px; flex-wrap: wrap; font-size: 11px; color: var(--muted);
    margin-top: 8px; align-items: center;
  }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }
  .depth-wrap { margin-top: 12px; display: flex; gap: 12px; align-items: center; }
  canvas.depth-cvs { border: 1px solid var(--border); border-radius: 6px; image-rendering: pixelated; }
  .msg { margin-top: 8px; font-size: 13px; color: #bae6fd; min-height: 20px; line-height: 1.35; }
</style>
</head>
<body>
<header>
  <div class="brand">Unitree Go2 Edu • Multi-Floor Campus Dispatch</div>
  <div class="badges">
    <span class="badge warn" id="b-armed">DISARMED (SAFE)</span>
    <span class="badge ok" id="b-obs">Obstacle Avoid: ON</span>
    <span class="badge" id="b-map">Map: Unmapped</span>
    <span class="badge" id="b-floor">Floor: --</span>
    <span class="badge" id="b-gait">Gait: --</span>
    <span class="badge ok" id="b-state">IDLE</span>
  </div>
</header>
<main>
  <section class="card">
    <div class="arm-banner" id="arm-banner">
      <div class="arm-banner-title">
        <span id="arm-banner-txt">SAFE MODE: Motors Disarmed</span>
      </div>
      <div class="arm-banner-sub" id="arm-banner-sub">Go2 will not walk until motors are armed (handheld/manual safe to walk).</div>
      <div class="btn-row" style="margin-top:0;">
        <button class="arm-btn" id="btn-arm" onclick="toggleArm()">ARM Motors</button>
        <button class="ghost" onclick="sendControl('set_origin')">Set Origin Here</button>
      </div>
    </div>

    <h2>Point A → Point B Mission</h2>
    <label for="sel-start">Point A (Origin)</label>
    <select id="sel-start"></select>
    <label for="sel-goal">Point B (Destination)</label>
    <select id="sel-goal"></select>
    <button class="primary" onclick="dispatchMission()">Dispatch Go2 (Point A → B)</button>
    <div class="btn-row">
      <button class="warn" id="btn-pause" onclick="togglePause()">Pause</button>
      <button class="danger" onclick="sendControl('estop')">E-STOP</button>
    </div>
    <div class="btn-row">
      <button class="ghost" onclick="sendControl('clear_estop')">Clear E-Stop</button>
      <button class="ghost" onclick="sendControl('reset')">Reset Pose</button>
    </div>
    <div class="btn-row">
      <button class="ghost" onclick="sendControl('cancel')">Cancel Route</button>
      <button class="ghost" onclick="refreshLandmarks()">Reload Landmarks</button>
    </div>
    <div class="msg" id="status-msg">Connecting...</div>

    <div class="divider">
      <h2>3D LiDAR Mapping &amp; Relocalization</h2>
      <div class="btn-row" style="margin-top:0;">
        <button class="ghost" id="btn-rec3d" onclick="toggleMapping()">Start 3D Mapping</button>
        <button class="arm-btn" onclick="finishAndBakeMap()">Finish &amp; Bake 3D Map</button>
      </div>
      <div class="btn-row">
        <button class="ghost" onclick="sendControl('relocalize')">Relocalize</button>
        <button class="ghost" onclick="calibratePose()">Snap Pose to Point A</button>
      </div>
      <div class="btn-row">
        <button class="ghost" onclick="window.location.href='/api/map3d.ply'">Download .ply</button>
        <button class="ghost" onclick="clear3dMap()">Clear 3D Map</button>
      </div>
      <div style="font-size:11px;color:var(--muted);margin-top:6px;">
        If coordinates look shifted, place Go2 at Origin (or Point A) facing forward and click <b>Snap Pose to Point A</b>.
      </div>
      <div class="telemetry-3">
        <div class="metric"><div class="k">3D Voxels</div><div class="v" id="m-vox">0</div></div>
        <div class="metric"><div class="k">Keyframes</div><div class="v" id="m-scans">0</div></div>
        <div class="metric"><div class="k">Map Match</div><div class="v" id="m-loc">Odom</div></div>
      </div>
    </div>

    <div class="divider">
      <h2>Save Current Pose as Landmark</h2>
      <label for="lm-name">Landmark Name (walk Go2 here first)</label>
      <input id="lm-name" type="text" placeholder="e.g. Robotics Lab Door" />
      <div class="btn-row" style="margin-top:8px;">
        <select id="lm-floor">
          <option value="1">Floor 1</option>
          <option value="2">Floor 2</option>
        </select>
        <button class="ghost" onclick="saveLandmark()">Save Here</button>
      </div>
    </div>

    <div class="telemetry">
      <div class="metric"><div class="k">Position (X, Y, Z)</div><div class="v" id="m-xyz">--</div></div>
      <div class="metric"><div class="k">Remaining Dist</div><div class="v" id="m-rem">--</div></div>
      <div class="metric"><div class="k">Velocity (vx / ωz)</div><div class="v" id="m-vel">--</div></div>
      <div class="metric"><div class="k">Front Clearance</div><div class="v" id="m-clr">--</div></div>
    </div>

    <div class="depth-wrap">
      <canvas class="depth-cvs" id="depth-canvas" width="128" height="96"></canvas>
      <div>
        <div style="font-size:12px;font-weight:600;" id="sensor-title">Unitree 4D LiDAR L1</div>
        <div style="font-size:11px;color:var(--muted);margin-top:4px;" id="m-drop">Drop-off: Clear</div>
        <div style="font-size:11px;color:var(--muted);margin-top:2px;">Click any landmark pin on the 2D maps to set Point B.</div>
      </div>
    </div>
  </section>

  <div class="col-right">
    <section class="card">
      <div class="card-hdr">
        <h2>Interactive 3D LiDAR Point-Cloud Map</h2>
        <div class="btn-sm-row">
          <button class="btn-sm" onclick="setCamPreset('orbit')">3D Orbit</button>
          <button class="btn-sm" onclick="setCamPreset('follow')">Follow Go2</button>
          <button class="btn-sm" onclick="setCamPreset('top')">Top-Down</button>
          <button class="btn-sm" onclick="setCamPreset('side')">Side Elevation</button>
        </div>
      </div>
      <div id="map3d-wrap">
        <canvas id="map3d-canvas" height="340"></canvas>
      </div>
      <div class="legend-3d">
        <span><span class="dot" style="background:#38bdf8;"></span>3D Map Voxels (Z-colored)</span>
        <span><span class="dot" style="background:#67e8f9;"></span>Live LiDAR Scan</span>
        <span><span class="dot" style="background:#4ade80;"></span>Walked Path</span>
        <span><span class="dot" style="background:#60a5fa;"></span>Planned Route</span>
        <span style="margin-left:auto;">Left-drag: Orbit • Shift/Right-drag: Pan • Wheel: Zoom</span>
      </div>
    </section>

    <section class="card">
      <h2>Live Campus Floorplans (2D Navigation Grid)</h2>
      <div class="maps">
        <div class="map-box">
          <div class="map-title"><span id="f1-title">Floor 1 (z = 0.00 m)</span><span id="f1-sub">--</span></div>
          <svg id="svg-f1" viewBox="-10 -10 20 20"></svg>
        </div>
        <div class="map-box">
          <div class="map-title"><span id="f2-title">Floor 2 (z = 3.20 m)</span><span id="f2-sub">--</span></div>
          <svg id="svg-f2" viewBox="-10 -10 20 20"></svg>
        </div>
      </div>
    </section>
  </div>
</main>
<script>
let TOPO = null;
let LAST_STATE = null;
let MAP3D = null;

// 3D Orbit Camera State (world X forward, Y left, Z up)
const CAM = {
  yaw: -2.25,
  pitch: 0.58,
  dist: 12.0,
  tx: 0.0,
  ty: 0.0,
  tz: 0.4,
  followRobot: false,
  dragging: null,
  lastX: 0,
  lastY: 0,
};

function setCamPreset(mode) {
  if (mode === "orbit") {
    CAM.followRobot = false;
    CAM.yaw = -2.25; CAM.pitch = 0.58; CAM.dist = 12.0;
    if (LAST_STATE && LAST_STATE.robot_xyz) {
      CAM.tx = LAST_STATE.robot_xyz[0];
      CAM.ty = LAST_STATE.robot_xyz[1];
      CAM.tz = LAST_STATE.robot_xyz[2] * 0.5;
    }
  } else if (mode === "follow") {
    CAM.followRobot = true;
    CAM.pitch = 0.55; CAM.dist = 8.5;
  } else if (mode === "top") {
    CAM.followRobot = false;
    CAM.yaw = -Math.PI * 0.5; CAM.pitch = 1.50; CAM.dist = 16.0;
  } else if (mode === "side") {
    CAM.followRobot = false;
    CAM.yaw = -Math.PI * 0.5; CAM.pitch = 0.08; CAM.dist = 14.0;
  }
  drawMap3D();
}

function setup3DMouse() {
  const cvs = document.getElementById("map3d-canvas");
  cvs.addEventListener("contextmenu", e => e.preventDefault());
  cvs.addEventListener("mousedown", e => {
    CAM.dragging = (e.button === 2 || e.shiftKey) ? "pan" : "orbit";
    if (CAM.dragging === "pan") CAM.followRobot = false;
    CAM.lastX = e.clientX;
    CAM.lastY = e.clientY;
  });
  window.addEventListener("mouseup", () => { CAM.dragging = null; });
  window.addEventListener("mousemove", e => {
    if (!CAM.dragging) return;
    const dx = e.clientX - CAM.lastX;
    const dy = e.clientY - CAM.lastY;
    CAM.lastX = e.clientX;
    CAM.lastY = e.clientY;
    if (CAM.dragging === "orbit") {
      CAM.yaw -= dx * 0.008;
      CAM.pitch = Math.max(-0.2, Math.min(1.54, CAM.pitch + dy * 0.008));
    } else if (CAM.dragging === "pan") {
      const scale = CAM.dist * 0.0022;
      const rx = -Math.sin(CAM.yaw), ry = Math.cos(CAM.yaw);
      const fx = -Math.cos(CAM.yaw), fy = -Math.sin(CAM.yaw);
      CAM.tx -= rx * dx * scale - fx * dy * scale;
      CAM.ty -= ry * dx * scale - fy * dy * scale;
    }
    drawMap3D();
  });
  cvs.addEventListener("wheel", e => {
    e.preventDefault();
    const factor = e.deltaY > 0 ? 1.12 : 0.89;
    CAM.dist = Math.max(2.0, Math.min(55.0, CAM.dist * factor));
    drawMap3D();
  }, {passive: false});
}

function heightColor(z) {
  const t = Math.max(0.0, Math.min(1.0, (z + 0.1) / 2.2));
  const r = Math.round(45 + 205 * Math.max(0, t * 1.4 - 0.35));
  const g = Math.round(130 + 115 * (1.0 - Math.abs(t - 0.5) * 1.8));
  const b = Math.round(245 - 175 * t);
  return `rgb(${r},${g},${b})`;
}

function drawMap3D() {
  const cvs = document.getElementById("map3d-canvas");
  if (!cvs) return;
  const dpr = window.devicePixelRatio || 1;
  const wCss = cvs.clientWidth || 680;
  const hCss = cvs.clientHeight || 340;
  if (cvs.width !== Math.round(wCss * dpr) || cvs.height !== Math.round(hCss * dpr)) {
    cvs.width = Math.round(wCss * dpr);
    cvs.height = Math.round(hCss * dpr);
  }
  const ctx = cvs.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#070b12";
  ctx.fillRect(0, 0, wCss, hCss);

  if (CAM.followRobot && LAST_STATE && LAST_STATE.robot_xyz) {
    CAM.tx = LAST_STATE.robot_xyz[0];
    CAM.ty = LAST_STATE.robot_xyz[1];
    CAM.tz = Math.max(0.0, LAST_STATE.robot_xyz[2] - 0.1);
  }

  const cp = Math.cos(CAM.pitch), sp = Math.sin(CAM.pitch);
  const cy = Math.cos(CAM.yaw), sy = Math.sin(CAM.yaw);
  const camX = CAM.tx + CAM.dist * cp * cy;
  const camY = CAM.ty + CAM.dist * cp * sy;
  const camZ = CAM.tz + CAM.dist * sp;

  const fx = -cp * cy, fy = -cp * sy, fz = -sp;
  const rx = -sy, ry = cy, rz = 0.0;
  const ux = ry * fz - rz * fy;
  const uy = rz * fx - rx * fz;
  const uz = rx * fy - ry * fx;
  const focal = Math.min(wCss, hCss) * 0.95;

  function proj(px, py, pz) {
    const dx = px - camX, dy = py - camY, dz = pz - camZ;
    const zc = dx * fx + dy * fy + dz * fz;
    if (zc <= 0.15) return null;
    const xc = dx * rx + dy * ry + dz * rz;
    const yc = dx * ux + dy * uy + dz * uz;
    return [wCss * 0.5 + (xc / zc) * focal, hCss * 0.5 - (yc / zc) * focal, zc];
  }

  // Reference ground grid around camera target
  const gx0 = Math.floor(CAM.tx / 1.0) * 1.0;
  const gy0 = Math.floor(CAM.ty / 1.0) * 1.0;
  const span = 10;
  ctx.strokeStyle = "#162030";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = -span; i <= span; i += 2) {
    const pA = proj(gx0 + i, gy0 - span, 0), pB = proj(gx0 + i, gy0 + span, 0);
    if (pA && pB) { ctx.moveTo(pA[0], pA[1]); ctx.lineTo(pB[0], pB[1]); }
    const pC = proj(gx0 - span, gy0 + i, 0), pD = proj(gx0 + span, gy0 + i, 0);
    if (pC && pD) { ctx.moveTo(pC[0], pC[1]); ctx.lineTo(pD[0], pD[1]); }
  }
  ctx.stroke();

  // Origin RGB triad
  const o0 = proj(0, 0, 0.02);
  const ox = proj(1.0, 0, 0.02), oy = proj(0, 1.0, 0.02), oz = proj(0, 0, 1.02);
  if (o0 && ox) { ctx.strokeStyle = "#ef4444"; ctx.beginPath(); ctx.moveTo(o0[0], o0[1]); ctx.lineTo(ox[0], ox[1]); ctx.stroke(); }
  if (o0 && oy) { ctx.strokeStyle = "#22c55e"; ctx.beginPath(); ctx.moveTo(o0[0], o0[1]); ctx.lineTo(oy[0], oy[1]); ctx.stroke(); }
  if (o0 && oz) { ctx.strokeStyle = "#3b82f6"; ctx.beginPath(); ctx.moveTo(o0[0], o0[1]); ctx.lineTo(oz[0], oz[1]); ctx.stroke(); }

  // Accumulated 3D map voxels
  if (MAP3D && MAP3D.map_points && MAP3D.map_points.length) {
    for (let i = 0; i < MAP3D.map_points.length; i++) {
      const p = MAP3D.map_points[i];
      const sp2 = proj(p[0], p[1], p[2]);
      if (!sp2) continue;
      ctx.fillStyle = heightColor(p[2]);
      const sz = sp2[2] < 6 ? 3 : 2;
      ctx.fillRect(sp2[0], sp2[1], sz, sz);
    }
  }

  // Live 3D LiDAR scan overlay
  if (MAP3D && MAP3D.live_scan && MAP3D.live_scan.length) {
    ctx.fillStyle = "#67e8f9";
    for (let i = 0; i < MAP3D.live_scan.length; i++) {
      const p = MAP3D.live_scan[i];
      const sp2 = proj(p[0], p[1], p[2]);
      if (!sp2) continue;
      ctx.fillRect(sp2[0] - 1, sp2[1] - 1, 2.5, 2.5);
    }
  }

  // Walked 3D trajectory
  if (MAP3D && MAP3D.trajectory && MAP3D.trajectory.length > 1) {
    ctx.strokeStyle = "#4ade80";
    ctx.lineWidth = 2;
    ctx.beginPath();
    let started = false;
    for (const pt of MAP3D.trajectory) {
      const s = proj(pt[0], pt[1], pt[2] + 0.05);
      if (!s) { started = false; continue; }
      if (!started) { ctx.moveTo(s[0], s[1]); started = true; } else ctx.lineTo(s[0], s[1]);
    }
    ctx.stroke();
  }

  // Planned 3D route
  if (LAST_STATE && LAST_STATE.waypoints_xyz && LAST_STATE.waypoints_xyz.length > 1) {
    ctx.strokeStyle = "#60a5fa";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    let started = false;
    for (const pt of LAST_STATE.waypoints_xyz) {
      const s = proj(pt[0], pt[1], pt[2] + 0.12);
      if (!s) { started = false; continue; }
      if (!started) { ctx.moveTo(s[0], s[1]); started = true; } else ctx.lineTo(s[0], s[1]);
    }
    ctx.stroke();
  }

  // Landmarks in 3D
  if (TOPO && TOPO.landmarks) {
    ctx.font = "600 11px system-ui, sans-serif";
    for (const lm of TOPO.landmarks) {
      const p0 = proj(lm.xyz[0], lm.xyz[1], lm.xyz[2]);
      const p1 = proj(lm.xyz[0], lm.xyz[1], lm.xyz[2] + 0.65);
      if (!p0 || !p1) continue;
      const col = `rgb(${Math.round(lm.color[0]*255)},${Math.round(lm.color[1]*255)},${Math.round(lm.color[2]*255)})`;
      ctx.strokeStyle = col;
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.stroke();
      ctx.fillStyle = col;
      ctx.beginPath(); ctx.arc(p1[0], p1[1], 4, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#e2e8f0";
      ctx.fillText(lm.name, p1[0] + 6, p1[1] + 3);
    }
  }

  // Robot pose marker
  if (LAST_STATE && LAST_STATE.robot_xyz) {
    const [rxp, ryp, rzp] = LAST_STATE.robot_xyz;
    const yaw = LAST_STATE.robot_yaw_rad || 0.0;
    const c = Math.cos(yaw), s = Math.sin(yaw);
    const pr = proj(rxp, ryp, rzp);
    const pf = proj(rxp + 0.65 * c, ryp + 0.65 * s, rzp);
    if (pr && pf) {
      ctx.strokeStyle = "#22c55e";
      ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(pr[0], pr[1]); ctx.lineTo(pf[0], pf[1]); ctx.stroke();
      ctx.fillStyle = "#22c55e";
      ctx.beginPath(); ctx.arc(pr[0], pr[1], 5.5, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#052e16";
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
  }
}

function ns(tag, attrs) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
}

// Note: SVG Y grows down, world Y grows up -> use y_svg = -y_world via transform scale(1,-1)
function renderFloor(svgId, floorId) {
  const svg = document.getElementById(svgId);
  svg.innerHTML = "";
  const g = ns("g", {transform: "scale(1, -1)"});
  svg.appendChild(g);

  const floor = TOPO.floors.find(f => f.floor_id === floorId);
  if (!floor) return;

  const titleEl = document.getElementById(floorId === 1 ? "f1-title" : "f2-title");
  const subEl = document.getElementById(floorId === 1 ? "f1-sub" : "f2-sub");
  if (titleEl) titleEl.textContent = `${floor.name} (z = ${floor.z_m.toFixed(2)} m)`;
  if (subEl) subEl.textContent = `${floor.walls.length} wall boxes`;

  const b = floor.bounds;
  const pad = 0.6;
  const spanW = (b.x_max - b.x_min) + 2 * pad;
  const spanH = (b.y_max - b.y_min) + 2 * pad;
  svg.setAttribute("viewBox", `${b.x_min - pad} ${-(b.y_max + pad)} ${spanW} ${spanH}`);
  const sc = Math.max(1.0, spanW / 14.0);

  if (floor.deck_slabs && floor.deck_slabs.length) {
    for (const [cx, cy, hx, hy] of floor.deck_slabs) {
      g.appendChild(ns("rect", {x: cx - hx, y: cy - hy, width: 2*hx, height: 2*hy, fill: "#172232", stroke: "#283952", "stroke-width": 0.04 * sc}));
    }
  } else {
    g.appendChild(ns("rect", {x: b.x_min, y: b.y_min, width: b.x_max - b.x_min, height: b.y_max - b.y_min, fill: "#172232", stroke: "#283952", "stroke-width": 0.04 * sc}));
  }

  for (const c of TOPO.connectors) {
    g.appendChild(ns("line", {
      x1: c.start_xyz[0], y1: c.start_xyz[1], x2: c.end_xyz[0], y2: c.end_xyz[1],
      stroke: "#475569", "stroke-width": c.width_m, "stroke-linecap": "butt", opacity: 0.45
    }));
  }

  for (const [cx, cy, hx, hy, h] of floor.walls) {
    g.appendChild(ns("rect", {
      x: cx - hx, y: cy - hy, width: 2*hx, height: 2*hy,
      fill: h <= 0.7 ? "#38bdf8" : "#cbd5e1", opacity: h <= 0.7 ? 0.55 : 0.85
    }));
  }

  if (LAST_STATE && LAST_STATE.waypoints_xyz && LAST_STATE.waypoints_xyz.length > 1) {
    const pts = LAST_STATE.waypoints_xyz.filter(p => Math.abs(p[2] - floor.z_m) < 1.5);
    if (pts.length >= 2) {
      const pstr = pts.map(p => `${p[0]},${p[1]}`).join(" ");
      g.appendChild(ns("polyline", {points: pstr, fill: "none", stroke: "#38bdf8", "stroke-width": 0.14 * sc, "stroke-linecap": "round", "stroke-linejoin": "round"}));
    }
  }

  for (const lm of TOPO.landmarks.filter(l => l.floor_id === floorId)) {
    const col = `rgb(${Math.round(lm.color[0]*255)},${Math.round(lm.color[1]*255)},${Math.round(lm.color[2]*255)})`;
    const c = ns("circle", {cx: lm.xyz[0], cy: lm.xyz[1], r: 0.34 * sc, fill: col, stroke: "#ffffff", "stroke-width": 0.06 * sc, style: "cursor:pointer"});
    c.onclick = () => { document.getElementById("sel-goal").value = lm.landmark_id; };
    g.appendChild(c);
    const lbl = ns("text", {
      x: lm.xyz[0], y: -(lm.xyz[1] - 0.56 * sc),
      transform: "scale(1, -1)", "text-anchor": "middle",
      fill: "#e2e8f0", "font-size": String(0.44 * sc), "font-weight": "600"
    });
    lbl.textContent = lm.name;
    g.appendChild(lbl);
  }

  if (LAST_STATE && LAST_STATE.current_floor_id === floorId) {
    const [rx, ry] = LAST_STATE.robot_xyz;
    const yawDeg = LAST_STATE.robot_yaw_rad * 180 / Math.PI;
    const rg = ns("g", {transform: `translate(${rx},${ry}) rotate(${yawDeg}) scale(${sc})`});
    rg.appendChild(ns("polygon", {points: "0.38,0 -0.26,0.22 -0.26,-0.22", fill: "#22c55e", stroke: "#052e16", "stroke-width": 0.05}));
    g.appendChild(rg);
  }
}

function drawDepth(grid) {
  if (!grid || !grid.length) return;
  const cvs = document.getElementById("depth-canvas");
  const ctx = cvs.getContext("2d");
  const h = grid.length, w = grid[0].length;
  const img = ctx.createImageData(w, h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const d = Math.max(0.2, Math.min(4.5, grid[y][x]));
      const norm = 1.0 - (d - 0.2) / 4.3;
      const idx = (y * w + x) * 4;
      img.data[idx] = Math.round(255 * norm);
      img.data[idx + 1] = Math.round(180 * (1.0 - Math.abs(norm - 0.5)));
      img.data[idx + 2] = Math.round(255 * (1.0 - norm));
      img.data[idx + 3] = 255;
    }
  }
  const off = document.createElement("canvas");
  off.width = w; off.height = h;
  off.getContext("2d").putImageData(img, 0, 0);
  ctx.drawImage(off, 0, 0, cvs.width, cvs.height);
}

async function refreshLandmarks() {
  const prevA = document.getElementById("sel-start").value;
  const prevB = document.getElementById("sel-goal").value;
  const res = await fetch("/api/landmarks");
  TOPO = await res.json();
  const sA = document.getElementById("sel-start");
  const sB = document.getElementById("sel-goal");
  sA.innerHTML = '<option value="current">Current Robot Location</option>';
  sB.innerHTML = "";
  for (const lm of TOPO.landmarks) {
    sA.add(new Option(lm.name, lm.landmark_id));
    sB.add(new Option(lm.name, lm.landmark_id));
  }
  if (prevA && [...sA.options].some(o => o.value === prevA)) sA.value = prevA;
  if (prevB && [...sB.options].some(o => o.value === prevB)) {
    sB.value = prevB;
  } else if (TOPO.landmarks.some(l => l.landmark_id === "2f_robotics_lab")) {
    sB.value = "2f_robotics_lab";
  }
  if (LAST_STATE) {
    renderFloor("svg-f1", 1);
    renderFloor("svg-f2", 2);
  }
  drawMap3D();
}

async function pollMap3D() {
  try {
    const res = await fetch("/api/map3d");
    MAP3D = await res.json();
    const rec = !!MAP3D.recording;
    const recBtn = document.getElementById("btn-rec3d");
    recBtn.textContent = rec ? "Stop Recording" : "Start 3D Mapping";
    recBtn.className = rec ? "rec-on" : "ghost";
    document.getElementById("m-vox").textContent = String(MAP3D.voxel_count || 0);
    document.getElementById("m-scans").textContent = String(MAP3D.scan_count || 0);
    const pct = MAP3D.match_score ? Math.round(MAP3D.match_score * 100) : 0;
    const locTxt = MAP3D.relocalized
      ? (pct > 0 ? `ICP ${pct}%` : "3D ICP")
      : (MAP3D.has_saved_map ? "Saved" : "Odom");
    document.getElementById("m-loc").textContent = locTxt;
    const bMap = document.getElementById("b-map");
    if (rec) {
      bMap.textContent = `3D Mapping (${MAP3D.voxel_count || 0} vox)`;
      bMap.className = "badge warn";
    } else if (MAP3D.has_saved_map) {
      bMap.textContent = `3D Map: ${MAP3D.voxel_count || 0} vox`;
      bMap.className = "badge ok";
    } else {
      bMap.textContent = "Map: Live Odom";
      bMap.className = "badge";
    }
    drawMap3D();
  } catch (e) {}
}

async function init() {
  setup3DMouse();
  await refreshLandmarks();
  await poll();
  await pollMap3D();
  setInterval(poll, 200);
  setInterval(pollMap3D, 800);
}

async function poll() {
  try {
    const res = await fetch("/api/state");
    LAST_STATE = await res.json();
    const st = LAST_STATE;
    const isArmed = st.armed !== false;
    const bArmed = document.getElementById("b-armed");
    bArmed.textContent = isArmed ? "ARMED" : "DISARMED (SAFE)";
    bArmed.className = "badge " + (isArmed ? "ok" : "warn");
    const bObs = document.getElementById("b-obs");
    if (bObs) {
      const obsOn = st.obs_avoid_enabled !== false;
      bObs.textContent = obsOn ? "Obstacle Avoid: ON" : "Obstacle Avoid: OFF";
      bObs.className = "badge " + (obsOn ? "ok" : "warn");
    }
    const banner = document.getElementById("arm-banner");
    banner.className = "arm-banner" + (isArmed ? " armed" : "");
    document.getElementById("arm-banner-txt").textContent = isArmed
      ? "MOTORS ARMED — Autonomous Driving Live"
      : "SAFE MODE: Motors Disarmed";
    document.getElementById("arm-banner-sub").textContent = isArmed
      ? "Go2 will walk immediately when dispatched."
      : "Click ARM Motors (or confirm on Dispatch) to walk Go2.";
    const armBtn = document.getElementById("btn-arm");
    armBtn.textContent = isArmed ? "Disarm Motors" : "ARM Motors";
    armBtn.className = isArmed ? "warn" : "arm-btn";

    document.getElementById("b-floor").textContent = `Floor: ${st.current_floor_id}F`;
    document.getElementById("b-gait").textContent = `Gait: ${st.gait}`;
    const bState = document.getElementById("b-state");
    bState.textContent = st.state;
    bState.className = "badge " + (st.state === "ESTOP" ? "err" : (st.state === "PAUSED" ? "warn" : "ok"));
    document.getElementById("btn-pause").textContent = st.state === "PAUSED" ? "Resume" : "Pause";
    document.getElementById("status-msg").textContent = st.message || "";
    const [x, y, z] = st.robot_xyz || [0, 0, 0];
    document.getElementById("m-xyz").textContent = `${x.toFixed(2)}, ${y.toFixed(2)}, ${z.toFixed(2)}`;
    document.getElementById("m-rem").textContent = `${(st.distance_remaining_m || 0).toFixed(2)} m`;
    document.getElementById("m-vel").textContent = `${(st.vx_mps || 0).toFixed(2)} / ${(st.vyaw_rps || 0).toFixed(2)}`;
    document.getElementById("m-clr").textContent = `${(st.min_front_clearance_m || 0).toFixed(2)} m`;
    document.getElementById("m-drop").textContent = `Drop-off: ${st.dropoff_detected ? "DETECTED" : "Clear"}`;
    if (st.sensor_name) {
      document.getElementById("sensor-title").textContent = st.sensor_name;
    }
    drawDepth(st.depth_preview);
    if (TOPO) {
      renderFloor("svg-f1", 1);
      renderFloor("svg-f2", 2);
    }
    drawMap3D();
  } catch (e) {
    document.getElementById("status-msg").textContent = "Disconnected from robot...";
  }
}

async function dispatchMission() {
  const start_landmark_id = document.getElementById("sel-start").value;
  const goal_landmark_id = document.getElementById("sel-goal").value;
  let auto_arm = false;
  if (LAST_STATE && LAST_STATE.armed === false) {
    auto_arm = window.confirm(
      "Motors are currently DISARMED (Safe Mode).\\n\\n" +
      "Click OK to ARM motors and walk Go2 to the destination now, " +
      "or Cancel to preview the route while staying disarmed."
    );
  }
  await fetch("/api/mission", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({start_landmark_id, goal_landmark_id, auto_arm}),
  });
}

function togglePause() {
  const action = LAST_STATE && LAST_STATE.state === "PAUSED" ? "resume" : "pause";
  sendControl(action);
}

function toggleArm() {
  const isArmed = LAST_STATE && LAST_STATE.armed !== false;
  sendControl(isArmed ? "disarm" : "arm");
}

function toggleMapping() {
  const rec = MAP3D && MAP3D.recording;
  sendControl(rec ? "stop_mapping" : "start_mapping");
  setTimeout(pollMap3D, 250);
}

async function finishAndBakeMap() {
  await sendControl("save_map");
  setTimeout(refreshLandmarks, 450);
  setTimeout(pollMap3D, 450);
}

async function clear3dMap() {
  if (!window.confirm("Clear recorded 3D voxel map from memory and disk?")) return;
  await sendControl("clear_map");
  setTimeout(refreshLandmarks, 350);
  setTimeout(pollMap3D, 350);
}

async function saveLandmark() {
  const name = document.getElementById("lm-name").value.trim();
  if (!name) return;
  const floor_id = parseInt(document.getElementById("lm-floor").value, 10) || 1;
  await fetch("/api/landmark", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({name, floor_id}),
  });
  document.getElementById("lm-name").value = "";
  setTimeout(refreshLandmarks, 300);
}

async function sendControl(action) {
  await fetch("/api/control", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({action}),
  });
}

async function calibratePose() {
  let lid = document.getElementById("sel-start").value;
  if (!lid || lid === "current") {
    lid = "origin_dock";
  }
  await fetch("/api/calibrate_pose", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({landmark_id: lid}),
  });
  setTimeout(pollMap3D, 300);
}

init();
</script>
</body>
</html>
"""


class _ServerBridge:
  """Mutable reference holder allowing safe Studio hot-reload without rebinding ports."""

  def __init__(self) -> None:
    self.graph: CampusGraph | None = None
    self.command_queue: queue.SimpleQueue[dict[str, Any]] | None = None
    self.ply_provider: Callable[[], bytes] | None = None
    self.state_payload: dict[str, Any] = {
        "state": "IDLE",
        "current_floor_id": 1,
        "gait": "STAND",
        "robot_xyz": [0.0, 0.0, 0.28],
        "robot_yaw_rad": 0.0,
        "vx_mps": 0.0,
        "vy_mps": 0.0,
        "vyaw_rps": 0.0,
        "distance_remaining_m": 0.0,
        "min_front_clearance_m": 4.5,
        "dropoff_detected": False,
        "waypoints_xyz": [],
        "depth_preview": [],
        "message": "Initializing...",
    }
    self.map3d_payload: dict[str, Any] = {
        "recording": False,
        "voxel_count": 0,
        "scan_count": 0,
        "has_saved_map": False,
        "relocalized": False,
        "match_score": 0.0,
        "t_map_odom": [0.0, 0.0, 0.0, 0.0],
        "map_points": [],
        "live_scan": [],
        "trajectory": [],
    }


_ACTIVE_SERVER: DashboardServer | None = None
_ACTIVE_LOCK = threading.Lock()


class DashboardServer:
  """Non-blocking HTTP server exposing the interactive campus dispatch dashboard."""

  def __init__(
      self,
      graph: CampusGraph,
      command_queue: queue.SimpleQueue[dict[str, Any]],
      host: str = "127.0.0.1",
      port: int = 8090,
  ) -> None:
    self.host = host
    self.port = int(port)
    self.bridge = _ServerBridge()
    self.bridge.graph = graph
    self.bridge.command_queue = command_queue
    self._httpd: ThreadingHTTPServer | None = None
    self._thread: threading.Thread | None = None

  def bind_runtime(
      self, graph: CampusGraph, command_queue: queue.SimpleQueue[dict[str, Any]]
  ) -> None:
    self.bridge.graph = graph
    self.bridge.command_queue = command_queue

  def set_ply_provider(self, provider: Callable[[], bytes] | None) -> None:
    self.bridge.ply_provider = provider

  def update_state(self, state_dict: dict[str, Any]) -> None:
    self.bridge.state_payload = state_dict

  def update_map3d(self, map3d_dict: dict[str, Any]) -> None:
    self.bridge.map3d_payload = map3d_dict

  def start(self) -> int:
    if self._httpd is not None:
      return self.port

    bridge = self.bridge

    class Handler(BaseHTTPRequestHandler):
      def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

      def _send_json(self, code: int, data: Any) -> None:
        raw = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

      def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/":
          body = _DASHBOARD_HTML.encode("utf-8")
          self.send_response(HTTPStatus.OK)
          self.send_header("Content-Type", "text/html; charset=utf-8")
          self.send_header("Content-Length", str(len(body)))
          self.send_header("Cache-Control", "no-store")
          self.end_headers()
          self.wfile.write(body)
        elif path == "/api/landmarks":
          topo = bridge.graph.to_summary_dict() if bridge.graph else {}
          self._send_json(HTTPStatus.OK, topo)
        elif path == "/api/state":
          self._send_json(HTTPStatus.OK, bridge.state_payload)
        elif path == "/api/map3d":
          self._send_json(HTTPStatus.OK, bridge.map3d_payload)
        elif path == "/api/map3d.ply":
          if bridge.ply_provider is not None:
            raw = bridge.ply_provider()
          else:
            raw = b"ply\nformat ascii 1.0\nelement vertex 0\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
          self.send_response(HTTPStatus.OK)
          self.send_header("Content-Type", "application/octet-stream")
          self.send_header(
              "Content-Disposition", 'attachment; filename="campus_3d_map.ply"'
          )
          self.send_header("Content-Length", str(len(raw)))
          self.send_header("Cache-Control", "no-store")
          self.end_headers()
          self.wfile.write(raw)
        else:
          self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

      def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
          payload = json.loads(raw.decode("utf-8"))
        except Exception:
          self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid json"})
          return

        path = self.path.split("?", 1)[0]
        q = bridge.command_queue
        if q is None:
          self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "no queue"})
          return

        if path == "/api/mission":
          cmd_item: dict[str, Any] = {
              "type": "dispatch",
              "start_landmark_id": payload.get("start_landmark_id", "current"),
              "goal_landmark_id": payload.get("goal_landmark_id", ""),
          }
          if "auto_arm" in payload:
            cmd_item["auto_arm"] = bool(payload["auto_arm"])
          q.put(cmd_item)
          self._send_json(HTTPStatus.ACCEPTED, {"ok": True})
        elif path == "/api/control":
          q.put({
              "type": "control",
              "action": payload.get("action", ""),
          })
          self._send_json(HTTPStatus.ACCEPTED, {"ok": True})
        elif path == "/api/calibrate_pose":
          q.put({
              "type": "calibrate_pose",
              "landmark_id": str(payload.get("landmark_id", "origin_dock")),
          })
          self._send_json(HTTPStatus.ACCEPTED, {"ok": True})
        elif path == "/api/landmark":
          q.put({
              "type": "save_landmark",
              "name": payload.get("name", ""),
              "floor_id": int(payload.get("floor_id", 1)),
          })
          self._send_json(HTTPStatus.ACCEPTED, {"ok": True})
        else:
          self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    class _ReusableHTTPServer(ThreadingHTTPServer):
      allow_reuse_address = True

    try:
      self._httpd = _ReusableHTTPServer((self.host, self.port), Handler)
    except OSError:
      self._httpd = _ReusableHTTPServer((self.host, 0), Handler)
    self.port = int(self._httpd.server_address[1])
    self._thread = threading.Thread(
        target=self._httpd.serve_forever, daemon=True, name="campus-dashboard"
    )
    self._thread.start()
    return self.port

  def stop(self) -> None:
    if self._httpd is not None:
      try:
        self._httpd.shutdown()
        self._httpd.server_close()
      finally:
        self._httpd = None
        self._thread = None


def acquire_dashboard_server(
    graph: CampusGraph,
    command_queue: queue.SimpleQueue[dict[str, Any]],
    host: str = "127.0.0.1",
    port: int = 8090,
) -> DashboardServer:
  """Returns a live singleton DashboardServer safe across Studio hot-reloads."""
  global _ACTIVE_SERVER
  with _ACTIVE_LOCK:
    if _ACTIVE_SERVER is None:
      _ACTIVE_SERVER = DashboardServer(graph, command_queue, host=host, port=port)
      _ACTIVE_SERVER.start()
    else:
      _ACTIVE_SERVER.bind_runtime(graph, command_queue)
      if _ACTIVE_SERVER._httpd is None:  # noqa: SLF001
        _ACTIVE_SERVER.start()
    return _ACTIVE_SERVER


def release_dashboard_server() -> None:
  global _ACTIVE_SERVER
  with _ACTIVE_LOCK:
    if _ACTIVE_SERVER is not None:
      _ACTIVE_SERVER.stop()
      _ACTIVE_SERVER = None
