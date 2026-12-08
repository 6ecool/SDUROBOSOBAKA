# Unitree Go2 Edu — Multi-Floor Autonomous Campus Navigation

Autonomous Point-A to Point-B navigation system for a **Unitree Go2 Edu** equipped with an **Intel RealSense D435i / D455** depth camera and onboard **NVIDIA Jetson Orin**, featuring:

- **Shared Hardware-Agnostic Core (`campus_nav/`)**: Multi-floor topological + 2D occupancy grid A* planner (`CampusGraph`), gravity-aligned D435i depth obstacle & drop-off detector (`DepthObstacleAnalyzer`), Pure-Pursuit + reactive VFH local planner (`QuadrupedLocalPlanner`), multi-floor mission state machine (`MultiFloorMissionExecutive`), and an interactive Campus Dispatch Web UI (`DashboardServer` on port `8090`).
- **Interactive Local MuJoCo Simulation (`sim_plugin.py`, `viewer_plugin.py`, `messages.py`)**: Procedural 2-floor indoor campus (`Floor 1 Atrium` at `z = 0.0 m` ↔ `8.7°` guarded ramp ↔ `Floor 2 Mezzanine` at `z = 1.08 m`), MuJoCo Menagerie 12-DOF `unitree_go2` driven by analytical leg-IK trotting + SportMode stabilization, simulated RealSense D435i depth raycasting, and live MuJoCo Studio Dear ImGui controls.
- **Jetson Orin ROS 2 Deployment Stack (`ros2_ws/src/go2_campus_nav/`)**: Ready-to-build `ament_python` ROS 2 Humble/Jazzy package integrating `realsense2_camera`, `rtabmap_ros`, `nav2`, `unitree_ros2` (`/api/sport/request` SportMode bridge with slew limiting, `0.25 s` command watchdog, and safe `BalanceStand` park), and campus browser dispatch.

---

## 1. Local Windows Simulation & Campus Dashboard

### Run Tests
```powershell
& "C:\Users\Asus F15\.venvs\mujoco-studio\Scripts\pytest.exe" tests -v
```

### Launch MuJoCo Studio + Campus Web Dashboard
```powershell
& "C:\Users\Asus F15\.venvs\mujoco-studio\Scripts\python.exe" `
  "C:\Users\Asus F15\.gemini\config\plugins\robotics\skills\mujoco-studio-sidecar\scripts\studiod.py" `
  --workspace_dir="c:\Users\Asus F15\Desktop\Robotics"
```

- **3D Viewer:** Open `[MuJoCo Studio](sidecar://robotics/mujoco_studio/)` in Antigravity and use the **Go2 Campus Navigator** panel to pick Point A and Point B and click **Dispatch Point A -> Point B**.
- **Web Dispatch Dashboard:** Open `http://127.0.0.1:8090` in any browser to view live Floor 1 / Floor 2 maps, D435i depth stream, and send Point A -> Point B missions or E-STOP commands.

---

## 2. Deploying to the Physical Unitree Go2 Edu (Jetson Orin)

### Step A: Provision Jetson Orin & Build ROS 2 Workspace
Copy this repository onto the Go2 Edu's onboard Jetson Orin (Ubuntu 22.04 / ROS 2 Humble or Jazzy), then run:
```bash
chmod +x ros2_ws/src/go2_campus_nav/scripts/setup_jetson_orin.sh
./ros2_ws/src/go2_campus_nav/scripts/setup_jetson_orin.sh
```

Configure CycloneDDS for the Go2 internal Ethernet link (`eth0`):
```bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$PWD/ros2_ws/src/go2_campus_nav/config/cyclonedds.xml
source ros2_ws/install/setup.bash
```

### Step B: Record Multi-Floor 3D Map (RTAB-Map + RealSense D435i)
1. Launch mapping mode:
   ```bash
   ros2 launch go2_campus_nav mapping_multifloor.launch.py
   ```
2. Walk the Go2 manually with the handheld controller through Floor 1 corridors, up/down ramps or stairs, and across Floor 2 rooms, closing loops so RTAB-Map anchors drift (`~/.ros/rtabmap.db`).
3. Measure the `(x, y, z, yaw_rad)` coordinates of each campus landmark and connector endpoint in the saved `map` frame and update `config/campus_landmarks.yaml`.

### Step C: Launch Autonomous Point-A to Point-B Campus Navigation
```bash
ros2 launch go2_campus_nav campus_navigation.launch.py database_path:=$HOME/.ros/rtabmap.db
```
Open `http://<JETSON_IP>:8090` from a laptop or phone on the campus Wi-Fi network, select **Point A** and **Point B**, and click **Dispatch Go2**. Keep the hardware RC controller nearby for physical override at all times during initial campus trials.
