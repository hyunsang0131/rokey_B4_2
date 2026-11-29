# Eye-in-hand Hand-Eye Calibration (M0609 / RealSense D435i / ROS 2 Jazzy)

## What this is
- Fixed **5x7 ChArUco board** with 30 mm squares, 22 mm markers, `DICT_4X4_50`.
- A4 PDF print at **100% actual scale**. Check printed square with a ruler. Fix to rigid plane.
- A **read-only** ROS2 camera/robot-pose collector; NO robot control commands.
- OpenCV `calibrateHandEye` calculator with withheld-pose fixed-board repeatability check.

### Prerequisites
- ROS 2 Jazzy environment with `rclpy`, `sensor_msgs`, `tf2_ros`.
- OpenCV 4.6 or newer with `cv2.aruco` and `cv2.calibrateHandEye`; `numpy`. The collector auto-selects 4.6 legacy detectMarkers + interpolateCornersCharuco or newer CharucoDetector + matchImagePoints. No pip upgrade needed on the ROS host.
- For PDF generation: `reportlab`, `Pillow`. Pre-generated PDF is included, so generating it again is optional.
- Preview GUI needs `DISPLAY` (normally use **Ubuntu host**, not headless Docker).
- Robot's **true BASE -> chosen TCP** pose is available either from TF or the pose-file adapter.

Check:
```bash
python3 - <<'PY'
import cv2
print(cv2.__version__)
print('CharucoBoard:', hasattr(cv2.aruco, 'CharucoBoard'))
print('Modern CharucoDetector:', hasattr(cv2.aruco, 'CharucoDetector'))
print('Legacy detect+interpolate:', hasattr(cv2.aruco, 'detectMarkers') and hasattr(cv2.aruco, 'interpolateCornersCharuco'))
print('calibrateHandEye:', hasattr(cv2, 'calibrateHandEye'))
import rclpy
print('rclpy OK')
PY
```

## 1. Print and fix ChArUco
`calibration/charuco_A4_5x7_30mm_22mm.pdf` -> print actual size / 100%, no Fit-To-Page. Keep board fixed throughout all captures.

## 2. Start RealSense
On Ubuntu host:
```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
ros2 launch realsense2_camera rs_launch.py enable_color:=true enable_depth:=true align_depth.enable:=true enable_sync:=true
```
If camera already running, don't relaunch.

## 3. Obtain BASE -> TCP pose
**Option A (preferred)**: Robot state available in TF. Verify:
```bash
ros2 run tf2_tools view_frames
ros2 run tf2_ros tf2_echo base_link YOUR_ACTUAL_TCP_FRAME
```
Do not guess TCP frame ID. If your robot driver has no TF publisher, you must first bridge actual TCP pose to TF or use Option B.

**Option B**: Pose-file adapter. A separate, authorized robot state reader must overwrite the JSON file on each stationary robot pose, **before** pressing `s`. File format illustrated in `calibration/tcp_pose_example.json` with true 4x4 BASE->TCP transform in **meters** and actual frames. The included sample JSON is a TEMPLATE, NOT a valid robot pose. A simple source is the Doosan driver `get_current_posx(DR_BASE)` for XYZ (mm / 1000), and `get_current_rotm(DR_BASE)` for rotation; do not mix robot TCP and flange frames. Use only available read-only state interfaces of your task_manager/robot_io design. If you cannot get a valid pose, do not claim calibration is completed.

## 4. Capture (Ubuntu host, camera+robot on and stopped)
```bash
cd ~/corecode/yolo_train/cobot2_tableware_vision_v23/handeye_m0609_realsense
python3 calibration/capture_handeye.py \
  --tool-frame YOUR_ACTUAL_TCP_FRAME \
  --out calibration/samples
```
If pose JSON is available, append:
```bash
  --pose-file /path/to/current_tcp.json
```
A window appears. `s` saves an image + detected board pose + true robot TCP pose, `q` quits. The program REJECTS samples without a robot pose; board detection preview still works. Take **20-30 distinct stopped poses**, changing orientation as well as translation; ensure no collisions or loss of board. Use a pose frame matching the transform published by the robot interface. Never move robot while saving.

Capture needs at least 10 visible ChArUco corners and PnP reprojection error <2.5px; these are initial thresholds. Do not infer from a successful PnP that absolute extrinsics are already accurate.

## 5. Solve
```bash
python3 calibration/solve_handeye.py \
  --samples calibration/samples \
  --output calibration/handeye_result.json
```
Compute and inspect `T_tool_camera_optical`. This maps camera optical coordinates (image header) to tool coordinates; the solver reports **fixed-board repeatability** on held-out poses, not independent absolute BASE accuracy. Verify with a known physical reference point after solving.

## 6. Integrate TF carefully
The solver transforms `tool_frame` -> `camera_color_optical_frame`, but **RealSense typically already publishes `camera_link` -> `camera_color_optical_frame`**. DO NOT add a competing parent to the optical frame.
1. Query existing `camera_link` -> `camera_color_optical_frame`.
2. Calculate `T_tool_camera_link = T_tool_camera_optical @ inv(T_camera_link_camera_optical)`.
3. Publish only `tool_frame` -> `camera_link` as static TF, and ensure robot publishes dynamic `base_link` -> `tool_frame`.
4. Verify `ros2 run tf2_ros tf2_echo base_link camera_color_optical_frame` and then `/assist/perception/depth_scene_json` `tf_available=true`, `base_xyz_m != null` at image timestamp.
5. Verify transformed XYZ against independently measured target points at various poses. **NO robot motion until verified.**

## Notes
- `calibrateHandEye` requires a fixed board, a rigid wrist camera mount, accurate board geometry, and adequate rotation diversity. Board movement ruins the solve.
- Doosan `get_current_posx` positions generally use mm, while TF / these files use meters. Rotations must be actual rotation matrices; DO NOT treat Doosan Rx,Ry,Rz as XYZ Euler angles.
- Capturing while CPU training may reduce RGB framerate; reduce camera FPS if necessary, but don't sample robot in motion.
- `tf_available:false` with no robot TF does **not** indicate depth-fusion failure.

## Compatibility note
If Ubuntu host says `OpenCV 4.6.0` and `CharucoDetector: False`, that is expected and supported by this patched version. Use `--tool-frame` with the real TF tool name; for a **detection-only preview before the robot connects**, any nonempty placeholder such as `--tool-frame not_connected_yet` starts the GUI, but pressing `s` will reject a calibration sample without matching robot pose. Do NOT run `sudo pip install` or overwrite ROS-system OpenCV solely to get `CharucoDetector`.
