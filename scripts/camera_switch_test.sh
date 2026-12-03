#!/bin/bash
# 12-03: RealSense 해상도 바꾸기만 시험 (로봇 안 움직임). 실행 중인 손동작/RL 스택을 끈 뒤에.
#   지휘자와 같은 코드로 카메라를 640x480x15 로 켜고 → 1280x720x30 → 640x480x15 로 두 번 바꿔 본다.
source /opt/ros/jazzy/setup.bash
source $(dirname $(dirname $(readlink -f $0)))/install/setup.bash
export ROS_DOMAIN_ID=177 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
if pgrep -f realsense2_camera_node >/dev/null; then
  echo "[시험] RealSense 가 이미 켜져 있어요 (실행 중인 스택을 먼저 끄세요)"; exit 1
fi
python3 - <<'EOF'
import threading, time, rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from assist_conductor.conductor import Conductor
rclpy.init()
n = Conductor()
n.set_parameters([Parameter('pause_vision', value=False)])
ex = MultiThreadedExecutor(); ex.add_node(n)
threading.Thread(target=ex.spin, daemon=True).start()
try:
    time.sleep(1.0)
    while n.cam_info[2] == 0.0 and time.monotonic() < 25: time.sleep(0.5)
    print('[시험] 시작', n.cam_info[:2])
    for mode in ('rl', 'gesture', 'rl', 'gesture'):
        t = time.monotonic(); n.camera(mode)
        print(f'[시험] {mode}: {n.cam_info[0]}x{n.cam_info[1]} 깊이 {"OK" if n.depth_t > t else "없음"} ({time.monotonic() - t:.1f} s)')
finally:
    n._stop_camera(); ex.shutdown(); rclpy.try_shutdown()
EOF
