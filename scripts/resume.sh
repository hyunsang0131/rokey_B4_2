#!/bin/bash
# 안전 정지(엄지척·생존신호 등) 뒤 이어서 하기 — 사람이 주변 확인한 뒤 직접 실행
#   ./resume.sh          → 정지 해제 + 다시 관찰 자세로 (들고 있으면 임시 자리에 복구)
#   ./resume.sh scan     → 정지 해제 + 처음 스캔부터 다시
source /opt/ros/jazzy/setup.bash
source ~/data/integ_1130/repo/install/setup.bash
export ROS_DOMAIN_ID=80 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=file://$HOME/.config/cyclonedds/cyclonedds.xml
echo "[이어서] 안전 정지 해제"
ros2 service call /safety/reset std_srvs/srv/Trigger | tail -1
sleep 1
echo "[이어서] 다시 관찰 자세로 (resume)"
ros2 topic pub --once /assist/request assist_arm_msgs/msg/TaskRequest "{task: resume, args: '{}', source: manual}" >/dev/null
if [ "$1" = scan ]; then
  sleep 3
  echo "[이어서] 스캔 다시"
  ros2 topic pub --once /assist/request assist_arm_msgs/msg/TaskRequest "{task: scan_all, args: '{}', source: manual}" >/dev/null
fi
echo "[이어서] 보냄 — run_real.sh 터미널에서 진행 확인"
