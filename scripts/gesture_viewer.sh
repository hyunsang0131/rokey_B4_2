#!/bin/bash
# 손동작 확인 화면 (실물과 같은 domain 80). RealSense 화면 + 손 관절 + 인식된 동작(확정이면 초록) + 콕 위치 + 요청 표시
#   scripts/gesture_viewer.sh              → 실물 실행 중 (로봇이 /assist/observing 을 보냄)
#   scripts/gesture_viewer.sh --observe    → 로봇 없이 RealSense 손 인식만 켜서 볼 때
source /opt/ros/jazzy/setup.bash
source ~/data/integ_1130/repo/install/setup.bash
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-80} RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=file://$HOME/.config/cyclonedds/cyclonedds.xml
exec python3 ~/data/integ_1130/repo/src/cobot2/assist_arm/tools/gesture_viewer.py "$@"
