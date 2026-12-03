#!/bin/bash
# 지금 바로 RL 정리(clear_all) 요청 — 손동작 V 대신 (12-03). 로봇이 움직임!
#   clear_now.sh          → 연습 모드면 practice_seats 자리, 아니면 세팅한 자리 정리
#   clear_now.sh 1,3      → 이 자리들을 세팅한 자리로 저장하고 정리
source /opt/ros/jazzy/setup.bash
source ${GESTURE_WS:-$HOME/data/integ_1130/repo}/install/setup.bash
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-80} RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=file://$HOME/.config/cyclonedds/cyclonedds.xml
ARGS='{}'
[[ "$1" =~ ^[0-9,]+$ ]] && ARGS="{\\\"target_seats\\\": [$1]}"
echo "[clear_now] clear_all $ARGS → /assist/request"
ros2 topic pub --once -w 1 /assist/request assist_arm_msgs/msg/TaskRequest "{task: clear_all, args: \"$ARGS\", source: cli, raw: clear_now}"
