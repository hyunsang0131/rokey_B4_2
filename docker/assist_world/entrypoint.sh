#!/bin/bash
# 컨테이너 시작 스크립트: ROS 환경을 켜고 명령을 실행
set -e
source /opt/ros/jazzy/setup.bash
source /ws/install/setup.bash
CFG=/ws/install/assist_world/share/assist_world/config/world_bridge.yaml
LAYOUT=${LAYOUT_PATH:-/cfg/assist_arm/table_layout.yaml}
case "$1" in
  bridge)   # 기본: world_bridge 노드 실행
    [ -f "$LAYOUT" ] || { echo "[오류] table_layout.yaml 이 없음: $LAYOUT"; exit 1; }
    exec ros2 run assist_world world_bridge --ros-args --params-file "$CFG" -p layout_path:="$LAYOUT" ;;
  show)     # DB 를 표로 보기
    exec ros2 run assist_world world_show ;;
  test)     # 단위 시험 (ROS 없이, 임시 DB 로만)
    cd /ws/src/cobot2 && exec python3 -m pytest -q -p no:cacheprovider assist_world/test ;;
  *)        exec "$@" ;;
esac
