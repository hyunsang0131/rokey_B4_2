#!/bin/bash
# RL 인식 컨테이너(yolo-detection-rl) 만들기·빌드 (2026-12-03 통합, 이 노트북용). 한 번만 하면 됨.
#   이미지: 손동작 비전과 같은 yolo-detection-snap:1130 (ultralytics·ROS jazzy·colcon 있음)
#   코드: 이 작업공간 src/cobot2/yolo_container (assist_yolo, od_msg) → /ros2_ws/src
#   모델: merged_v2 best.pt (손동작 비전과 같은 파일) → /yolo_train/merged_v2/best.pt
# 다시 빌드만: scripts/rl_vision_container.sh build
# GPU(RTX) 사용: 기본 끔 (RL 결과 바뀌지 않게). 켜려면 GPU=1 (12-03: CPU 682 ms → GPU 7 ms / 장)
set -e
NAME=${NAME:-yolo-detection-rl}
IMAGE=${IMAGE:-yolo-detection-snap:1130}
WS=$(cd "$(dirname "$0")/.." && pwd)
GPU=${GPU:-0}
MODEL_DIR=${MODEL_DIR:-$HOME/data/vision_ultra/Real_Ultra_Choijong/cobot2_tableware_vision_v23/runs/merged_v2/weights}
[ -f "$MODEL_DIR/best.pt" ] || { echo "모델 없음: $MODEL_DIR/best.pt (MODEL_DIR=... 로 지정)"; exit 1; }
if [ "$1" != build ] && ! docker inspect "$NAME" >/dev/null 2>&1; then
  docker run -d --name "$NAME" --network host --ipc host $([ "$GPU" = 1 ] && echo --gpus all) \
    -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-80}" -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    -e CYCLONEDDS_URI=file:///cyclonedds.xml -v "$HOME/.config/cyclonedds/cyclonedds.xml:/cyclonedds.xml:ro" \
    -v "$WS/src/cobot2/yolo_container:/ros2_ws/src" -v "$MODEL_DIR:/yolo_train/merged_v2:ro" \
    "$IMAGE" sleep infinity
fi
if [ "$GPU" = 1 ] && [ -z "$(docker inspect -f '{{.HostConfig.DeviceRequests}}' "$NAME" | grep -i gpu)" ]; then
  echo "[주의] $NAME 은 GPU 없이 만들어져 CPU 로 인식해요. GPU 로 바꾸려면: docker rm -f $NAME && $0"
fi
docker start "$NAME" >/dev/null
docker exec "$NAME" bash -lc "cd /ros2_ws && source /opt/ros/jazzy/setup.bash && \
  colcon build --packages-select od_msg assist_yolo 2>&1 | tail -3; exit \${PIPESTATUS[0]}"
echo "준비됨: $NAME (ROS_DOMAIN_ID 는 만들 때 값으로 고정 — 바꾸려면 docker rm -f $NAME 후 다시)"
