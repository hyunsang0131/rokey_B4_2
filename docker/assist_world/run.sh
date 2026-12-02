#!/bin/bash
# 컨테이너 실행 (백그라운드). 이미 있으면 지우고 새로 만든다 — 이 컨테이너(assist-world-db)만 건드림
set -e
NAME=${NAME:-assist-world-db}
IMAGE=${IMAGE:-assist-world-db:jazzy}
DATA_DIR=${DATA_DIR:-$HOME/data/assist_arm}                       # world_state.db 가 생기는 곳 (현상 님 assist_arm.db 도 여기)
LAYOUT_DIR=${LAYOUT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)/src/cobot2/assist_arm/config}   # table_layout.yaml 이 있는 폴더 (읽기 전용, 기본: 이 저장소)
DOMAIN=${ROS_DOMAIN_ID:-80}
DDS_XML=${DDS_XML:-$HOME/.config/cyclonedds/cyclonedds.xml}
[ -d "$DATA_DIR" ] || { echo "[오류] DATA_DIR 없음: $DATA_DIR"; exit 1; }
[ -f "$LAYOUT_DIR/table_layout.yaml" ] || { echo "[오류] $LAYOUT_DIR/table_layout.yaml 없음"; exit 1; }
[ -f "$DDS_XML" ] || { echo "[오류] CycloneDDS 설정 없음: $DDS_XML"; exit 1; }
if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then docker rm -f "$NAME" >/dev/null; fi
docker run -d --name "$NAME" \
  --network host \
  --user "$(id -u):$(id -g)" \
  -e ROS_DOMAIN_ID="$DOMAIN" \
  -e CYCLONEDDS_URI=file:///cfg/cyclonedds.xml \
  -v "$DDS_XML":/cfg/cyclonedds.xml:ro \
  -v "$LAYOUT_DIR":/cfg/assist_arm:ro \
  -v "$DATA_DIR":/home/ros/data/assist_arm \
  "$IMAGE" "${@:-bridge}"
echo "실행: $NAME (도메인 $DOMAIN, DB 폴더 $DATA_DIR)"
echo "로그 보기: docker logs -f $NAME"
