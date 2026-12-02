#!/bin/bash
# 이미지 만들기: SRC_REPO 의 assist_world + assist_arm(현상 님 코드, 읽기만) 을 복사해서 빌드
set -e
cd "$(dirname "$0")"
SRC_REPO=${SRC_REPO:-$(cd ../.. && pwd)}    # 기본: 이 저장소
IMAGE=${IMAGE:-assist-world-db:jazzy}
for p in assist_world assist_arm; do
  [ -d "$SRC_REPO/src/cobot2/$p" ] || { echo "[오류] $SRC_REPO/src/cobot2/$p 없음"; exit 1; }
done
rm -rf src && mkdir -p src/cobot2
for p in assist_world assist_arm; do
  rsync -a --exclude __pycache__ --exclude .pytest_cache "$SRC_REPO/src/cobot2/$p" src/cobot2/
done
echo "코드 출처: $SRC_REPO ($(git -C "$SRC_REPO" rev-parse --abbrev-ref HEAD 2>/dev/null) $(git -C "$SRC_REPO" rev-parse --short HEAD 2>/dev/null))" | tee src/SOURCE.txt
docker build -t "$IMAGE" .
