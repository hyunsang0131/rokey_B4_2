#!/bin/bash
# 멈추고 지우기 (DB 파일은 호스트 폴더에 그대로 남음). 이 컨테이너만 건드림
NAME=${NAME:-assist-world-db}
docker rm -f "$NAME" 2>/dev/null && echo "정지·삭제: $NAME" || echo "$NAME 없음"
