#!/bin/bash
# 컨테이너 안에서 단위 시험 (임시 DB 만 씀, 호스트 파일 안 건드림)
cd "$(dirname "$0")"
docker run --rm --network none "${IMAGE:-assist-world-db:jazzy}" test
