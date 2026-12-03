#!/bin/bash
# 실물 실행 전 점검 (run_real.sh 가 먼저 부름). 문제 있으면 이유를 말하고 멈춘다.
#   ./preflight.sh        → 점검만
ok=1
say() { echo "[점검] $*"; }
bad() { echo "[점검 실패] $*"; ok=0; }

# 1. 로봇 연결 + bringup
ping -c1 -W1 192.168.1.100 >/dev/null && say "로봇 192.168.1.100 연결 OK" || bad "로봇에 연결 안 됨 (랜선·전원 확인)"
pgrep -f "m0609_rg2_bringup bringup.launch.p[y] mode:=real" >/dev/null && say "roboton(bringup) 실행 중 OK" || bad "roboton 이 안 켜져 있음 → 터미널 1 에서 roboton"

# 2. RealSense
lsusb | grep -q "8086:0b" && say "RealSense 연결 OK" || bad "RealSense USB 안 보임"
pgrep -f "rs_launch.p[y]|realsense2_camera_nod[e]" >/dev/null && bad "RealSense 가 따로 켜져 있음 (realsense 명령·카메라 화면) → 끄기. launch 안에서 켬"

# 3. 중복 실행 / 시뮬 찌꺼기
pgrep -f "real_gesture.launch.p[y]" >/dev/null && bad "이미 real_gesture 가 실행 중 → 먼저 끄기 (Ctrl+C)"
pgrep -f "special_task_manage[r]|lib/assist_arm/task_manage[r]" >/dev/null && bad "다른 실행기(task_manager) 가 떠 있음 → 끄기"
pgrep -f "real_gesture.launch.p[y]" >/dev/null || { docker ps --format '{{.Names}}' | grep -q "^vision-final$" && { docker rm -f vision-final >/dev/null 2>&1; say "남은 비전 컨테이너 정리"; }; }   # 실행 중이면 절대 안 건드림
docker ps --format '{{.Names}}' | grep -q dsr01_emulator && { docker stop dsr01_emulator >/dev/null 2>&1; say "시뮬 에뮬레이터 정리 (CPU 확보)"; }

# 4. 디스크
disk=/data; [ -d /data ] || disk=$HOME      # 형님 노트북은 /data, 다른 노트북은 홈
avail=$(df --output=avail -m $disk | tail -1); [ "$avail" -gt 2000 ] && say "디스크 여유 ${avail} MB OK" || bad "디스크 여유 부족 (${avail} MB)"

[ $ok = 1 ] && { say "모두 OK → 시작"; exit 0; } || { echo "[점검] 위 문제를 고친 뒤 다시 실행하세요"; exit 1; }
