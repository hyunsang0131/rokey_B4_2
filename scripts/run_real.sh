#!/bin/bash
# 실물: RealSense + Final_model 비전 + 손동작 + 실행기(특수 포함) + world DB. 로봇 bringup(roboton)은 따로.
#   ./run_real.sh            → 실제 동작 (기본, 12-01 형님: 앞으로 항상 실제로)
#   ./run_real.sh dry        → dry_run (로봇 안 움직임)
#   ./run_real.sh noscan     → 시작 스캔 안 하고 지난 스캔 결과로 (동작만 고쳐 가며 반복 시험)
#   ./run_real.sh move use_voice:=true   → launch 인자를 뒤에 붙이면 그대로 넘김 (dry use_voice:=true voice_mic:=false 등)
~/data/integ_1130/preflight.sh || exit 1          # 실행 전 점검 (로봇·bringup·RealSense·중복 실행)
source /opt/ros/jazzy/setup.bash
[ -f ~/ws_cobot_pjt/ws_dsr/install/setup.bash ] && source ~/ws_cobot_pjt/ws_dsr/install/setup.bash   # 형님 노트북만 (다른 노트북은 repo 의 dsr 패키지)
source ~/data/integ_1130/repo/install/setup.bash
export ROS_DOMAIN_ID=80 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=file://$HOME/.config/cyclonedds/cyclonedds.xml
# 자비스 호출어 Vosk 모델: 기본 /data/models/vosk, 없으면 ~/data/models/vosk (이 노트북)
[ -d /data/models/vosk ] || { export VOICE_WAKE_MODEL_PATH=${VOICE_WAKE_MODEL_PATH:-$HOME/data/models/vosk/vosk-model-small-ko-0.22}; export VOICE_WAKE_RECOVERY_MODEL_PATH=${VOICE_WAKE_RECOVERY_MODEL_PATH:-$HOME/data/models/vosk/vosk-model-small-en-us-0.15}; }
mkdir -p ~/data/integ_1130/logs
LOG=~/data/integ_1130/logs/real_$(date +%m%d_%H%M%S)_${1:-move}.log
ln -sf $LOG ~/data/integ_1130/logs/latest.log
ARG=""
[ "$1" = dry ] && ARG="dry_run:=true"
# 12-03: 시스템 protobuf 가 5 이상이면 mediapipe(0.10.21, protobuf 4)가 시스템 파이썬에서 안 뜸 → 손 인식만 venv 파이썬으로
MP_VENV=${ASSIST_MP_VENV:-$HOME/venvs/assist_mp}
if [ -x $MP_VENV/bin/python ] && python3 -c "import google.protobuf as p,sys; sys.exit(int(p.__version__.split('.')[0]) < 5)" 2>/dev/null; then
  MPARG="mp_python:=$MP_VENV/bin/python"; echo "[실행] 손 인식은 $MP_VENV 파이썬으로 (시스템 protobuf 5 이상)"
fi
EXTRA=$(printf '%s ' "$@" | tr ' ' '\n' | grep ':=' | tr '\n' ' ')   # 12-03: launch 인자 그대로 (예: use_voice:=true voice_mic:=false)
if [ "$1" = noscan ]; then          # 12-01 형님: 스캔 안 하고 지난 스캔 결과(logs/last_scan.json)로 동작만 다시 시험
  ARG="scan_on_start:=false"; export SPECIAL_REUSE_SCAN=1
  echo "[실행] 스캔 안 함 → 지난 스캔 결과 씀: $(python3 -c "import json;print(json.load(open('$HOME/data/integ_1130/logs/last_scan.json'))['time'])" 2>/dev/null || echo '없음 (작업 때 직접 봄)')"
fi
echo "[실행] 전체 로그: $LOG"
echo "[실행] 이 터미널에는 진행만 보여요: 상태·[동작]·찾음/못 찾음·[안내]·안전 정지"
# 전체는 파일로, 터미널에는 실행기·요청·안전만 짧게 (12-01 형님)
ros2 launch assist_special real_gesture.launch.py $ARG $MPARG $EXTRA 2>&1 | tee -i $LOG \
  | grep --line-buffered -E "\[task_manager\]|\[request_router\]|\[voice_gate\]|SAFETY|장면 없음" \
  | grep --line-buffered -vE "^\[special_task_manager-[0-9]+\] (_robot|Start opening|A motion)" \
  | sed -u -E 's/^\[[a-z_]+-[0-9]+\] \[(INFO|WARN|ERROR)\] \[[0-9]+\.[0-9]+\] \[([a-z_]+)\]: /\1 /; s/^INFO //'
