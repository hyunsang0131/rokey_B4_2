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
# 마이크: 시스템 기본 입력(PipeWire) 사용 → 에어팟 연결 시 에어팟, 아니면 노트북 마이크. 자동 선택(16 kHz 장치)은 노트북 내장 마이크를 직접 잡아 에어팟을 무시했음 (12-03)
export VOICE_MIC_DEVICE=${VOICE_MIC_DEVICE:-default}
mkdir -p ~/data/integ_1130/logs
LOG=~/data/integ_1130/logs/real_$(date +%m%d_%H%M%S)_${1:-move}.log
ln -sf $LOG ~/data/integ_1130/logs/latest.log
ARG=""
[ "$1" = dry ] && ARG="dry_run:=true"
# 12-03: 손 인식은 ho 노트북과 같은 mediapipe 1.2.3(Tasks API) venv 파이썬으로.
#   0.10.21(legacy API)은 왼손/오른손 판정이 Tasks 와 정반대 → 손동작 특징이 좌우로 뒤집혀 손바닥(휴지)↔손등(닦기)이 바뀜
MP_VENV=${ASSIST_MP_VENV:-$HOME/venvs/assist_mp12}
if [ -x $MP_VENV/bin/python ] && $MP_VENV/bin/python -c "import mediapipe as m,sys; sys.exit(hasattr(m,'solutions'))" 2>/dev/null; then
  MPARG="mp_python:=$MP_VENV/bin/python"; echo "[실행] 손 인식은 $MP_VENV 파이썬으로 (mediapipe Tasks API)"
else
  echo "[경고] $MP_VENV 에 mediapipe 1.x(Tasks API)가 없어요 → 손바닥/손등이 뒤바뀔 수 있음"
  echo "       python3 -m venv --system-site-packages ~/venvs/assist_mp12 && ~/venvs/assist_mp12/bin/pip install mediapipe==1.2.3 'numpy<2'"
fi
# 12-03: 비전 노드에 pts_cam_m(마스크 3D 점) 패치가 없으면 매직블록 방향(짧은 쪽 집기)·그릇 테두리 중심 보정이 안 됨
RIMV3=$HOME/data/vision_ultra/Real_Ultra_Choijong/cobot2_tableware_vision_v23/ros_debug/tableware_seg_depth_rim_v3.py
grep -q pts_cam_m $RIMV3 2>/dev/null || echo "[경고] 비전 rim_v3 에 pts_cam_m 패치 없음 → cp $(dirname $(dirname $(readlink -f $0)))/vision/tableware_seg_depth_rim_v3.py $RIMV3"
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
