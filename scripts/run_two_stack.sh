#!/bin/bash
# 실물 통합 (2026-12-03): 손동작 스택 + 지휘자 + RL 스택. 로봇 bringup(roboton)은 run_real.sh 처럼 따로.
#   scripts/run_two_stack.sh                 → 실제 동작
#   scripts/run_two_stack.sh dry             → 두 스택 모두 dry_run (로봇 안 움직임)
#   scripts/run_two_stack.sh move use_voice:=true start_phase:=MEAL   → launch 인자 그대로 넘김 (손동작 쪽)
# RL 작업공간: RL_WS (기본 ~/cobot2_rl_ws, 브랜치 integrate/rl-stack). dsr 패키지는 RL_UNDERLAY (기본 ~/cobot2_ws/install)
RL_WS=${RL_WS:-$HOME/cobot2_rl_ws}
RL_UNDERLAY=${RL_UNDERLAY:-$HOME/cobot2_ws/install}
GESTURE_WS=${GESTURE_WS:-$HOME/data/integ_1130/repo}
[ "$1" = dry ] || ~/data/integ_1130/preflight.sh || exit 1
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-80} RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=file://$HOME/.config/cyclonedds/cyclonedds.xml
[ -d /data/models/vosk ] || { export VOICE_WAKE_MODEL_PATH=${VOICE_WAKE_MODEL_PATH:-$HOME/data/models/vosk/vosk-model-small-ko-0.22}; export VOICE_WAKE_RECOVERY_MODEL_PATH=${VOICE_WAKE_RECOVERY_MODEL_PATH:-$HOME/data/models/vosk/vosk-model-small-en-us-0.15}; }
# 마이크: 시스템 기본 입력(PipeWire) 사용 → 에어팟 연결 시 에어팟, 아니면 노트북 마이크. 자동 선택(16 kHz 장치)은 노트북 내장 마이크를 직접 잡아 에어팟을 무시했음 (12-03)
export VOICE_MIC_DEVICE=${VOICE_MIC_DEVICE:-default}
mkdir -p ~/data/integ_1130/logs
STAMP=$(date +%m%d_%H%M%S)
LOG=~/data/integ_1130/logs/two_${STAMP}_${1:-move}.log
RLLOG=~/data/integ_1130/logs/rl_${STAMP}_${1:-move}.log
ln -sf $LOG ~/data/integ_1130/logs/latest.log; ln -sf $RLLOG ~/data/integ_1130/logs/latest_rl.log
ARG=""; RLARG=""
[ "$1" = dry ] && { ARG="dry_run:=true realsense:=false vision:=false"; RLARG="dry_run:=true"; }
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
EXTRA=$(printf '%s ' "$@" | tr ' ' '\n' | grep ':=' | tr '\n' ' ')
# RL 스택: 별도 셸 (RL 작업공간의 assist_arm 이 손동작 쪽 assist_arm 을 가리지 않게 따로 source)
bash -c "source /opt/ros/jazzy/setup.bash; source $RL_UNDERLAY/setup.bash; source $RL_WS/install/setup.bash; \
         exec ros2 launch assist_arm rl_stack.launch.py $RLARG" > $RLLOG 2>&1 &
RLPID=$!
trap 'kill -INT $RLPID 2>/dev/null; wait $RLPID 2>/dev/null' EXIT
tail -F $RLLOG 2>/dev/null | grep --line-buffered -E "\[rl_task_manager\]: \[(RL|안내|STATE)" \
  | sed -u -E 's/^\[[a-z_]+-[0-9]+\] .*\[rl_task_manager\]: /RL /' &
echo "[실행] 손동작 로그: $LOG"
echo "[실행] RL 로그:     $RLLOG"
source /opt/ros/jazzy/setup.bash
[ -f ~/ws_cobot_pjt/ws_dsr/install/setup.bash ] && source ~/ws_cobot_pjt/ws_dsr/install/setup.bash
source $GESTURE_WS/install/setup.bash
ros2 launch assist_conductor two_stack.launch.py $ARG $MPARG $EXTRA 2>&1 | tee -i $LOG \
  | grep --line-buffered -E "\[task_manager\]|\[conductor\]|\[request_router\]|\[voice_gate\]|SAFETY|장면 없음" \
  | grep --line-buffered -vE "^\[special_task_manager-[0-9]+\] (_robot|Start opening|A motion)" \
  | sed -u -E 's/^\[[a-z_]+-[0-9]+\] \[(INFO|WARN|ERROR)\] \[[0-9]+\.[0-9]+\] \[([a-z_]+)\]: /\1 /; s/^INFO //'
