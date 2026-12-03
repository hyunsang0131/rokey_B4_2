# CLAUDE.md — cobot2 (손 상호작용 식탁 보조 로봇) / 통합 브랜치 `integrate/gesture-voice`

이 저장소(`hyunsang0131/rokey_B4_2`)를 다룰 때 먼저 읽을 것: `HANDOFF.md`(현장 규칙·상태), `README.md`(전체 구조·파라미터, 14절 = 음성 연동), 이 파일.

## 1. 한 줄 요약
Doosan M0609 + OnRobot RG2 + 손목 RealSense D435i. **손동작(gesture)이 메인**, 음성(voice)은 보조로 **"테이블 전체 세팅"·"전체 치우기" 두 명령만**. 둘 다 같은 `/assist/request` 로 하나의 실행기(`task_manager`)에 요청한다.

## 2. 브랜치·백업
| 이름 | 뜻 |
|---|---|
| `integrate/gesture-voice` | 통합 작업 브랜치 (ho_final 기준 + voice merge --no-ff) |
| `origin/ho_final` (726acc1a) | 비전·손동작 최종본 (12-02). 수정 금지 |
| `origin/feat/voice-stabilization` (e1d1162a) | 음성 안정화 + 사진 좌표 번호 상차림(12-03 12:51). 수정 금지. 0a4a22eb 까지 1차 merge, e1d1162a 를 2차 merge |
| `backup/ho_final-20261203`, `backup/voice-stabilization-20261203` + 같은 이름의 `backup-*` 태그 | 통합 전 백업 (로컬) |
| 태그 `backup-integrate-before-voice2-20261203` | 2차 merge 직전 통합 브랜치 |

두 브랜치는 **공통 조상이 없다**(ho_final = Initial commit 위 스냅샷). voice 의 실제 출발점 `4d6ec454`(feat/v2.2-planner-db)를 기준으로 파일마다 3-way 판정해 merge 했다 (merge 커밋 메시지 참고).
push 는 사람이 요청할 때만. force push·reset --hard·브랜치 삭제 금지.

## 3. 패키지 (`src/`)
| 패키지 | 층 | 역할 |
|---|---|---|
| `assist_arm` | 인식·해석·실행(팀) | `perception/hand_perception`(손), `intent/intent_node`(gesture_node·finger_pointer·request_router·claude_planner_node·voice_command_node), `safety/safety_monitor`, `execution/`(팀 TaskManager·skills·table_planner), `config/assist_arm.yaml` |
| `assist_special` | 실행 | `special_task_manager`(=노드 `task_manager`, 팀 TaskManager 상속 + 물 따르기·휴지·닦기·스캔·move_look), `launch/real_gesture.launch.py`(실물 한 번에), `config/special_skills.yaml` |
| `assist_voice` (통합에서 새로) | 인식(voice_bridge)·해석(voice_gate) | 음성 두 명령 → `/assist/request`. `config/voice_commands.yaml`(문구 매핑), `config/voice_gate.yaml`, `launch/voice.launch.py` |
| `assist_arm_msgs` | — | `TaskRequest`(task, args JSON, source, raw), `Gesture`, `HandTable` … |
| `assist_world` | — | world DB `world_state.db`, `world_bridge` (`/assist/world/objects` 에 seats 포함) |
| `od_msg`, `robot_control`, `dsr_msgs2`, `dsr_common2` | — | scene_bridge 서비스, RG2 Modbus, 두산 메시지 |
| `cobot2_hri`, `pick_and_place_*`, `voice_processing`, `rokey_cobot2`, `yolo_container/*` | — | 예전·팀 패키지. 실물 launch 에서 안 씀 |
| `voice_dev/` (ROS 패키지 아님) | 인식(음성) | 상엽 님 음성 파이프라인 (Vosk 호출어 '자비스', Silero VAD, OpenAI STT, 정지 감지, TTS). 루트 `.venv` 로 실행 |

## 4. 층 구조와 명령 경로
```
[인식층] hand_perception ─ /rs/landmarks, /rs/hand_table ─┐        voice_dev_bridge ─ /voice/stt_text ─┐  (시험 /voice/text_in)
[해석층] intent_node (gesture_node·finger_pointer·request_router)   voice_gate (두 명령·gesture 우선·신뢰도·확인)
              └── /assist/request  source=gesture/poke/combo ──┬── source=voice ──┘
[실행층]                                              task_manager → seat_setting / clear_all / pour_water …
```
- 입력 종류(voice/gesture)는 인식층에서 서로 다른 노드가 받는다. 해석층을 거친 뒤에는 `TaskRequest.source` 로 구분한다.
- 동작 로직은 **실행층 하나에만** 있다. 음성 쪽에 로봇 동작 코드를 만들지 말 것.
- 같은 작업 이름: `table_full_clear` → `clear_all {}` (V 와 같음).
- `table_full_setup` → `seat_setting {people_count: N, target_seats: [1..N]}` = 상엽 님 **번호 상차림** (e1d1162a).
  - 1명 → 1번, 2명 → 1·2번, 3명 → 1·2·3번. 인원을 안 말하면 "몇 명 준비할까요?" 를 묻는다.
  - 자리·식기 좌표는 실행기가 `assist_arm/config/table_layout.yaml` 의 `numbered_seating`(사진 환산 좌표)에서 읽는다. 음성 쪽에는 좌표가 없다.
  - `calibrated: false` 면 실물(`dry_run:=false`)에서 실행기가 "번호별 상차림 좌표를 먼저 보정해 주세요" 로 거부한다. 현장 실측 후 `true`.
  - 세 손가락 콕(`seat_setting {seats}`)은 그대로 자리 확인만 한다 (`SPECIAL_SEAT_CONFIRM_ONLY=true`). `seat_confirm_only` 는 seats 없이 people_count/target_seats 가 온 요청만 원래 seat_setting 으로 보내고 끝나면 쉬는 자세로 간다.
- `seat_setting`·`clear_all` 의 실제 동작은 현상 님 **RL 정책**으로 바뀔 예정이다(아직 없음). 음성은 요청만 보내므로 RL 이 들어와도 고칠 것이 없다.
  - 지금 번호 상차림은 규칙 순서(1번 자리 식기를 다 놓고 2번)로 놓는다 (`table_planner._next_set` numbered).
  - 지금 `clear_all` = 규칙 기반 정리(`planner_mode: rule`)라 **로봇이 움직인다**. 끝나면 세션을 마무리한다.

## 5. voice_gate 규칙 (`assist_voice/voice_gate.py`)
- gesture 우선
  - 확정 손동작이나 비음성 `/assist/request` 뒤 `gesture_priority_sec`(2.0) 동안 음성을 거부한다.
  - 콕 선택 중(`/assist/select_state` selected)이면 거부한다.
  - 음성이 일치해도 `voice_hold_sec`(0.5) 동안 기다리고, 그 사이 손동작이 오면 취소한다.
- 동작 중이면 거부한다. `/assist/state` 머리 단어가 `OBSERVING/IDLE/HOME` 이 아니면 해당하고, **큐에 쌓지 않는다**. 거부는 `/voice/gate_log` 와 노드 로그에 남긴다. 실행기(`TaskManager.on_request`)도 바쁘면 거부한다.
- 실행하지 않는 경우
  - 신뢰도(문구 일치 점수 × STT 신뢰도)가 `min_confidence`(0.75) 미만
  - 부정 표현(`negation_words`)이 들어 있음
  - 두 명령 점수 차가 `ambiguity_margin` 미만
  - 같은 명령이 3 s 안에 다시 들어옴
- `require_confirmation:=true` 면 `long_actions` 는 "…할까요?" 를 묻고, '네' 를 들은 뒤에만 실행한다(`confirm_timeout_sec` 8).
- 안전 단어("멈춰/정지/스톱")는 명령이 아니다. **안전 단어(`safety_words`)가 든 STT 문장만** `/voice/command` 로 넘기고(`forward_to_safety`), `safety_monitor` 가 기존대로 정지하거나 '계속' 으로 재개한다.
  - 다른 문장은 넘기지 않는다. e1d1162a 에서 `request_router` 가 `/voice/command` 를 다시 해석하게(식사 준비·다 먹었어 …) 바뀌어, 넘기면 같은 명령이 router 와 gate 에서 두 번 나간다.
- 마이크: e1d1162a 의 `voice.py` 는 voice_processing 호출어 + STT → `/voice/command` 원문이다(voice_dev 서브프로세스 아님). `voice_dev_bridge` 가 이걸 그대로 띄우고 launch 가 `/voice/stt_text` 로 remap 한다. `voice_dev/` 는 독립 시험용.
- `request_router` 의 `voice_legacy_routing` 은 e1d1162a 에서 없어졌다. router 는 `/voice/command` 를 해석하지만, use_voice 경로에서는 그 토픽에 안전 단어 문장만 오므로 음성 명령 입구는 voice_gate 하나다. (팀원 경로: intent_node 의 voice_command_node 를 켜면 router 가 "식사 준비" 를 받아 같은 `seat_setting {people_count, target_seats}` 를 낸다 — 마이크는 둘 중 하나만.)

## 6. 빌드·실행·시험
```bash
cd ~/cobot2_integrate_ws
scripts/cleanenv.sh "colcon build --symlink-install"          # ws_dsr 섞이지 않은 셸 (jazzy 만, ROS_DOMAIN_ID=177)
scripts/cleanenv.sh "cd src/cobot2/assist_special && python3 -m pytest -q -p no:cacheprovider test"   # 31 passed
scripts/cleanenv.sh "cd src/cobot2/assist_voice && python3 -m pytest -q -p no:cacheprovider test"     # 34 passed
# assist_arm 테스트는 10 failed / 71 passed
#   7개 = ho_final 에서도 똑같이 실패 (기존 문제, test_table_planner·test_executor 의 FakeTM 이 실행기보다 오래됨)
#   3개 = 팀원 test_numbered_seating_uses_photo_slots_in_order[1-3]: ho_final initial_inventory 의 U3·U6 가 빈 칸이라 시험 준비에서 IndexError

ros2 launch assist_special real_gesture.launch.py [use_voice:=true] [voice_mic:=false] [voice_confirm:=true] [voice_min_confidence:=0.8]
ros2 launch assist_voice voice.launch.py mic:=false            # 로봇·카메라 없이 gate 만
ros2 topic pub --once /voice/text_in std_msgs/msg/String "{data: '전체 세팅'}"
ros2 topic echo /assist/request ; ros2 topic echo /voice/gate_log
```
- `cleanenv.sh` 의 도메인은 177 이다. 로봇 쪽(`~/.bashrc`, 80)과 통신하지 않으므로 시험 중에 로봇이 움직이지 않는다. 실물은 HANDOFF 의 `run_real.sh` 를 쓴다.
- **로봇을 움직이는 명령**(`run_real.sh`, 실물 launch, 실행기가 떠 있는 상태에서 `/assist/request`·`/voice/text_in` 발행)은 사람에게 먼저 물어볼 것. HANDOFF 규칙: 실행 중에는 로그만 읽는다.

### 이 노트북(통합 노트북)에서 실물 실행 — 12-03 준비
HANDOFF 의 `~/data/integ_1130/...` 경로를 그대로 쓰도록 맞춰 둠.
- `~/data/integ_1130/repo` → `~/cobot2_integrate_ws` 심볼릭 링크, `run_real.sh`·`preflight.sh`·`resume.sh`·`gripper.sh` 등 → `repo/scripts/*` 링크, `logs/`
- 비전: `~/data/vision_ultra/Real_Ultra_Choijong` = origin/Final_model 의 Real_Ultra_Choijong + `runs/merged_v2/weights/best.pt`(md5 0e4026f3…, git 에 없음)
- 비전 이미지 `yolo-detection-snap:1130` = 이 노트북 `yolo-detection` 컨테이너를 docker commit (ultralytics 8.4.218, torch 2.11)
- bringup(roboton)은 `~/cobot2_ws` 의 m0609_rg2_bringup (`s; roboton`). dsr_msgs2 는 통합 ws 와 같음(확인)
- 마이크(use_voice + voice_mic)는 `src/cobot2/voice_processing/resource/.env` 에 `OPENAI_API_KEY` 가 있어야 함 (gitignore, 지금 없음)
```bash
# 터미널 1: s; roboton        터미널 2:
~/data/integ_1130/run_real.sh dry                                   # 로봇 안 움직임
~/data/integ_1130/run_real.sh dry use_voice:=true voice_mic:=false  # + 음성(텍스트 시험)
~/data/integ_1130/run_real.sh                                       # 실제 동작
```

### use_voice:=false 가 통합 전과 같은지 확인하는 법
1. launch 펼치기 비교(실행 안 함): OpaqueFunction 결과(노드·파라미터·env·docker cmd)를 ho_final 과 비교한다. 12-03 결과는 dry_run true/false 모두 **동일**하고, use_voice:=true 는 Include 1개만 추가된다.
2. 실행 그래프 비교: 도메인 177 에서 `ros2 run assist_arm intent_node --ros-args --params-file …/assist_arm.yaml` 을 통합 전후로 띄우고 `ros2 node list`, `ros2 topic list -t`, `ros2 node info` 를 diff 한다. 12-03 결과는 노드 5·토픽 26 동일, gesture 노드 pub/sub 동일.
   - 차이 ① 꺼져 있는 `voice_command_node` 가 `/assist/request` 발행자와 `/assist/announce`·`/assist/state` 구독을 가진다 (voice 브랜치 voice.py, enabled:false 라 발행 안 함).
   - 차이 ② `request_router` 파라미터 `voice_legacy_routing` 이 추가됐다.
3. 기능 확인: `/user/gesture` 에 확정 V·손바닥을 넣으면 `clear_all`·`bring_tissue` 가 나온다 (통합 전과 같음). 실물에서는 `dry_run:=true` 로 같은 비교를 한다.

## 7. 지켜야 할 것
- 기존 gesture 동작은 바꾸지 않는다. 손동작·실행기 코드(`assist_arm`, `assist_special`)를 고칠 일이 있으면 먼저 사람에게 묻는다.
- 팀원 파일(현상 님 `assist_arm` 실행기·planner, 상엽 님 `voice_dev`·`intent/voice.py`)은 고치지 않고 감싸거나 remap 한다(`voice_bridge` 처럼).
- 마이크는 하나만 쓴다: `intent_node` 안 `voice_command_node.enabled` 는 false 그대로 두고, 마이크는 `voice_dev_bridge` 만 연다.
- `.gitignore`: voice 의 모델·오디오 무시 규칙은 `voice_dev/` 로 한정했다(손동작 모델 `assist_arm/models/*.onnx`, YOLO `*.pt` 가 가려지지 않게).

## 8. 남은 이슈
- RL 정책 연동 전: 음성 "N명 준비"는 번호 상차림(규칙), "전체 치우기"는 규칙 기반 정리로 실제로 움직인다.
- 번호 상차림 좌표(`numbered_seating`)는 사진 환산 초깃값이고 `calibrated: false` 다 → 실물은 거부, `dry_run:=true` 만 된다. 현장 실측 후 true.
  - 12-03 확인(가짜 실행기, dry_run): 1→2→3번 순서로 사진 좌표에 놓는다. 단 1번 rice_bowl(310, -195)·2번 fork(228, 245)는 ho_final 의 임시 칸(temp) 금지 영역과 겹쳐 건너뛴다("일부는 임시 칸과 겹쳐 세팅하지 못했어요"). 실측 때 좌표를 옮기거나 temp 칸 위치를 확인할 것.
  - 3명 세팅은 숟가락·포크 3개씩 필요한데 ho_final 초기 재고는 U3·U6 가 비어 있다(2개씩).
- 마이크 실물 미검증: e1d1162a voice.py 는 `voice_processing` 패키지(호출어 + STT, `share/voice_processing/resource/.env` 의 `OPENAI_API_KEY`)를 쓴다. 없으면 브릿지가 로그를 남기고 음성만 꺼진다.
- `assist_arm` 테스트 7개 실패, `cobot2_hri` README 누락(문서만 추가함) — 둘 다 ho_final 기존 문제다.
- voice_dev 의 STT 는 숫자 신뢰도를 내지 않는다. 그래서 신뢰도는 문구 일치 점수다. `/voice/text_in` JSON `confidence` 로 STT 신뢰도를 흉내 낼 수 있다.
