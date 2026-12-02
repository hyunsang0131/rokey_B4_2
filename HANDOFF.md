# 인수인계 (HANDOFF) — 2026-12-02 19시, 다음 Claude 에게

형님(호연)의 손 상호작용 식탁 보조 로봇. 이 문서와 같은 폴더의 `README.md`(전체 구조·흐름·파라미터·좌표·안전·트러블슈팅)를 먼저 끝까지 읽고 시작하세요.
코드는 GitHub `hyunsang0131/rokey_B4_2` 브랜치 **`ho_final`**, 노트북 작업본은 `~/data/integ_1130/repo` (브랜치 `ho1-gesture-v3`, origin = 로컬 `~/cobot2_ws`).

---

## 0. 지금 상태 한 줄
물 따르기·휴지·닦기·시작 스캔·안전 정지는 실물 완료. **남은 것은 콕(point1) → 두 손가락(point2) 그릇 옮기기 실물 확인 하나** (12-02 18:4x 새 흐름 `move_look.py`, 커밋 2e9a1ee, 실물 시험 전).

## 1. 형님 규칙 (꼭)
- 안전 최우선. 로봇은 사람과 닿지 않음. 형님이 로봇을 돌리고 있을 수 있으니 **실행 중에는 로그만 읽기** — `run_real.sh`·`preflight.sh`·docker stop/rm·프로세스 kill·RealSense 따로 켜기 금지. 빌드도 run_real 이 꺼져 있을 때만 (`pgrep -f "real_gesture.launch.p[y]"` 로 확인; install 을 덮어씀).
- **재설치·충돌을 매우 싫어함**: 기존 코드 폴더 옮기지 말 것, 전역 설치 금지, 되돌릴 수 있는 추가 방식으로.
- 팀원(현상 님) 파일은 고치지 않음 → `assist_special` 에서 상속·덮어쓰기(`special_task_manager.py`)로. 상엽 님 음성 코드 건드리지 않음.
- **git push 는 형님이 요청할 때만**, 형님 브랜치(`ho_final` 등 ho*)에만. main·남의 브랜치 금지, force push 금지.
- 그리퍼: 휴지만 활짝, 나머지는 좁게(30 mm) 열고 잡고, 놓을 때도 살살 내려 좁게만 벌린 뒤 위로. 위에서 누르지 않기.
- 이동: 홈 가기 전 높이 먼저, 몸통 크게 돌 땐 홈 경유(케이블 꼬임), 노란 선반은 1축 마이너스(−y) 쪽으로 돎. 물 든 컵·물통은 기울이지 않음.
- 시험은 늘 실물(`dry_run` 안 씀, 시뮬은 형님이 원할 때만). 펜던트 TCP 는 늘 `GripperDA_v1`(플랜지 +174).
- 형님이 말한 개선은 지침 위반·애매하지 않으면 바로 구현하고 결과 보고 (단 push·되돌릴 수 없는 일은 물어보기).
- 답은 한국어, 짧게, 결과 먼저.

## 2. 환경
| 항목 | 값 |
|---|---|
| 노트북 | Ubuntu 24.04, ROS 2 Jazzy, Python 3.12 시스템(venv 없음), GPU 없음(CPU) |
| DDS | `ROS_DOMAIN_ID=80`, `rmw_cyclonedds_cpp`, `CYCLONEDDS_URI=file://$HOME/.config/cyclonedds/cyclonedds.xml` (lo 전용) |
| 로봇 | Doosan M0609 192.168.1.100, `roboton` 별칭 = ws_dsr source + `m0609_rg2_bringup mode:=real` |
| 그리퍼 | OnRobot RG2, Modbus 192.168.1.1:502 (`robot_control.onrobot.RG`) |
| 카메라 | 손목 RealSense D435i, launch 안에서 켬 (640×480 15fps) |
| 비전 | 도커 이미지 `yolo-detection-snap:1130`, 코드 `~/data/vision_ultra/Real_Ultra_Choijong/cobot2_tableware_vision_v23/ros_debug/tableware_seg_depth_rim_v3.py` (+ `pts_cam_m` 패치 = `vision/rim_v3_pts.diff`), 모델 `runs/merged_v2/weights/best.pt` (저장소에 없음, 노트북에만) |
| 디스크 | 큰 파일은 `~/data` (= /data/lee, 별도 파티션), docker data-root /data/docker |
| DB | `~/data/assist_arm/world_state.db` (형님), `assist_arm.db` (현상 님, 읽기만) |
| 손동작 모델 | `~/data/assist_arm/models/gesture_static_rs.joblib`, `gesture_seq_rs.onnx` (+labels), MediaPipe `hand_landmarker.task` |

## 3. 실행·빌드·시험
```bash
# 터미널 1
roboton            # → 펜던트: 자동 모드, TCP GripperDA_v1 적용
# 터미널 2
~/data/integ_1130/run_real.sh          # 시작 스캔 포함 / noscan: 지난 스캔(logs/last_scan.json) / dry
~/data/integ_1130/resume.sh [scan]     # 안전 정지 뒤 이어서
~/data/integ_1130/gripper.sh width 75  # run_real 안 돌 때만 그리퍼 수동
# 빌드 (run_real 꺼져 있을 때, ws_dsr 안 섞인 셸)
cd ~/data/integ_1130/repo && ../cleanenv.sh "colcon build --packages-select assist_special assist_arm assist_world"
../cleanenv.sh "cd src/cobot2/assist_special && python3 -m pytest -q -p no:cacheprovider test"   # 31 passed (12-02)
```
- 로그: `~/data/integ_1130/logs/real_<시각>_<모드>.log`, `latest.log`. 터미널에는 `[task_manager]`·`[request_router]`·`SAFETY` 만.
- 손동작 없이 작업 보내기(실물 움직임!): `ros2 topic pub --once /assist/request assist_arm_msgs/msg/TaskRequest "{task: pour_water, source: test, args: '{}'}"`
- 컨트롤러 IK 만 물어보기(안 움직임): `/dsr01/dsr_controller2/motion/ikin` (roboton 켜져 있어야 함).

## 4. 오늘(12-02) 커밋과 이유 — 자세한 표는 README 13절
오전: 물 따르기 120°, 물통 몸통+목 원, 휴지 seg 중심, 손동작 자리에 놓기, 닦기 최소 45×30, 노란 선반 yellow_close 자세, 얼룩 찾기 끔.
오후: 62ab48f(p1 재교시·윗면 z 따라 잡기) → 35ea2b9(물통 130) → f99582b(놓기 안전회로 대응·RG2 상태 로그) → d6474f7(grasp_back 15) → 04afb64(든 직후 depth 로 축·입구 측정) → f096d05/138e6ad(입구 목표 [7,7]) → cfa160b(그릇 살살 놓기) → f41dbd0(재투영 생략·고정 반지름) → 2476f64(집기 직전 다시 보기) → 2e9a1ee(콕 옮기기 새 흐름).

## 5. 다음 할 일 (순서대로)
1. **콕 옮기기 실물 시험** (`./run_real.sh noscan` → 검지 콕 1 s → 10 s 안 두 손가락 1 s). 로그 `[인식] 고른 그릇 위`, `옮길 자리 위`, `[옮기기]` 확인.
   - 두 보기 자세 IK 미확인 (roboton 꺼져 있었음). 안 닿으면 로봇은 안 움직이고 "…위로 갈 수 없어요" 후 멈춤 → `scan.grasp_refine_view.camera_above_mm` 를 낮추거나(최소 ~300, D435i 최소 깊이 280) euler 조정.
   - 못 잡으면: 로그의 고른 그릇 좌표와 `테두리 맞춤 … (r …, fixed_r/free)` 를 비교. 그릇 종류 오인식이면 반지름이 틀림.
2. 현상 님 RL 연동 (파일이 오면): ① 진짜 `assist_arm/execution/planner_policy.py` ② `assist_arm/policies/*.npz` + 빌드 ③ `real_gesture.launch.py` 의 `'planner_mode': 'rule'` → `'rl'` ④ launch env `SPECIAL_SEAT_CONFIRM_ONLY=false`. (V 정리·세 손가락 세팅이 RL, move_dish 는 RL 안 씀)
3. 확인 필요: 웹캠 호모그래피 `~/data/assist_arm/pointer_calibration.yaml` 없음 → 이동 중 손 근접 일시정지 데이터 없음(웹캠 엄지척·펜던트 비상정지만). 옆 선반 철 프레임 높이 150 vs 250 (코드는 250 기준).
4. 현상 님 docs/env-robot-spec `9b47bcc` 의 나머지(놓기 쥔 방향 돌리기, release_then_lift, 관절 한계, 새 자리 좌표)는 형님 결정 전엔 가져오지 않음.

## 6. 자주 나는 문제
| 증상 | 해결 |
|---|---|
| `TCP 불일치: 현재 ''` | 펜던트에서 TCP GripperDA_v1 적용, 자동 모드 → run_real 다시 |
| 물통 놓을 때 그리퍼 안 열림 | 로그 `그리퍼 안 열림 … 상태 {...}` — safety_circ 면 물통이 손가락 안쪽 링크에 눌림 → `taught_bottle.grasp_back_mm` 조정. 수동: 펜던트로 툴 −Z 5 mm → `gripper.sh width 75` → 안 되면 툴 전원 껐다 켜기 |
| 따를 때 물이 빗나감 | `[동작] 물통 측정(depth)` 값 확인 → `pour.yellow.pour_target_offset_mm [로봇 쪽, 물통 쪽]` 조정 |
| `SAFETY STOP: heartbeat:task_manager` | CPU 부하 → `resume.sh`, 에뮬레이터·카메라 화면 끄기 |
| 그릇 빈손 | 집기 직전 다시 보기 로그 확인, 테두리 맞춤 반지름 확인 |
| 손동작 안 먹음 | `OBSERVING` 상태(손 관찰 자세)에서만 인식 |

## 7. 파일 지도 (ho_final 브랜치)
- `src/` — 전체 ROS 패키지 (integ_1130/repo/src 그대로). 핵심: `src/cobot2/assist_special/` (실행기·특수 동작·스캔·move_look), `assist_special/config/special_skills.yaml` (모든 설정)
- `scripts/` — run_real.sh, preflight.sh, resume.sh, gripper.sh, cleanenv.sh, seg_view.sh/.py, camera_only.sh, camera_view.py, tools/
- `vision/` — 비전 노드 rim_v3 사본과 pts 패치 (실행은 노트북 `~/data/vision_ultra` 경로를 씀)
- `assist_world_docker/` — DB 컨테이너 묶음 (선택, run_real 과 동시에 켜지 말 것)
- `docs/HANDOFF_GEMINI.md` — 12-01 이전 인수인계 (오래됨, 참고만)
