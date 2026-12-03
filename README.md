# 손 상호작용 식탁 보조 로봇 — 통합 실행 README (ho_final)

- 작성일: **2026-12-02**
- 기준 코드: `~/data/integ_1130/repo` (브랜치 `ho1-gesture-v3`, HEAD `82e0a45`), 설정 `special_skills.yaml`·`assist_arm.yaml`·`table_layout.yaml`·`waypoints.yaml`
- 모든 숫자는 코드·설정에서 읽은 값입니다. 근거는 `파일:함수` 로 짧게 적었습니다. 예전 문서(HANDOFF_GEMINI.md 등)와 다르면 이 문서(=코드)가 맞습니다.
- 코드와 맞지 않는 부분, 아직 정해지지 않은 부분은 맨 끝 **12. 확인 필요** 에 모았습니다.

---

## 1. 개요와 전체 시나리오

Doosan M0609 + OnRobot RG2 + 손목 RealSense D435 로봇 팔이 사람 손동작을 보고 식탁 일을 돕습니다. 로봇은 사람 몸에 닿지 않습니다. 물건을 줄 때는 손 근처 식탁에 내려놓고 물러납니다.

- 손동작은 RealSense 하나로 봅니다. 로봇이 **손 관찰 자세**에 멈춰 있을 때만 봅니다(`/assist/observing`).
- 물체는 비전 컨테이너(YOLO11-seg + 깊이)가 찾습니다. 좌표는 손눈 행렬과 그 순간의 로봇 자세로 베이스 mm 로 바꿉니다.
- 로봇에 명령을 내리는 노드는 `task_manager` 하나입니다(`special_task_manager`, 팀 TaskManager 상속).
- 물체 위치는 world DB(`~/data/assist_arm/world_state.db`)에 기록합니다.

```mermaid
flowchart TD
    A["roboton + 펜던트 TCP GripperDA_v1"] --> B["./run_real.sh<br/>preflight 점검"]
    B --> C["task_manager 시작<br/>TCP 확인 → 홈 → 그리퍼 열기"]
    C --> D["3초 뒤 scan_all 요청<br/>(noscan 이면 last_scan.json)"]
    D --> E["시작 스캔<br/>식탁 3 + 옆 선반 1 + 노란 선반 1 자세"]
    E --> F["홈 경유 → 손 관찰 자세<br/>OBSERVING"]
    F --> G{"손동작 확정"}
    G -->|"검지 콕 → 두 손가락 콕"| H["move_dish<br/>그릇을 가리킨 곳으로"]
    G -->|"샤카 🤙"| I["pour_water<br/>노란 선반 물 따르기"]
    G -->|"손바닥 활짝"| J["bring_tissue<br/>휴지 뽑아 손 자리에"]
    G -->|"손등 흔들기"| K["wipe_mirror<br/>5초 뒤 따라 닦기"]
    G -->|"세 손가락 콕"| L["seat_setting<br/>자리 확인만 (DB 저장)"]
    G -->|"V"| M["clear_all<br/>전체 정리 → 마무리"]
    G -->|"엄지척"| N["안전 정지<br/>(safety_monitor)"]
    H & I & J & K & L --> O["go_rest: 홈 → 식탁 다시 보기 → 손 관찰 자세"]
    O --> G
    M --> P["홈에서 멈춤 DONE<br/>이후 요청 무시"]
    N --> Q["'계속' 음성 또는 ./resume.sh"]
    Q --> O
```

---

## 2. 패키지·노드 구성

### 2.1 패키지

| 패키지 | 위치 | 역할 |
|---|---|---|
| `assist_special` | `repo/src/cobot2/assist_special` | 실행기 `special_task_manager`, 특수 동작(물 따르기·휴지·닦기), 다자세 스캔, 실물 launch `real_gesture.launch.py` |
| `assist_arm` | `repo/src/cobot2/assist_arm` | 팀 공용: 손 인식, 손동작·콕·요청, 안전, 팀 TaskManager·robot_io·planner, 설정 yaml |
| `assist_arm_msgs` | `repo/src/cobot2/assist_arm_msgs` | 메시지·서비스 정의 |
| `assist_world` | `repo/src/cobot2/assist_world` | world DB(`world_store.py`)와 `world_bridge` 노드 |
| `od_msg` | `repo/src/cobot2/yolo_container/od_msg` | `SrvDepthPosition` (실행기 ↔ scene_bridge) |
| `robot_control` | `repo/src/cobot2/robot_control` | RG2 Modbus 클래스 `onrobot.RG` (실행기·gripper.sh 가 씀) |
| 비전 (도커) | `~/data/vision_ultra/Real_Ultra_Choijong/cobot2_tableware_vision_v23` | `ros_debug/tableware_seg_depth_rim_v3.py`, 모델 `runs/merged_v2/weights/best.pt` |

`~/cobot2_ws/src/cobot2` 는 이전 개발 사본입니다. `assist_arm` 의 `robot_io.py`·`gesture.py`·`router.py`·`safety_monitor.py`·`scene_bridge.py`·설정 yaml 이 integ 사본과 다르고, `rim_fit.py`·손눈 행렬 `T_gripper2camera_tcp174.npy` 가 없습니다. **실행은 integ 사본(`repo/install`)으로 합니다.**

### 2.2 launch 가 띄우는 것 (`assist_special/launch/real_gesture.launch.py:setup`)

| 프로세스 | 안의 노드 | 비고 |
|---|---|---|
| `realsense2_camera` | camera | `camera_namespace:=/`, align_depth, enable_sync, 컬러·깊이 640×480 15fps |
| `docker run vision-final` | 비전 | 이미지 `yolo-detection-snap:1130`, CPU, conf 0.25, imgsz 640, max_fps 5 |
| `scene_bridge` | scene_bridge | `max_scene_age_sec 4.0`, `wait_scene_sec 6.0` |
| `hand_perception` | rs_hand_node, webcam_publisher, pose_node | 한 프로세스 (`perception/hand_perception.py`) |
| `intent_node` | gesture_node, finger_pointer, request_router, claude_planner_node, voice_command_node | 한 프로세스 (`intent/intent_node.py`), 음성은 `enabled: false` |
| `safety_monitor` | safety_monitor | `auto_resume: true`, `resume_delay_sec 2.0`, `heartbeat_timeout 4.0` |
| `special_task_manager` | **task_manager** | `planner_mode: rule`, `motion_position_tolerance_mm: 5.0` |
| `world_bridge` | world_bridge | `apply_task_log: false` (좌표는 실행기가 직접 기록) |

launch 인자: `dry_run`(false), `realsense`(true), `vision`(true), `world`(true), `wipe_gesture_mirror`(true), `scan_on_start`(빈 값 → dry_run 이 아니면 켬), `vision_dir`, `vision_image`.

### 2.3 토픽·서비스

| 이름 | 타입 | 보내는 쪽 → 받는 쪽 | 내용 |
|---|---|---|---|
| `/camera/color/image_raw`, `/camera/aligned_depth_to_color/image_raw`, `/camera/color/camera_info` | Image, CameraInfo | realsense → 비전, rs_hand_node, task_manager | 손목 카메라 |
| `/assist/perception/scene_json` | String JSON | 비전 → task_manager(scan_views) | 프레임마다 원본 결과 (`pts_cam_m` 마스크 점 포함) |
| `/assist/perception/stable_scene_json` | String JSON | 비전 → scene_bridge | 시간 안정화 결과 |
| `/assist/perception/robot_stationary` | Bool | scene_bridge → 비전 | 로봇이 멈췄을 때만 안정 장면을 냄 (`stationary_mode:=require_topic`) |
| `/assist/get_3d_position` | srv `od_msg/SrvDepthPosition` | task_manager → scene_bridge | `"all:a,b"` → `[x,y,z,score,k,fill]×n` (카메라 mm) |
| `/assist/perception/rim_fit` | String | scene_bridge | 테두리 원 맞춤 결과 (화면용) |
| `/assist/observing` | Bool | task_manager → rs_hand_node, gesture_node, finger_pointer, scene_bridge | 손 관찰 자세에 멈춰 있고 작업 없음 |
| `/assist/robot_still` | Bool | task_manager → scene_bridge | movel/movej 중 false |
| `/rs/landmarks` | `UserLandmarks` | rs_hand_node → gesture_node | 손 21점 + 깊이 3D(`hand_cam`) |
| `/rs/hand_table` | `HandTable` | rs_hand_node → finger_pointer, safety_monitor, task_manager | 손 점 베이스 mm, `fingertip`, `palm`, `gesture_hint` |
| `/user/landmarks` | `UserLandmarks` | pose_node(웹캠) → gesture_node, finger_pointer | 보조 |
| `/user/hand_table` | `HandTable` | finger_pointer → safety_monitor, task_manager | 웹캠 호모그래피 손·팔 |
| `/user/gesture` | `Gesture` | gesture_node → request_router, safety_monitor, finger_pointer | label, confidence, confirmed, source |
| `/user/poke` `/user/poke2` `/user/poke_seat` | PointStamped | finger_pointer → request_router, scene_bridge | 검지·두 손가락·세 손가락 콕 (베이스 mm) |
| `/assist/select_state` | String JSON | request_router | `{state: idle/selected, point, left_sec}` |
| `/assist/request` | `TaskRequest` | request_router, safety_monitor(resume), task_manager(시작 스캔), resume.sh → task_manager, world_bridge | task, args(JSON), source, raw |
| `/assist/state`, `/assist/announce` | String | task_manager, router, safety | 상태·안내 문장 |
| `/assist/task_done` | String JSON | task_manager | `{task, ok}` |
| `/assist/work_point` | PointStamped | task_manager → safety_monitor | 지금 작업 지점 (근접 감시) |
| `/safety/stop` `/safety/pause` | Bool | safety_monitor → task_manager | 정지 래치 / 일시정지 |
| `/safety/status`, `/safety/limits` | SafetyStatus, String | safety_monitor | |
| `/safety/reset` | srv Trigger | resume.sh → safety_monitor | 정지 해제(로봇은 안 움직임) |
| `/safety/manual_stop` | Bool | 사람 → safety_monitor | 수동 정지 |
| `/assist/heartbeat` | String | 각 노드 → safety_monitor | 생존 신호 |
| `/table/snapshot` | String JSON | task_manager → world_bridge | 스캔·관찰 결과 |
| `/assist/scan_report` | String JSON | task_manager | 스캔 물체, 노란 선반 배치 확인 |
| `/assist/wipe_area`, `/assist/wipe_area_marker` | String, Marker | task_manager | 닦을 영역 (RViz) |
| `/assist/world/objects` | String JSON | world_bridge | DB 전체 물체 |
| `/assist/world/reset_table` | srv Trigger | → world_bridge | 식탁 기록만 지움 |
| `/dsr01/dsr_controller2/motion/ikin`, `fkin` | dsr_msgs2 | task_manager → 컨트롤러 | 자세 도달 미리 확인 (`scan_views.ik_ok`) |
| `/dsr01/dsr_controller2/tcp/get_current_tcp`, `set_current_tcp` | dsr_msgs2 | task_manager | 시작할 때 TCP 선택 |

### 2.4 메시지 (`assist_arm_msgs`)

| 메시지 | 필드 |
|---|---|
| `TaskRequest` | header, task, args(JSON 문자열), source(gesture/voice/poke/combo/manual/startup), raw |
| `Gesture` | header, label, confidence, confirmed, source(`sklearn3d@realsense` 같은 형식) |
| `HandTable` | header, valid, fingertip, palm, points[], gesture_hint(pointing/pointing2/pointing3/other) |
| `UserLandmarks` | 손 21점(정규화·world·cam 3D), 두 번째 손, Pose 33점, grip_gap |
| `SafetyStatus` | stop, reason, mode(normal/dance), paused, hand_distance_mm |
| srv `SetSafetyMode` / `RegisterGesture` | mode / label, duration_sec, clear |
| srv `od_msg/SrvDepthPosition` | `string target` → `float64[] depth_position` |

### 2.5 노드 그래프

```mermaid
flowchart LR
    RS["realsense2_camera"] -->|color, depth| VIS["vision-final (docker)<br/>rim_v3 YOLO11-seg"]
    RS -->|color, depth| RSH["rs_hand_node"]
    RS -->|depth| TM
    VIS -->|stable_scene_json| SB["scene_bridge"]
    VIS -->|scene_json| TM
    SB -->|robot_stationary| VIS
    SB -.->|"srv /assist/get_3d_position"| TM["task_manager<br/>(special_task_manager)"]
    WC["webcam_publisher + pose_node"] -->|/user/landmarks| GN
    WC -->|/user/landmarks| FP
    RSH -->|/rs/landmarks| GN["gesture_node"]
    RSH -->|/rs/hand_table| FP["finger_pointer"]
    RSH -->|/rs/hand_table| SM
    RSH -->|/rs/hand_table| TM
    GN -->|/user/gesture| RR["request_router"]
    GN -->|/user/gesture| SM["safety_monitor"]
    FP -->|"/user/poke, poke2, poke_seat"| RR
    FP -->|/user/hand_table| SM
    RR -->|/assist/request| TM
    SM -->|"/safety/stop, /safety/pause"| TM
    SM -.->|"MoveStop / Pause / Resume"| DSR["Doosan 컨트롤러<br/>(roboton)"]
    TM -->|/assist/observing| RSH
    TM -->|/assist/observing| GN
    TM -->|/assist/work_point| SM
    TM -->|"DSR_ROBOT2 amovel/amovej"| DSR
    TM -->|"Modbus 192.168.1.1:502"| RG2["RG2 그리퍼"]
    TM -->|"/table/snapshot, /assist/request"| WB["world_bridge"]
    TM -->|"WorldStore 직접 쓰기"| DB[("world_state.db")]
    WB --> DB
```

---

## 3. 빌드·실행

### 3.1 빌드 (ws_dsr 을 source 하지 않은 깨끗한 셸)

```bash
cd ~/data/integ_1130/repo
../cleanenv.sh "colcon build --packages-select assist_special assist_world assist_arm"
# 시험
../cleanenv.sh "cd src/cobot2/assist_special && python3 -m pytest -q -p no:cacheprovider test"
```
`cleanenv.sh` 는 `env -i` 로 jazzy 만 source 하고 `ROS_DOMAIN_ID=177`, `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` 로 띄웁니다(실물 도메인 80 과 분리).

### 3.2 실물 실행 순서 (터미널 3개)

```mermaid
flowchart LR
    T1["터미널 1<br/>roboton"] --> P["펜던트<br/>자동 모드 + TCP GripperDA_v1 적용"]
    P --> T2["터미널 2<br/>~/data/integ_1130/run_real.sh"]
    T2 --> T3["터미널 3 (선택)<br/>gesture_viewer.py / seg_view.sh"]
```

1. **터미널 1 — 로봇**: `roboton`
   (`~/.bashrc` 별칭: ws_dsr source + `ros2 launch m0609_rg2_bringup bringup.launch.py mode:=real host:=192.168.1.100 port:=12345 model:=m0609`)
2. **펜던트**: 자동 모드, TCP `GripperDA_v1`(플랜지 +Z 174 mm). bringup 을 새로 켜면 ROS 쪽 현재 TCP 가 `''` 로 비어 있습니다. 실행기가 `set_current_tcp` 로 한 번 선택해 보고(`special_task_manager.py:_ensure_tcp`, 거부되면 로봇 모드를 자동(1)으로 바꾸고 다시) 그래도 다르면 `TCP 불일치` 로 멈춥니다(`robot_io.py:connect_robot`).
3. **터미널 2 — 전부**: `~/data/integ_1130/run_real.sh`

| 명령 | 하는 일 |
|---|---|
| `./run_real.sh` | 실제 동작(기본). 시작 스캔 함 |
| `./run_real.sh dry` | `dry_run:=true` (로봇 안 움직임, 시작 스캔 기본 끔) |
| `./run_real.sh noscan` | `scan_on_start:=false` + `SPECIAL_REUSE_SCAN=1` → `logs/last_scan.json` 을 불러 씀 (`scan_views.load_scan`, 노란 선반 기억을 고정 `_shelf_pinned`) |

`run_real.sh` 가 하는 일:
- `preflight.sh` 점검: 로봇 ping 192.168.1.100, roboton 실행 중, RealSense USB(8086:0b..), 따로 켠 RealSense 없음, real_gesture·task_manager 중복 없음, 남은 `vision-final` 정리(real_gesture 가 안 돌 때만), 에뮬레이터 `dsr01_emulator` 정지, `/data` 여유 2000 MB 초과.
- 환경: `ROS_DOMAIN_ID=80`, `rmw_cyclonedds_cpp`, `CYCLONEDDS_URI=~/.config/cyclonedds/cyclonedds.xml`.
- 전체 로그는 `logs/real_<월일_시분초>_<move|dry|noscan>.log`, `logs/latest.log` 링크. 터미널에는 `[task_manager]`·`[request_router]`·`SAFETY` 줄만 짧게 보여 줍니다.

4. **터미널 3 (선택)**
   - 손동작 화면: `source ~/data/integ_1130/repo/install/setup.bash; python3 ~/data/integ_1130/repo/src/cobot2/assist_arm/tools/gesture_viewer.py`
   - 비전 seg 화면: `~/data/integ_1130/seg_view.sh`

### 3.3 정지 뒤 이어서 — `resume.sh`

```bash
./resume.sh          # /safety/reset → TaskRequest resume (들고 있으면 임시 자리에 복구 → 관찰 자세)
./resume.sh scan     # 위 + 3초 뒤 scan_all (처음 스캔부터)
```
손동작 정지(`gesture_stop`)였다면 120초 안에 음성 `계속`·`이어서`·`다시 해`·`괜찮아`·`잘못` 으로도 이어서 합니다(`safety_monitor.py:on_voice`). 음성 노드는 기본 꺼져 있습니다.

### 3.4 그리퍼 — `gripper.sh` (run_real.sh 안 돌 때만)

```bash
./gripper.sh                 # 대화형: o 열기 | c 닫기 | 숫자=너비 mm(0~110) | f 숫자=힘 N | w 현재 너비 | q
./gripper.sh open | close | status
./gripper.sh width 60 [20]   # 너비 60 mm [힘 20 N]
```
Modbus 192.168.1.1:502 로 직접 붙습니다(`assist_arm/tools/gripper.py`). 실행기와 동시에 쓰지 않습니다.

### 3.5 비전 도커

launch 가 직접 띄웁니다(별도 명령 없음).

```
docker run --rm --name vision-final --network host --ipc host \
  -e ROS_DOMAIN_ID=80 -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp (+ 호스트 cyclonedds.xml 마운트) \
  -v ~/data/vision_ultra/Real_Ultra_Choijong:/yolo_train:ro  yolo-detection-snap:1130 \
  python3 ros_debug/tableware_seg_depth_rim_v3.py --mode infer -p model:=runs/merged_v2/weights/best.pt \
    -p device:=cpu -p conf:=0.25 -p imgsz:=640 -p max_fps:=5.0 -p tracker_backend:=none \
    -p stationary_mode:=require_topic -p temporal_max_depth_spread_m:=0.15 -p temporal_max_xyz_spread_m:=0.035 \
    -p temporal_window:=5 -p temporal_min_hits:=3 -p temporal_ema_alpha:=0.15 \
    -p occlusion_merge_enable:=true -p containment_enable:=true
```
- 모델 클래스(10): rice_bowl, soup_bowl, plate, cup, spoon, fork, bottle, magic_block, tissue(뽑힌 휴지), tissue_box.
- rim_v3 노드에 `pts_cam_m`(마스크 3D 점 최대 약 240개) 를 더한 수정이 있습니다(`~/data/integ_1130/vision_rim_v3_pts.diff`, 12-02 10:21).
- 카메라 화면만 볼 때(직접교시용, run_real 과 동시 실행 금지): `~/data/integ_1130/camera_only.sh` — 이건 `~/data/vision_jinjja` 의 amodal 노드를 씁니다.

### 3.6 world DB 도커 (선택)

`~/data/assist_world_docker` — 이미지 `assist-world-db:jazzy`, 컨테이너 `assist-world-db`.
```bash
cd ~/data/assist_world_docker
./build.sh   # SRC_REPO(기본 ~/data/ho3_test/repo) 의 assist_world·assist_arm 을 복사해 빌드
./test.sh    # 컨테이너 안 단위 시험
./run.sh     # world_bridge 실행 (도메인 80, ~/data/assist_arm 마운트, table_layout 읽기 전용)
docker exec assist-world-db /entrypoint.sh show   # DB 표 보기
./stop.sh
```
`run_real.sh` 는 world_bridge 를 launch 안에서 직접 띄웁니다. 도커판은 따로 쓸 때만 켭니다(12절 참고).

---

## 4. 설정 파일과 핵심 파라미터

### 4.1 `assist_special/config/special_skills.yaml`

**common**
| 키 | 값 | 뜻 |
|---|---|---|
| orientation | [0, 180, 0] | 수직 하향 (ZYZ) |
| transit_tip_z | 150 | 이동할 때 손끝 높이 |
| use_world_db | true | 결과·이동을 world DB 에 |
| log_jsonl | ~/data/assist_arm/special_log.jsonl | 특수 동작 결과 |

**scan**
| 키 | 값 | 뜻 |
|---|---|---|
| classes | rice_bowl, soup_bowl, plate, cup, spoon, fork, bottle, magic_block, tissue_box, tissue | 스캔 클래스 |
| merge_mm | 35 | 여러 자세의 같은 물체 합치기 |
| hand_view_j | [-10.4, 23.4, 29.3, 0, 127.3, -10.4] | 손 관찰 자세 (TCP ≈ (450, −76, 440) 수직) |
| unwind_on_rest / unwind_between | true / true | 작업 끝·몸통 크게 돌기 전후 홈 경유 |
| rest_rescan / rest_rescan_sec | true / 0.0 | 작업 끝날 때마다 식탁 다시 보기 (스캔 직후 한 번 생략) |
| min_radius_mm | 300 | 직선 목표가 베이스 반경 300 안이면 바깥으로 밀어냄 |
| view_settle_sec / view_collect_sec / view_max_sec | 2.0 / 6.0 / 15.0 | 스캔 자세별 대기 |
| task_view_collect_sec / task_view_max_sec | 8.0 / 15.0 | 작업 중 노란 선반 다시 보기 |
| shelf_memory_sec | 120 | 노란 선반 본 결과 재사용 시간 |
| view_same_count / view_min_frames / view_min_ratio | 3 / 8 / 0.6 | 확정 조건 |
| joint_vel_dps | 25 | 스캔 자세 관절 속도 |
| layout_tol_mm | 60 | 노란 선반 배치 '자리 다름' 기준 |
| cross_deg / arc_radius_mm / arc_min_z_mm | 100 / 450 / 250 | 몸통 가로지르기 판단 |
| cross_lift_z_mm / carry_z_mm / carry_min_z_mm | 450 / 480 / 460 | 가로지를 때 들기 높이 |
| carry_joint_vel | 20 | 든 채 높은 관절 자세 속도 |
| cup_pre_lift_mm | 220 | |
| arc_avoid | '+y' | +y(사람 쪽)로 안 지나감, 1축 마이너스로 돎 |
| safe_home_z_mm / safe_home_j1_deg / safe_home_j_vel / safe_home_lift_vel | 450 / 30 / 30 / 80 | 홈 가기 전 높이 먼저 |
| gripper.narrow_open_width / wide_threshold | 300 / 950 | 휴지 빼고 늘 30 mm 로 벌림 |
| gripper.release_width | bottle 750, magic_block 800, cup 300 | 놓을 때 벌림 (0.1 mm) |
| cross_high_j.yellow | [-175.5, 19.8, 32.8, 0, 127.4, -0.5] | TCP (−430, −40, 450) |
| cross_high_j.mid | [-90.9, 13.0, 38.4, 0, 128.6, -0.9] | TCP (0, −380, 470) |
| cross_high_j.table | [-0.9, 10.5, 45.5, 0, 124.0, -0.9] | TCP (380, 0, 450) |
| special_shelf.area | x [−760, −200], y [−300, 220] | 노란 선반 구역 |
| special_shelf.surface_mm | 30 | 식탁보다 30 mm 높음 |
| special_shelf.view | [yellow_close] | 노란 선반 재는 자세 |
| special_shelf.ready_j | = cross_high_j.yellow | 선반 위 준비 자세 |
| special_shelf.items | bottle (−647, 94), cup (−663, −12), tissue_box (−532, −196), magic_block (−377, −188) | 배치 확인 기준 ±60 |
| special_shelf.extra_classes | [tissue] | 뽑힌 휴지도 같이 인식 |

**scan.views** (12-01 형님 최종 스캔 모션, TCP GripperDA_v1)
| 이름 | 관절 | 구역·클래스 |
|---|---|---|
| table_top_right | [-1.29, 28.66, 20.8, -0.02, 130.59, 178.21] | 식탁 x 120~900, y ±325 / 그릇·컵·수저 |
| table_top | [10.13, 28.81, 20.53, -0.16, 130.67, 189.6] | 같음 |
| table_top_left | [22.34, 28.09, 21.4, -0.07, 130.6, 201.65] | 같음 |
| shelf_top | [-48.37, 18.56, 36.82, 0.37, 125.33, 131.37] | 옆 선반 x −78~925, y −627~−328, 면 −8, storage |
| add_shelf_top | [-183.6, 17.6, 37.13, -0.63, 125.11, -4.13] | `scan: false` — 경유만 |
| **yellow_close** | **[-178.19, 3.85, 72.73, 0.76, 103.82, -267.85]**, via add_shelf_top | 노란 선반 x −780~−180, y −320~240, 면 +30 / bottle, cup, tissue_box, magic_block, tissue. posx (−382.5, −23.2, 333.6, 119.14, −179.12, 29.16) |

**pour** (물 따르기)
| 키 | 값 | 뜻 |
|---|---|---|
| cup_rim_tip_z | 91 | 컵 높이 |
| cup_outer_radius_mm | 38 | |
| cup_near_hand_mm | **0.0** | 손동작 한 자리 그대로 |
| fallback_bottle_xy | [450, 250] | |
| yellow.enable / pour_in_place_first | true / true | 노란 선반 흐름, 지금 자리에서 따를 수 있으면 컵 안 옮김 |
| yellow.cup_spots | (−480, 40), (−450, −40), (−500, −60), (−520, 20), (−420, 60) | 컵 옮길 후보 |
| yellow.cup_rim_grip | true | 테두리 집기 |
| yellow.cup_rim_radius_mm / cup_rim_depth_mm / cup_rim_open_width / cup_rim_force | 37 / 32 / 300 / 150 | 테두리 아래 32 mm, 30 mm 벌림, 15 N |
| yellow.cup_height_mm / cup_in_above_mm / cup_in_vel_mms / cup_place_vel_mms | 91 / 60 / 15 / 15 | |
| yellow.cup_lift_mm | 80 | |
| yellow.cup_recheck | true | 따르기 전 컵 다시 보기 |
| yellow.clear_margin_mm | 25 | 빈 자리 여유 |
| yellow.pour_angle_deg | **120** | 최대 기울기 |
| yellow.pour_hold_sec | 2.0 | 최대 각도 유지 |
| yellow.serve_cup | true | 끝나면 컵을 손 자리로 |
| taught_bottle.enable | true | 형님 교시 물통 잡기 |
| taught_bottle.bottle_xy | (−593, 88) | 교시 때 물통 위치 |
| taught_bottle.max_shift_mm / max_rotate_deg | 60 / 30 | 평행 이동 / 회전 보정 한계 |
| taught_bottle.p5_j / p4_j / p3_j | [-131.39, -27.98, 109.90, -2.65, 95.56, 42.25] / [-238.22, -13.73, 100.36, 3.09, 91.39, -64.02] / [-238.61, -7.50, 107.38, 30.10, 68.31, -63.65] | 관절 경유 |
| taught_bottle.p2 / p1 | [-462.03, 176.11, 109.31, 33.76, -93.60, -88.62] / [-585.11, 106.45, 89.93, 36.88, -91.66, -89.43] | 옆 잡기 앞 / 잡기 (posx) |
| taught_bottle.grasp_z_mm | 89.93 | 잡는 TCP 높이 고정 |
| taught_bottle.grip_stiffness / grip_force | [1500,1500,1500,200,200,200] / 400 (40 N) | |
| taught_bottle.open_width / release_force | 750 / 150 | |
| taught_bottle.joint_vel / final_vel / lift_mm / place_vel | 30 / 30 / 30 / 8 | |
| taught_bottle.shelf_mm / bottle_h_mm / axis_ahead_mm / mouth_radius_mm | 30 / 132 / 17 / 20 | |
| taught_bottle.mouth_above_rim_mm / bottom_clear_mm / carry_extra_mm | 30 / 20 / 20 | |
| taught_bottle.tilt_vel_mms / tilt_sign_try | 20 / [−1, 1] | −1 = 물통 쪽에서 따름 |
| place_stiffness / place_contact_n | [3000,3000,500,200,200,200] / 3.0 | 컵 내려놓기 |

**tissue**
| 키 | 값 |
|---|---|
| box_class / box_top_from | tissue_box / vision (검출 z 가 윗면) |
| open_width | 1000 (활짝 100 mm) |
| grasp_above_top_mm / open_tip_rise_mm | 8 / 0 |
| yaw_offset_deg | −175 |
| approach_above_mm / final_vel_mms | 60 / 40 |
| pull_up_mm / pull_vel_mms | 100 / 50 |
| near_hand_mm | **0.0** (손동작 한 자리 그대로) |
| carry_via_frac / carry_via_max_tip_z / carry_tip_z / release_tip_z | 0.5 / 260 / 170 / 60 |
| tissue_max_shift_mm | 설정 없음 → seg 중심 그대로 (코드 기본 None) |

**wipe**
| 키 | 값 |
|---|---|
| block_class / block_size_mm | magic_block / [65, 101, 22] |
| block_grasp_tip_z / block_protrude_mm | −14 / −14 |
| block_open_width / block_grip_width / block_grip_force | 800 / 600 / 200 |
| block_down_vel / block_contact_n | 8 / 4.0 |
| hover_mm / hover_tcp_z_abs / touch_calib | 10 / 72 / false |
| track_point / hand_sources | three_tips / [rs, webcam] |
| prebuffer_sec / max_record_sec / end_still_mm / end_still_sec / hand_max_height_mm | 4 / 8 / 15 / 1 / 150 |
| wipe_mode | area |
| area_percentile / **area_min_mm** / row_step_mm / area_speed_mms | [5, 95] / **[45, 30]** / 30 / 40 |
| delay_sec / delay_from / min_after_end_sec | 5 / start / 1 |
| max_extent_mm / max_reach_radius_mm / min_reach_radius_mm | 200 / 680 / 550 |
| clear_margin_mm / clear_hold_sec / wait_clear_timeout_sec | 250 / 1 / 15 |
| hand_max_age_sec / monitor_alive_sec / require_monitor | 0.5 / 1 / true |
| stiffness / contact_force_n | [3000,3000,200,200,200,200] / 5.0 (z 만) |
| use_spline / descend_vel_mms / max_speed_mms | true / 40 / 60 |
| fallback_zigzag / fallback_block_xy | true / [300, 350] |

### 4.2 `assist_arm/config/assist_arm.yaml` (노드별, launch 가 덮어쓴 값 표시)

| 노드 | 키 | 값 |
|---|---|---|
| gesture_node | confirm_mode / confirm_sec_static / confirm_sec_static_seq / confirm_sec_motion | time / 0.45 / 0.9 / 0.9 |
| | min_confidence / stabilize / seq_hz | 0.6 / false / 15 |
| | 코드 기본: motion_labels / motion_min_conf / webcam_stop_min_span | [wipe, drink] / 0.7 / 0.55 |
| | 모델 (코드 기본 경로) | `~/data/assist_arm/models/gesture_static_rs.joblib`, `gesture_seq_rs.onnx` |
| rs_hand_node | require_observing / max_rate_hz / num_hands / posx_cache_sec / smooth_table | true / 15 / 2 / 0.5 / true |
| | min_depth_mm / max_depth_mm | 100 / 1500 |
| finger_pointer | pointer_source / dwell_sec / dwell_radius_mm / rearm_mm | auto / 1.0 / 15 / 40 |
| request_router | poke_followup_sec / repoke / poke_default / water_require_both / cooldown_sec / seat_done_sec(코드) | 10 / reselect / none / false / 3 / 4.0 |
| safety_monitor | pause_mm / resume_margin_mm / hand_height_mm / hand_timeout_sec | 200 / 50 / 40 / 0.5 |
| | auto_resume / resume_delay_sec / heartbeat_timeout | **launch: true / 2.0 / 4.0** (yaml: false / 1.0 / 1.5) |
| | required_nodes | **launch: pose_node, gesture_node, finger_pointer, task_manager** |
| | stop_mode / startup_grace | 1 (QSTOP) / 15 |
| task_manager | speed_free / near_human / final_approach | 250 / 100 / 40 mm/s |
| | joint_vel_dps / approach_joint_vel_dps | 60 / 30 |
| | motion_position_tolerance_mm / orientation / joint | **launch: 5.0** / 2.0° / 2.0° |
| | poke_radius_mm / cup_near_hand_mm(팀) / return_to_observe | 120 / 250 / true |
| | planner_mode / use_planner | rule / true |

### 4.3 `assist_arm/config/table_layout.yaml` (팀, 읽기만)

| 키 | 값 |
|---|---|
| table_z_mm | −2.8 (네오프렌 위, 접촉 TCP 69.2 − 72) |
| tcp_name / tip_below_tcp_mm | GripperDA_v1 / 72 |
| surface_contact_tcp_z_mm | table 69.2, shelf 61.0 |
| min_tip_clearance_mm / transit_tip_clearance_mm | 2 / 100 |
| vision_z_offset_mm | −12 |
| shelf_bounds_xy_mm | x −78~925, y −627~−328 |
| table_rect_mm | x 0~900, y ±325 |
| user_front | (650, 0) |
| planner_workspace | min (90, −640, 0), max (800, 450, 450) |
| type_match_radius_mm | 60 (world DB 매칭 반경) |
| storage | stack_A 국그릇 (130, −400), stack_B 밥그릇 (300, −400), stack_C 접시 (490, −477), U1~U6 수저, temp_1 (180, −245), temp_2 (140, 230) |

### 4.4 `assist_arm/config/waypoints.yaml` (팀, 읽기만)

| 키 | 값 |
|---|---|
| home_j | [0, 0, 90, 0, 90, 0] |
| table_view_j | [0, −10, 100, 0, 80, 0] → 실행기가 메모리에서 `scan.hand_view_j` 로 바꿈 |
| table_detect_views | [23.4, 18.3, 35.2, 0.9, 126.3, −155.2], [−4.7, 11.8, 44.0, 0.8, 124.3, −183.3] (작업 뒤 식탁 다시 보기) |
| workspace | min (250, −450, 0), max (800, 450, 450) — 손 옆 내려놓기 클리핑 |

### 4.5 기타
- `assist_world/config/world_bridge.yaml`: world_db `~/data/assist_arm/world_state.db`, team_db `~/data/assist_arm/assist_arm.db`(읽기 전용), match_radius_mm 0 → 60, miss_limit 2, poll 0.5 s, publish 1 s.
- `assist_arm/config/T_gripper2camera_tcp174.npy`·`.json`: 손눈 행렬 (8절).

---

## 5. 손동작별 흐름

### 5.1 인식 경로

```mermaid
flowchart LR
    A["RealSense 손 21점 + 깊이<br/>(관찰 자세에서만)"] --> B["gesture_node.classify"]
    B --> C{"움직임 모델(seq)이<br/>clear 를 0.7 이상?"}
    C -->|예| D["wipe (seq)"]
    C -->|아니오| E["정지 자세 모델 sklearn3d<br/>(특징 v3)"]
    D & E --> F["GESTURE_ALIASES<br/>녹화 라벨 → 시스템 라벨"]
    F --> G{"확신도 ≥ 0.6?"}
    G -->|아니오| H["idle"]
    G -->|예| I["같은 라벨이 끊김(0.3s) 없이<br/>0.45s / 0.9s 이어짐 → confirmed"]
    I --> J["/user/gesture"]
    J --> K["request_router → /assist/request"]
    J --> L["safety_monitor (stop)"]
```

- 웹캠(보조)은 정지 자세 모델 파일이 없어 규칙만 씁니다(엄지척·손바닥 → stop). 손이 화면 긴 변의 55% 이상일 때만 stop 으로 칩니다(`gesture.py:on_lm`). 로봇 이동 중이나 RealSense 담당 중에는 웹캠은 stop 만 냅니다.
- RealSense 의 규칙 결과 stop(손바닥)은 idle 로 바꿉니다. RealSense 에서 손바닥은 휴지입니다.

### 5.2 손동작 표 (`common/features.py` GESTURE_ALIASES, `intent/router.py:on_gesture`, `gesture.py`)

| 손동작 | 녹화 라벨 → 시스템 라벨 | 확정 시간 | 기준 점 | 요청 |
|---|---|---|---|---|
| 검지 콕 | poke → point | 손끝이 15 mm 안에 **1.0 s** 머묾 (`finger_pointer._dwell`) | **검지 끝 (8)** | 그릇 선택 (`/user/poke`), 10 s 동안 옮길 곳 대기 |
| 두 손가락 콕 (붙여서) | point2 | 1.0 s 머묾 | **검지 끝 (8)** | 선택 뒤면 `move_dish {point, to_point}` |
| 세 손가락 콕 (붙여서) | point3 | 1.0 s 머묾 | **중지 끝 (12)** | 자리 하나. 마지막 콕 뒤 4 s → `seat_setting {seats}` |
| 샤카 🤙 (엄지·새끼) | drink | **0.9 s** (motion_labels) | 손바닥 중심(놓는 자리용) | `pour_water` |
| 손바닥 활짝 | stop → tissue | **0.45 s** | 손바닥 중심 (0,5,9,13,17 평균) | `bring_tissue` |
| 손등 흔들기 | clear → wipe | **0.9 s** | 검지·중지·약지 끝 평균 (`three_tips`) | `wipe_table` → `wipe_mirror` |
| 엄지척 | meal_done → stop | **0.45 s** | — | safety_monitor 정지. 선택 중이면 선택 취소 |
| V | v_sign → clear_all | **0.45 s** | — | `clear_all` (마무리) |
| 평소 손 / 컵 쥔 손 | idle, hold_cup → idle | — | — | 없음 |

추가 규칙:
- 같은 요청은 3 s 안에 다시 내지 않습니다(`cooldown_sec`).
- 콕 뒤 다시 검지 콕: 60 mm 안이면 대기 시간만 다시, 밖이면 선택 바꾸기(`repoke: reselect`).
- 콕 뒤 10 s 안에 두 손가락이 없으면 "옮길 곳이 없어서 선택 취소했어요"(`poke_default: none`).
- 두 손가락이나 세 손가락이 보이면 콕 대기 시간을 다시 셉니다.
- 콕 다음 콕은 손가락이 40 mm 이상 움직인 뒤에만 다시 납니다(`rearm_mm`).
- 손가락 수가 바뀌면 머문 시간을 처음부터 다시 셉니다.
- 손가락 수는 학습 모델 결과(0.5 s 안)를 우선 쓰고, 없으면 규칙으로 셉니다(`features.PointHint`).
- 물·휴지 놓을 자리: 요청 받을 때(손동작 확정 5 s 안) 본 손바닥 위치를 기억해서 거기(오프셋 0)에 놓습니다(`special_task_manager.on_request`, `near_hand_spot`). 작업 공간 x 250~800, y ±450 으로 자릅니다.
- 마무리(V) 뒤에는 cancel 말고 모든 요청을 무시합니다.

---

## 6. 동작별 흐름

공통: 요청은 `TaskManager.run` 루프에서 하나씩 실행합니다. 바쁘면 "지금 다른 일을 하고 있어요". 끝나면(NO_HOME 제외) `go_rest`. 실패하면 "잘 안 됐어요" 후, 들고 있지 않으면 `go_rest`.

### 6.1 시작과 시작 스캔 (`scan_views.scan_all`)

```mermaid
flowchart TD
    S0["run(): connect_robot<br/>TCP GripperDA_v1 확인·선택"] --> S1["home(): 높이 먼저 → 1축 → 홈"]
    S1 --> S2["그리퍼 열기 → go_rest<br/>(스캔 전이라 식탁 다시 보기 생략)"]
    S2 --> S3["손 관찰 자세 hand_view_j"]
    S3 --> S4["3초 타이머 → scan_all 발행"]
    S4 --> S5["world DB: place table·held 줄 지움"]
    S5 --> V1["table_top_right → table_top → table_top_left"]
    V1 --> H1["홈 경유 (1축 90° 넘게 바뀔 때)"]
    H1 --> V2["shelf_top (옆 선반)"]
    V2 --> H2["홈 경유"]
    H2 --> V3["add_shelf_top 경유 → yellow_close (노란 선반)"]
    V3 --> R["자세마다: 2s 대기 → 사진 저장<br/>6~15s 수집, 같은 결과 3번 → 확정<br/>안정화 + 원본 프레임 다수결(60%)·중앙값"]
    R --> M["구역·클래스 밖 버림 → 35 mm 합치기<br/>자세 간 20 mm 넘게 다르면 경고"]
    M --> O["/table/snapshot, /assist/scan_report<br/>logs/last_scan.json<br/>노란 선반 결과 기억 (_shelf_cache)"]
    O --> A["노란 선반 배치 확인 ±60 mm → 안내"]
    A --> G["go_rest → 손 관찰 자세"]
```
- 스캔 관절 속도 25°/s. 스캔 사진은 `logs/scan/`.
- 뽑힌 휴지(`tissue`)는 노란 선반 기억에만 넣고 DB 물체로는 넣지 않습니다.

### 6.2 골라서 옮기기 (검지 콕 → 두 손가락 콕, `assist_special/move_look.py`, 12-02 18:4x 새 흐름, 그릇만)

```mermaid
flowchart TD
    P1["검지 콕 1s → /user/poke"] --> P2["router: 선택 (10s 대기)"]
    P2 --> P3["두 손가락 콕 1s → /user/poke2"]
    P3 --> P4["move_dish {point, to_point}"]
    P4 --> L1["point1 바로 위로 (카메라 식탁 위 380 mm 수직)<br/>인식 → point1 120 mm 안 가장 가까운 그릇 하나<br/>(밥·국·접시·bowl, 테두리 원 맞춤·고정 반지름·재투영 생략)"]
    L1 -->|없음| X1["'가리킨 곳에서 그릇을 못 찾았어요' 멈춤"]
    L1 --> C1["종류 → 잡는 방식 (로봇 쪽 테두리 수직 집기, 종류별 높이·벌림)<br/>그릇·목적지 작업공간·임시칸 검사"]
    C1 -->|안 됨| X2["안내 후 멈춤"]
    C1 --> L2["point2 바로 위로 → 빈자리 확인<br/>그릇 반지름 + 20 mm 안 다른 물건?"]
    L2 -->|있음| X3["'옮길 자리에 다른 물건이 있어요' 멈춤 (그릇 안 잡음)"]
    L2 -->|비었음| G["집기 (다시 안 봄) → point2 에 그릇 중심 오게<br/>살살 놓기 (마지막 15 mm 순응 → 30 mm 벌림 → 위로)"]
    G --> W["world DB 기록 → '그릇을 옮겼어요' → go_rest"]
```
- 보기 자세 = 현상 님 9b47bcc `refine_view_pose` 계산: 손목 euler [7.26, −180, −173.3], TCP = 목표 카메라 위치 − 손눈 오프셋. 그 자리로 못 가면 안내 후 멈춤.
- to_point 가 없는 요청(자리·선반 목적지), dry_run 은 팀 `skills.move_dish` 그대로.
- 수저·컵은 고르지 않음 (형님 결정 12-02).

### 6.3 물 따르기 (샤카, `yellow_pour.pour_yellow` + `bottle_taught`)

컵·물통이 노란 선반에 있다고 보는 흐름입니다(`pour.yellow.enable: true`). 수위는 재지 않습니다. 정한 각도와 시간으로 한 번 따릅니다.

```mermaid
flowchart TD
    W0["컵·물통 찾기: 노란 선반 기억(120s) 또는 yellow_close 에서 다시 보기<br/>못 보면 world DB → 마지막 스캔"] --> W1{"pour_ok: 지금 컵 자리에서<br/>물통 잡기·옮기기·기울이기 IK 닿음?"}
    W1 -->|예| W2["컵 안 옮김 → recheck_cup<br/>(다시 보고 테두리 원 중심)"]
    W1 -->|아니오| W3["빈 자리: cup_spots 후보 → 격자<br/>(다른 물건과 반지름+25 mm)<br/>각 후보 pour_ok 확인"]
    W3 --> W4["컵 테두리 집기: 30 mm 벌림, 테두리 아래 32 mm<br/>순응 제어 켠 채 15 N"]
    W4 --> W5["빈 자리에 순응으로 내려놓기<br/>힘 변화 3 N → 멈춤 → 좁게 벌림 → 위로"]
    W5 --> W6["recheck_cup (최대 2번 봄)"]
    W2 & W6 --> B1["물통 잡기 (교시): p5→p4→p3 관절 → p2→p1 직선<br/>위치 차 60 mm 안 평행 이동, 넘으면 회전(≤30°)<br/>잡는 TCP z 89.93 고정"]
    B1 --> B2["순응 켜고 40 N 으로 닫기 → 30 mm 들기"]
    B2 --> B3["세운 채 컵 옆으로 평행 이동<br/>(높이 = 바닥이 테두리+20 위, +20)"]
    B3 --> B4["6축만 돌려 기울이기<br/>0→30→60→80→95→110→120° (20 mm/s)<br/>40° 넘으면서 내려감"]
    B4 --> B5["120° 에서 2.0 s"]
    B5 --> B6["거꾸로 세움 → 위로"]
    B6 --> B7["제자리: 순응으로 바닥까지(8 mm/s)<br/>75 mm 로 벌림, 안 벌어지면 40 N 으로 재시도(3번)"]
    B7 --> B8["p2 → p3 → p4 로 빠짐"]
    B8 --> C1["컵 테두리 집기 → 손동작 한 손바닥 자리에<br/>(near_hand 0 mm, 100 mm/s)"]
    C1 --> C2["'드세요' → skill_log 기록 → go_rest"]
```
- 최대 각도에서 **뚜껑(입구) 중심**이 컵 중심 위에 오도록 TCP xy 를 정합니다. 높이는 물 나오는 점(입구 가장 낮은 점, 반지름 20)이 테두리 위 30 mm 에 오게 합니다(`bottle_taught.pour_plan`).
- 기울이는 방향은 −1(물통 쪽에서 따름)을 먼저, 안 되면 +1. 각 단계 IK 를 먼저 확인합니다.
- 기울이는 중 물통 바닥이 컵(반지름 30+38+5 안, 테두리+5 아래)에 닿으면 그 방향은 버립니다.
- 물통 좌표: 비전 마스크 점을 높이로 나눕니다. 위 27 mm 는 목(Ø40), 그 아래 60 mm 는 몸통(Ø60)입니다. 각각 원을 맞춥니다. 두 중심이 25 mm 안이면 **평균**을 씁니다. 몸통만 맞으면 몸통 중심, 목만 맞으면 목 중심을 씁니다(`rim_fit.refine_cam_mm`).
- 물이 든 컵·물통을 들고는 숙이지 않습니다(`scan_views.reach_fix`). 노란 선반과 식탁 사이를 오갈 때는 세운 채로 움직입니다. 순서: 닿는 만큼(420/360/300) 위로 → 높은 관절 자세 3개(yellow → mid → table) (`_carry_upright`).

### 6.4 휴지 (손바닥, `special_skills.bring_tissue`)

```mermaid
flowchart TD
    T0["observe_table → 휴지 상자 찾기<br/>(노란 선반 기억/다시 보기, 없으면 DB)"] --> T1["뽑힌 휴지(tissue seg) 찾기<br/>상자에서 120 mm 안"]
    T1 -->|있음| T2["잡는 xy = 휴지 seg 마스크 점 중앙값<br/>(제한 없음, z = 상자 윗면)"]
    T1 -->|없음| T3["상자 중심"]
    T2 & T3 --> T4["'휴지 드릴게요' → 그리퍼 100 mm 활짝"]
    T4 --> T5["윗면+8+60 위 → 윗면+8 로 40 mm/s<br/>yaw = 상자 yaw −175°"]
    T5 --> T6["닫기 → 100 mm 위로 뽑기 (50 mm/s)"]
    T6 --> T7["중간 경유점 (상자↔손 자리 절반, 손끝 ≤260)"]
    T7 --> T8["손 자리 위 손끝 170 (IK 안 닿으면 20 mm씩 낮춤)"]
    T8 --> T9["손끝 60 까지 내려 놓기 → 160 으로 빠짐"]
    T9 --> T10["'여기 있어요' → go_rest"]
```
- 휴지는 높이를 비전 절대 z 로 정합니다. 그래서 노란 선반 +30 보정을 끕니다(`_no_guard(abs_z=True)`).
- 그리퍼를 활짝 여는 건 휴지 작업뿐입니다(`special_task_manager.grip`).

### 6.5 닦기 (손등 흔들기, `special_skills.wipe_mirror`)

```mermaid
flowchart TD
    D0["확정 시각 t_req 기록"] --> D1["관찰 자세에서 손 경로 녹화<br/>t_req−4s ~ 손이 15 mm 안 1s 멈춤 (최대 +8s)<br/>기준 = 검지·중지·약지 끝 평균"]
    D1 --> D2["area: 중앙값 중심, PCA 주축 사각형<br/>5~95% 범위, 최소 45×30, 최대 400<br/>30 mm 간격 지그재그"]
    D2 -->|점 부족| D3["기본 지그재그 120×80, 3줄"]
    D2 & D3 --> D4["반경 680 밖 점 당김<br/>IK 안 닿으면 20 mm씩 (550 미만이면 포기)"]
    D4 --> D5["/assist/wipe_area 표시"]
    D5 --> D6["노란 선반 다시 보기 → 매직블록<br/>긴 축 +90° 로 손목 (짧은 쪽 65 집기)"]
    D6 --> D7["80 mm 벌림 → 위 → 순응으로 내려가 바닥 4 N<br/>60 mm 까지 20 N 으로 좁힘 → 들기<br/>블록 밑면↔TCP 거리 기록"]
    D7 --> D8["경로 시작점 위 (손끝 150)<br/>사람 시작 +5s 까지 기다림"]
    D8 --> D9{"손·팔이 경로 250 mm 밖<br/>1s 유지? (15s 안)"}
    D9 -->|아니오| D10["'손이 닦을 자리에 있어서 안 할게요'"]
    D9 -->|예| D11["내려감 → 블록 밑면이 식탁 위 10 mm"]
    D11 --> D12["amovesx 한 번 (순응 z 200)<br/>손 가까우면 MovePause, 15s 넘으면 중단<br/>z 힘 변화 > 5 N → 멈춤"]
    D12 --> D13["위로 → 블록 제자리 (집은 높이 +2 mm)"]
    D13 --> D14["'다 닦았어요' → go_rest"]
```

### 6.6 정지·재개

```mermaid
flowchart TD
    X1["엄지척 0.45s (RealSense 관찰 중 / 웹캠 큰 손)"] --> X0["safety_monitor.trigger"]
    X2["'멈춰' 음성"] --> X0
    X3["생존 신호 4s 끊김<br/>(pose_node, gesture_node, finger_pointer, task_manager)"] --> X0
    X4["/safety/manual_stop"] --> X0
    X0 --> X5["MoveStop (QSTOP) + /safety/stop=True"]
    X5 --> X6["task_manager: SafetyAbort → SAFETY_STOP<br/>stop 풀릴 때까지 대기, at_observe=False"]
    X6 --> X7{"해제"}
    X7 -->|"손동작 정지 + 120s 안 '계속'"| X8["reset + resume 자동"]
    X7 -->|"./resume.sh"| X8
    X8 --> X9["resume: 들고 있으면 임시 자리 → go_rest"]
    P1["손·팔이 TCP/작업 지점 200 mm 안"] --> P2["MovePause + /safety/pause<br/>'손을 조금만 떼 주세요'"]
    P2 --> P3["250 mm 밖 2s → 자동 MoveResume"]
```

### 6.7 전체 정리 (V, `_final_clear(skills.clear_all)`)

```mermaid
flowchart TD
    V0["V 0.45s → clear_all"] --> V1["run_plan(tm, 'clear', seats)<br/>table_planner (rule) + Executor"]
    V1 --> V2["그릇 → 보관 더미, 컵 → 임시 자리, 수저 → U 칸<br/>world DB 기록"]
    V2 --> V3["'정리 끝났어요. 오늘은 여기까지 할게요'<br/>_session_done = True"]
    V3 --> V4["go_rest → home() 만 → STATE DONE"]
    V4 --> V5["이후 요청 무시<br/>다시 하려면 run_real.sh 새로"]
```

### 6.8 홈 복귀 (`special_task_manager.home`)

```mermaid
flowchart TD
    H0{"이미 홈 (관절 3° 안)?"} -->|예| H9["홈"]
    H0 -->|아니오| H1{"TCP z < 445?"}
    H1 -->|예| H2["제자리에서 위로 450→400→350→300<br/>(IK 닿는 첫 높이, 80 mm/s)"]
    H1 -->|아니오| H3
    H2 --> H3{"1축이 홈과 30° 넘게 다름?"}
    H3 -->|예| H4["그 1축 그대로 팔 높이 접기<br/>(cross_high_j.table 의 2·3·5축, 4축 0)"]
    H4 --> H5["1축만 돌려 홈 쪽으로"]
    H5 --> H9
    H3 -->|아니오| H9
```

### 6.9 작업 뒤 쉬기 (`special_task_manager.go_rest`)

홈 경유(케이블 풀기) → 식탁 다시 보기(팀 `observe_table` = `scan_scene`, 인식 자세 2개. 시작 스캔 직후와 방금 본 경우는 생략) → 손 관찰 자세 → `OBSERVING`. **얼룩 찾기는 하지 않습니다.** `/spill/scan` 호출은 `call()` 에서 막습니다. `scan_scene` 은 그 실패를 무시하고 넘어갑니다.

### 6.10 세 손가락 (자리)

`SPECIAL_SEAT_CONFIRM_ONLY` 기본 true → `seat_confirm_only`: 자리 수와 좌표만 로그에 남기고 `world.set_seats` 로 저장합니다. 로봇은 움직이지 않고, 끝나도 손 관찰 자세를 유지합니다(NO_HOME).

---

## 7. DB 스키마 (`assist_world/world_store.py`, `~/data/assist_arm/world_state.db`)

```mermaid
erDiagram
    objects ||--o{ object_events : "object_id"
    locations ||--o{ objects : "location (storage)"
    storage_mirror }o--|| locations : "location"
    objects {
        INTEGER id PK
        TEXT cls
        TEXT place "table / storage / held"
        TEXT location "자리 이름 또는 seat1:rice_bowl"
        INTEGER level
        REAL x_mm
        REAL y_mm
        REAL z_mm
        TEXT status "active / missing"
        TEXT source "observed / task_log / skill / storage"
        INTEGER seen_count
        INTEGER miss_count
        REAL fill
        TEXT last_seen_at
        TEXT created_at
        TEXT updated_at
    }
    object_events {
        INTEGER id PK
        TEXT ts
        INTEGER object_id
        TEXT event "created observed picked placed refined missing reset_table"
        TEXT cls
        TEXT from_loc
        TEXT to_loc
        REAL x_mm
        REAL y_mm
        REAL z_mm
        TEXT ref "exec:작업 등"
        TEXT note
    }
    locations {
        TEXT name PK
        TEXT kind
        TEXT type
        REAL x_mm
        REAL y_mm
        REAL z_mm
        INTEGER max
        REAL diameter_mm
        TEXT extra_json
        TEXT updated_at
    }
    seats {
        INTEGER seat PK
        REAL x_mm
        REAL y_mm
        TEXT saved_at
        TEXT updated_at
    }
    storage_mirror {
        TEXT location PK
        INTEGER level PK
        TEXT object_type
        TEXT src_updated_at
        TEXT synced_at
    }
    action_log {
        INTEGER id PK
        TEXT ts_start
        TEXT ts_end
        TEXT task
        TEXT source
        TEXT args_json
        INTEGER ok
        TEXT note
    }
    skill_log {
        INTEGER id PK
        TEXT ts
        TEXT skill
        INTEGER success
        TEXT result_json
    }
    meta {
        TEXT key PK
        TEXT value
    }
    sync_state {
        TEXT key PK
        TEXT value
    }
```

매칭 규칙:
- **관찰** (`observe`): 같은 종류이고 xy 거리가 `match_radius`(60 mm) 안이면 같은 물체입니다. `bowl`(종류 모름)은 밥그릇·국그릇 둘 다와 맞습니다. 가까운 쌍부터 1:1 로 짝지어 좌표를 고칩니다. 짝이 없으면 새 물체를 만듭니다. 전체를 본 관찰에서 연속 2번 안 보이면 `missing` 이 됩니다.
- **잡기 직전 재인식** (`refine`): 60 mm 안 같은 종류가 없으면 None 입니다(다시 보거나 멈춤).
- **집기·놓기**: 실행기가 집고 놓을 때마다 직접 기록합니다(`world_recorder.install_executor_hooks`, `SpecialTaskManager.pick/place`). 식탁에서 집으면 `held`, 놓으면 `table` 이 되고 좌표가 바뀝니다. 보관 자리 이름이면 `storage` 입니다. 특수 동작은 `world_move` 로 기록합니다(`pour_spot_yellow`, `bottle_home`, `near_hand`).
- **선반 재고**: 현상 님 `assist_arm.db` 의 storage_inventory 를 읽기 전용으로 복사합니다(storage_mirror).
- **시작 스캔**: `place IN ('table','held')` 줄을 지우고 새로 셉니다. 선반 재고는 그대로 둡니다.
- **못 찾을 때**: 노란 선반 물건을 못 보면 같은 종류 중 `updated_at` 가 가장 최근인 줄의 좌표를 씁니다(`scan_views.wrap_detect`, `_db_dets`).

---

## 8. 좌표 변환

```mermaid
flowchart LR
    C["카메라 점 (mm)<br/>비전 camera_xyz_m / pts_cam_m"] -->|"T_tcp←cam<br/>T_gripper2camera_tcp174.npy"| T["TCP 좌표"]
    T -->|"T_base←tcp = posx (ZYZ, 그 순간)"| B["베이스 mm"]
    B --> Z["z + vision_z_offset (−12)"]
    Z --> R{"클래스"}
    R -->|"cup·그릇·접시"| R1["테두리 원 맞춤<br/>위 8 mm 띠 → 원 (반지름 실측과 다르면 고정 반지름)"]
    R -->|bottle| R2["몸통 Ø60 + 목 Ø40 원 두 개<br/>25 mm 안이면 평균"]
    R -->|tissue| R3["seg 마스크 점 xy 중앙값<br/>z 90% 분위"]
    R -->|magic_block| R4["윗면 PCA 긴 축 (yaw)"]
    R1 & R2 & R3 & R4 --> F["구역·클래스 필터 (in_region / in_workspace)"]
    F --> M["이동 목표: 노란 선반 구역이면 z +30<br/>반경 300 안이면 바깥으로"]
```

- 식: `베이스 = T_base←tcp(posx) · T_tcp←cam · [카메라 xyz, 1]` (`geometry.transform_to_base`). posx 는 TCP `GripperDA_v1`(플랜지 +Z 174) 기준입니다. 그래서 손눈 행렬도 TCP 174 기준이어야 합니다.
- 손눈 행렬 `assist_arm/config/T_gripper2camera_tcp174.npy` (2026-11-29, 은상 님 체스보드 25 mm 샘플 16개, cv2 DANIILIDIS, link_6 해에서 174 를 뺌):
  ```
  [[-0.9999 -0.0167  0.0029   33.69]
   [ 0.0168 -0.9998  0.0118   75.57]
   [ 0.0027  0.0118  0.9999 -149.90]
   [ 0       0       0         1   ]]
  ```
  보드 일관성: 중앙값 1.05 mm / 0.58°, 최대 3.46 mm / 2.13°. 예전 `robot_control/resource/T_gripper2camera.npy`(z −233.6)는 기준이 달라 84 mm 차이가 납니다.
- 테두리 원 맞춤은 두 곳에서 합니다. scene_bridge 는 안정 장면(서비스)에, scan_views 는 원본 프레임 다수결(`collect_raw`)에 씁니다. `refine_cam_mm` 은 중심을 카메라 좌표로 되돌려 넘깁니다.
- 반지름 기준(`rim_fit.RIM_RADIUS_MM`): cup 37.5, rice_bowl 55, soup_bowl 69.5, plate 114, bowl 60.
- 손 좌표(`rs_hand_node`): aligned depth 중앙값(5→15 px) → 카메라 → 같은 손눈 행렬 + posx(0.5 s 캐시) → 베이스.
- 웹캠 손(`finger_pointer`)은 호모그래피 `~/data/assist_arm/pointer_calibration.yaml` 로 바꿉니다. 이 파일은 지금 없습니다(12절).
- 팀 경로(`robot_io._detect_here`)의 보정 단계: 그릇은 테두리 높이 광선 보정(`rim_plane_xy`), 다음 `detect_xy_affine`(설정 없음 → 건너뜀), 수저는 3D 축 보정.

---

## 9. 안전

| 장치 | 내용 | 근거 |
|---|---|---|
| 정지 (래치) | 엄지척·'멈춰'·생존 신호 끊김(4 s)·manual_stop → MoveStop(QSTOP) + `/safety/stop`. 해제는 `/safety/reset`(허가만) + resume | `safety_monitor.trigger/on_reset` |
| 근접 일시정지 | 손·팔이 TCP 또는 작업 지점 200 mm 안 → MovePause, 250 mm 밖 2 s → 자동 재개 | `safety_monitor.tick`, launch |
| 도착 검사 | 이동 뒤 목표와 비교: 위치 5 mm(launch), 자세 2°, 관절 2°. 넘으면 '목표 자세 미도달'. 특수 동작 `mv` 는 3 mm·1°, 교시 `_raw_mv` 는 3 mm·1.5° | `robot_io.wait_motion`, `special_skills.mv`, `bottle_taught._raw_mv` |
| 미도달 자동 보정 | 직선이 미도달이면 ① 같은 목표 관절 이동 ② 위로 가는 이동은 40 mm씩 낮춰서 ③ TCP 180 이상이면 로봇 쪽 40·80 mm. 다 안 되면 원래 에러 | `special_task_manager._auto_fix_move` |
| IK 미리 확인 | 컨트롤러 ikin/fkin: 해 공간 8개 중 FK 1 mm 안, \|J5\| ≥ 10, \|J3\| ≤ 150 | `scan_views.ik_ok` |
| 높이 먼저 | 홈 가기 전 제자리에서 z 450 까지(못 가면 400/350/300) → 팔 접기 → 1축 | `home` |
| 든 채 이동 | 컵·물통은 숙이지 않음, 세운 채 위로 → 높은 관절 자세 3개, 철 프레임 위로 못 올리면 거부 | `_carry_upright`, `reach_fix` |
| 선 꼬임 방지 | 작업 끝마다 홈 경유, 스캔 중 몸통 크게 돌기 전후 홈, 노란 선반↔식탁은 늘 높은 관절 자세로 | `go_rest`, `scan_all`, `movel` |
| 방향 제한 | 노란 선반 갈 때 −y 쪽(1축 마이너스). +y(사람·노트북 쪽)로 안 지나감 | `arc_avoid: '+y'`, `cross_high_j.mid` |
| 영역 제한 | 직선 목표 반경 300 안 → 바깥으로. 손 옆 놓기는 x 250~800, y ±450. 닦기는 반경 680 안. 검출은 구역 밖·작업공간 밖 버림 | `movel`, `near_hand_spot`, `clip_reach`, `in_region` |
| 손끝 하한 | 닫은 손끝 접촉 TCP + 2 mm (식탁 71.2, 선반 63.0). 매직블록 든 동안에는 블록 밑면이 면 +1 mm 위 | `robot_io.check_tip_height`, 오버라이드 |
| yaw_guard | 수직 하향에서 그리퍼 yaw 와 yaw+180 중 지금 손목에 가까운 쪽 (6축 −360° 넘는 알람 1908 방지). 들고 있으면 잡을 때 선택 유지. 특수 동작 안에서는 끔 | `yaw_guard.choose`, `_no_guard` |
| 그리퍼 폭 | 휴지 말고는 30 mm 로 좁게 열고, 놓을 때도 물건 폭만큼 | `grip` |
| 닦기 안전 | 손 감시 1 s 끊기면 안 함, 손이 경로 250 mm 안이면 시작 안 함·멈춤, z 힘 5 N 넘으면 멈춤 | `wipe_mirror`, `replay` |
| 내려놓기 | 순응 제어로 천천히, 힘 변화 3~4 N 이면 멈춤 | `soft_down`, `cup_rim_place` |
| TCP 확인 | 시작할 때 TCP 이름이 GripperDA_v1 이 아니면 실행 거부 | `connect_robot` |
| 마무리 | V 뒤 홈에서 멈추고 요청 무시 | `_final_clear`, `on_request` |

---

## 10. 트러블슈팅

### 10.1 통합·환경
| 증상 | 원인 | 조치 |
|---|---|---|
| `TCP 불일치: 현재 '', 필요 'GripperDA_v1'` → BLOCKED | roboton 을 새로 켜서 ROS 쪽 TCP 가 비었고, 자동 선택도 거부됨 | 펜던트에서 TCP GripperDA_v1 적용, 자동 모드 → run_real.sh 다시 |
| `[점검 실패] ...` 로 시작 안 함 | preflight | 메시지대로 (랜선·roboton·RealSense USB·중복 실행) |
| `SAFETY STOP: heartbeat:task_manager` | CPU 부하로 4 s 넘게 생존 신호 없음 | resume.sh. 에뮬레이터·다른 카메라 화면 끄기 |
| `move_stop 서비스 없음 — 펜던트 비상정지 사용!` | bringup 이 없거나 죽음 | roboton 확인. 위급하면 펜던트 비상정지 |
| RealSense `device has been disconnected` / `VIDIOC_STREAMOFF` | USB 끊김, 또는 RealSense 를 두 곳에서 켬 | 케이블 확인. camera_only.sh·realsense 명령을 같이 켜지 않기 |
| 비전 토픽이 안 옴 | 도커와 호스트의 CycloneDDS 설정이 다름 | launch 가 호스트 xml 을 마운트함. `CYCLONEDDS_URI` 확인 |
| `finger_pointer: 캘리브레이션 없음` (계속 반복) | `pointer_calibration.yaml` 없음 | RealSense 콕은 됨. 웹캠 근접 감시가 꺼져 있음 (12절) |

### 10.2 스캔·비전
| 증상 | 원인 | 조치 |
|---|---|---|
| 자세마다 15 s 걸리고 "결과가 계속 달라짐" | 비전 CPU 약 0.6 장/초, 안정화 확정이 안 됨 | 정상 동작 (원본 다수결로 보충). 조명·가림 확인 |
| "특수 선반 배치 확인: ... 없음/자리 다름" | 노란 선반 물건이 기준 ±60 mm 밖 | 안내일 뿐 동작은 계속. 물건 자리 확인 |
| 노란 선반 물건 못 찾음 → DB 좌표 | 다시 보기에서 확정 안 됨 | 로그 `[인식] ... world DB 마지막 위치` 확인. `noscan` 이면 지난 스캔 고정 |
| 자세 간 좌표 차이 > 20 mm 경고 | 손눈·깊이 오차 | `logs/scan/*.jpg` 와 비교, `tools/handeye_check.py` |
| 컵이 카메라 쪽으로 쏠림 | 가까운 깊이 중앙값 | 테두리 원 맞춤(`pts_cam_m`)이 되는지 `/assist/perception/rim_fit` 확인 |

### 10.3 동작
| 증상 | 원인 | 조치 |
|---|---|---|
| `든 물건을 철 프레임(250) 위로 충분히 못 올려서 돌지 않음` | 물통·컵을 든 채 TCP 460 까지 못 올림 | 물건을 로봇 쪽으로. 컵은 300 이상이면 높은 관절 자세 경로로 감 |
| `목표 자세 미도달: 2xx mm` | 직선 경로가 막힘 | 자동 보정 로그 `[자동 보정]` 확인. 안 되면 물건 위치 바꾸기 |
| `닦는 중 위아래 힘 ... → 닿은 것으로 보고 멈춤` | 블록이 식탁에 닿음 / 순응 시작 튐 | hover_mm, 블록 밑면 거리 로그 확인 |
| `블록 밑면이 면에 닿음: TCP z=..., 최소 ...` | 선반 높이 가정과 실제 다름 | 블록 집은 높이 +2 로 놓도록 바뀜 (12-02) |
| `물통을 놓으려는데 그리퍼가 안 벌어져요` | 세게 쥔 뒤 여는 명령 무시 | 3번 재시도 후 실패. gripper.sh 로 열기 |
| `컵을 놓고 따를 수 있는 빈 자리가 없어요` | 후보·격자가 막힘 또는 IK 안 닿음 | 노란 선반 정리 |
| `물통 방향이 교시 때와 N° 달라요` | 물통이 교시 위치에서 30° 넘게 돌아감 | 물통을 (−593, 88) 근처로 |
| `가리킨 곳 근처에 그릇이 없어요` | 콕 120 mm 안에 그릇 없음 | 그릇 가운데를 콕 |
| `TaskFailed: 얼룩 찾기 꺼짐` 경고 | 일부러 막음 | 무시 |

### 10.4 손동작
| 증상 | 원인 | 조치 |
|---|---|---|
| 손동작이 전혀 안 먹음 | 손 관찰 자세가 아님 (`/assist/observing` false) | `OBSERVING` 상태 기다리기 |
| "지금 다른 일을 하고 있어요" | 작업 중 | 끝난 뒤 |
| 콕이 안 나옴 | 1 s 동안 15 mm 안에 못 머묾, 또는 직전 콕에서 40 mm 안 움직임 | 손끝을 멈추고, 다음 콕은 손을 옮겨서 |
| 두 손가락이 "먼저 한 손가락으로..." | 콕 선택이 없거나 10 s 지남 | 검지 콕부터 |
| 엄지척 오인식 정지 | | 120 s 안 '계속' 또는 resume.sh |
| 같은 요청이 두 번 안 감 | 3 s 쿨다운 | 기다리기 |
| V 뒤 모든 요청 무시 | 마무리 상태 | run_real.sh 다시 |

---

## 11. 실측값

| 대상 | 값 | 출처 |
|---|---|---|
| TCP GripperDA_v1 | 플랜지 +Z 174 mm | table_layout |
| 닫은 손끝 | TCP 아래 72 mm (플랜지 246) | table_layout |
| 식탁 면 z | −2.8 (네오프렌 3 mm, 접촉 TCP 69.2) | table_layout |
| 옆 선반 면 | 접촉 TCP 61.0 (z −10.8), 식탁보다 8 mm 낮음 | table_layout, ENV_ROBOT_SPEC |
| 노란 선반 면 | 식탁 + 30 mm | special_skills.yaml |
| 식탁 범위 | x 0~900, y ±325 | table_layout |
| 비전 z 보정 | −12 mm | table_layout |
| 손눈 일관성 | 1.05 mm / 0.58° (중앙값) | tcp174.json |
| 컵 | 높이 91, 바깥 Ø75~76, 벽 2, 안쪽 Ø≈71, 안쪽 깊이 87 | special_skills.yaml |
| 물통 | 몸통 Ø60 높이 105, 나사산 목 Ø40 높이 27, 합 132 (뚜껑 연 채), 뚜껑 Ø47, 돌 넣어 2 kg 가까이 | yaml, rim_fit |
| 물통 잡기 | 교시 p1 TCP z 89.93, 물통 축이 TCP 앞 17 mm | yaml |
| 매직블록 | 65 × 101 × 22 | yaml |
| 밥그릇 | Ø110, 높이 58, 안쪽 깊이 51 | table_layout |
| 국그릇 | Ø139, 높이 56, 안쪽 깊이 50 | table_layout |
| 접시 | Ø228, 높이 22, 안쪽 깊이 18 | table_layout |
| 숟가락·포크 손잡이 폭 | 13.55 / 13.6 | table_layout |
| 흰 철 프레임 (옆 선반 양 끝) | 250 (코드 주석) | special_task_manager |
| RG2 | 폭 0.1 mm 단위, 최대 ~110 mm, 힘 최대 40 N | gripper.py, yaml |
| 손 관찰 자세 시야 | 카메라 식탁 위 약 590, x 10~820, y −228~228 | yaml 주석 |
| 비전 속도 | CPU 약 0.6 장/초 (640×480) | launch 주석 |
| 휴지 상자 위 도착 오차 | 3.18 mm (→ 허용 5 mm) | launch 주석 |
| 마지막 스캔 (12-02 14:25) 노란 선반 | magic_block (−355, 56, 39), tissue_box (−468, −155, 144), tissue (−393, −172, 214) | logs/last_scan.json |

---

## 12. 확인 필요

코드와 요청 목록, 예전 문서를 맞춰 보며 다른 점과 정해지지 않은 점입니다.

1. **비전 폴더**: 요청 목록에는 `~/data/vision_jinjja` 로 되어 있습니다. 실제 launch 기본값은 `~/data/vision_ultra/Real_Ultra_Choijong` 의 `tableware_seg_depth_rim_v3.py` 입니다. vision_jinjja(amodal 노드)는 `camera_only.sh` 만 씁니다. HANDOFF_GEMINI.md 3절의 "vision_jinjja / amodal" 은 12-01 17:20 이전 내용입니다.
2. **휴지 seg 중심**: 코드는 seg 마스크 점 xy **중앙값**(z 는 90% 분위)입니다. `tissue_max_shift_mm` 는 설정에 없어 거리 제한이 없습니다. 커밋 `7313737` 의 "clamp 30 mm" 는 `82e0a45` 에서 풀렸습니다.
3. **물 따르기 120°**: 코드와 일치합니다. 다만 `pour.max_angle_deg: 130`, `first_angle_deg: 100` 같은 예전 키(수위 측정 방식 `special_skills.pour_water`)도 남아 있습니다. 노란 선반 흐름(`yellow.enable: true`)이면 쓰이지 않습니다.
4. **물통 몸통+목 원**: 일치합니다. 두 중심이 25 mm 안이면 평균, 아니면 몸통 → 목 순서로 씁니다. 설정의 `bottle_length_mm: 140`(예전) 과 `taught_bottle.bottle_h_mm: 132`(12-02) 가 함께 있습니다. 따르기 계산은 132 를 씁니다.
5. **옮기기 = 가리킨 지점**: `move_dish` 는 두 손가락 콕의 **검지 끝**에 놓습니다. 휴지·컵은 요청 때 본 **손바닥 중심**에 놓습니다(오프셋 0). 다만 `near_hand_spot` 은 웹캠 손바닥(`self.palm`)이 2 s 안에 있으면 그것을 먼저 씁니다. 웹캠 호모그래피 파일이 없어 지금은 거의 항상 요청 때 본 RealSense 손바닥입니다.
6. **닦기 최소 4.5×3 cm**: 일치합니다(`area_min_mm: [45, 30]`). 코드 기본값(60×40)은 설정이 덮어씁니다.
7. **노란 선반 p1 자세**: `yellow_close` 관절 `[-178.19, 3.85, 72.73, 0.76, 103.82, -267.85]` 로 일치합니다. 6축이 −267.85° 라 홈 0° 에서 크게 돕니다. 케이블 상태를 확인해 주세요.
8. **얼룩 찾기 없음, 작업 뒤 재스캔만**: 일치합니다. 다만 다시 보기는 노란 선반이 아니라 **식탁 인식 자세 2개**(`waypoints.table_detect_views`) 입니다. 시작 스캔 직후 한 번은 생략합니다.
9. **웹캠 근접 감시 꺼짐**: `~/data/assist_arm/pointer_calibration.yaml` 이 없습니다. 그래서 `finger_pointer` 가 `/user/hand_table` 을 내지 않습니다(오늘 로그 29회). 로봇이 움직이는 동안(관찰 자세 아님)에는 safety_monitor 의 200 mm 일시정지에 들어갈 손 데이터가 없습니다. 닦기만 자체 감시를 켭니다. 이동 중 정지는 웹캠 엄지척(큰 손)과 펜던트 비상정지에 기댑니다. 호모그래피 보정이 필요한지 정해 주세요.
10. **철 구조물 높이**: `special_skills.yaml` 주석은 "철 구조물 150", 코드(`_carry_upright`)는 "흰 철 프레임 250"(carry_min_z 460 의 근거)입니다. 실측을 확인해 주세요.
11. **world DB 이중 기록 위험**: `run_real.sh` 는 world_bridge 를 직접 띄웁니다. 도커 `assist-world-db` 를 같이 켜면 같은 `world_state.db` 에 두 bridge 가 씁니다. 또 도커 이미지 소스 기본값이 `~/data/ho3_test/repo`(11-30) 라서 integ 코드와 다릅니다.
12. **env-robot-spec 의 skill_server**: `~/data/team_repo/env-robot-spec` 에는 `robot_io.py` 와 문서만 있고 skill_server 는 없습니다. 그 `robot_io.py` 도 integ 사본과 다릅니다. 이 README 는 integ 사본 기준입니다.
13. **물 따르기 컵 잡기 방식**: HANDOFF 7절(12-01 15:4x)은 "컵은 위에서 감싸 잡기"였습니다. 지금 코드는 **테두리 집기**(`cup_rim_grip: true`, 30 mm 벌림, 테두리 아래 32 mm, 15 N) 입니다.
14. **손동작 확정 시간**: yaml 에는 `confirm_frames: 15` 가 남아 있습니다. 하지만 `confirm_mode: time` 이라 초(0.45 / 0.9)로 판단합니다. `motion_labels`(wipe, drink)는 yaml 에 없고 코드 기본값입니다. `stabilize` 는 yaml 에서 false 입니다(코드 기본 true).
15. **세 손가락 기준점**: features 주석은 "새끼손가락", router 주석은 "세 손가락 붙여서" 입니다. 코드는 3개 → **중지 끝(12)** 입니다.
16. **dry_run 시작 스캔**: launch 는 dry_run 이면 시작 스캔을 끕니다. `run_real.sh dry` 는 `scan_on_start` 를 따로 주지 않으므로 스캔하지 않습니다.
17. **cobot2_ws 사본**: `~/cobot2_ws/src/cobot2/assist_arm` 은 integ 사본보다 오래됐습니다(rim_fit·tcp174 행렬 없음). 그쪽으로 빌드하면 좌표가 84 mm 어긋납니다.

---

## 13. 12-02 오후 변경 (17시 이후, 로컬 커밋 순서)

| 커밋 | 내용 | 이유 |
|---|---|---|
| 62ab48f | 물통 p1 재교시 [-500.64, 95.31, 97.89, 36.99, -90.77, -89.79], 잡는 z 가 비전 물통 윗면 z(교시 141.5)를 ±15 mm 따라감, 입구 = 잡은 TCP 위 54.1 | 손목 depth 실측(p1): 축 TCP 앞 34.6 mm (설정 17), 입구 z 152 → 물이 컵 옆으로 |
| 35ea2b9 | bottle_h_mm 130 | 형님 자 실측 |
| f99582b | 물통 놓기: 바닥 닿으면 순응 끄고 2 mm 들기 → busy 대기 → 열기, 매번 RG2 상태·너비 로그, 마지막 1회 90 mm, launch PYTHONUNBUFFERED | RG2 안전 회로로 안 열림 (14:30 로그) |
| d6474f7 | grasp_back_mm 15 (물통 덜 깊이 잡기), 놓기 안전 회로면 툴 z 반대로 4 mm 빼고 재시도 | 물통이 손가락 안쪽 링크에 눌려 safety_circ1 |
| 04afb64 | measure_grip: 잡고 30 mm 든 직후 손목 depth 로 물통 목 원 맞춤 → 실제 축(앞·옆)·입구 높이로 따르기 계산 (±25 넘으면 설정값) + 시험 fixture | 덜 깊이 잡으니 축 위치가 실행마다 달라짐 |
| f096d05 / 138e6ad | pour.yellow.pour_target_offset_mm [로봇 쪽, 물통 쪽] = [7, 7] | 물이 로봇 먼 쪽·물통 반대쪽으로 5~10 mm |
| cfa160b | 그릇 놓기 마지막 15 mm 순응(10 mm/s, 4 N) → 순응 끔 → 30 mm 벌림(확인) → 위로 (`scan.soft_place_dishes`) | 형님 규칙: 살살 내리고 좁게 벌리기 |
| f41dbd0 | scene_bridge 원 맞춤 물체는 fill=-2 → 실행기 테두리 평면 재투영 생략 (`scan.skip_rim_replane`); 그릇 원 맞춤 반지름이 실측과 5 mm 넘게 다르면 고정 반지름 | 이중 보정으로 그릇 중심 ~9 mm 밀림 |
| 2476f64 | 그릇 집기 직전 바로 위(380 mm)에서 다시 보기 (`scan.grasp_refine_view`, 현상 님 refine_target), 인식 자세 간 20 mm 넘게 다르면 경고 | 한 인식 자세 값이 27~33 mm 틀려 빈손 |
| 2e9a1ee | move_dish 새 흐름 (6.2) | 형님 설계: point1 위에서 고르고 point2 위에서 빈자리 확인 |

남은 것:
- 콕 옮기기 새 흐름 실물 시험. 두 보기 자세 IK 미확인 (roboton 꺼져 있었음, 비슷한 (615, 100, 227) 은 8/8 닿음).
- 현상 님 RL 연동 4조건: ① 진짜 `planner_policy.py` ② `assist_arm/policies/*.npz` ③ launch 의 `planner_mode: 'rule'` → `'rl'` ④ `SPECIAL_SEAT_CONFIRM_ONLY=false`. move_dish 는 RL 안 씀.
- 현상 님 docs/env-robot-spec 9b47bcc 의 나머지 (놓기 쥔 방향 돌리기, release_then_lift, 관절 한계 J2 95·J3 135, 새 자리 좌표, table_detect_adaptive) 는 안 가져옴.

---

## 14. 음성(보조) 연동 — 통합 브랜치 `integrate/gesture-voice` (12-03)

손동작이 메인이고, 음성은 **"테이블 전체 세팅"·"전체 치우기" 두 명령만** 맡습니다. `use_voice:=false`(기본)면 launch 가 띄우는 것이 통합 전 ho_final 과 같습니다(노드·파라미터·환경변수·도커 명령 비교로 확인).

### 14.1 층 구조 (입력 종류는 인식층에서 갈리고, 실행은 하나)

```mermaid
flowchart TD
    subgraph P["인식층"]
        HP["hand_perception<br/>RealSense 손 21점"]
        VB["voice_dev_bridge (use_voice)<br/>voice.py 호출어 + STT 원문"]
    end
    subgraph I["해석층"]
        IN["intent_node<br/>gesture_node · finger_pointer · request_router"]
        VG["voice_gate (use_voice)<br/>YAML 두 명령 · gesture 우선 · 신뢰도 · 확인"]
    end
    subgraph E["실행층"]
        TM["task_manager (special_task_manager)<br/>seat_setting / clear_all 특수 동작"]
    end
    HP -->|"/rs/landmarks, /rs/hand_table"| IN
    VB -->|"/voice/stt_text"| VG
    T["시험: /voice/text_in"] --> VG
    IN -->|"/assist/request<br/>source=gesture/poke/combo"| TM
    VG -->|"/assist/request<br/>source=voice"| TM
    IN -.->|"/user/gesture, /assist/select_state"| VG
    TM -.->|"/assist/state"| VG
    VG -->|"/voice/command (안전 단어 문장만)"| SM["safety_monitor<br/>'멈춰' 정지 · '계속' 재개"]
```

| 음성 (`assist_voice/config/voice_commands.yaml`) | 요청 (`/assist/request`) | 같은 손동작 |
|---|---|---|
| `table_full_setup`: 전체 세팅 / 테이블 세팅 / 상 차려줘 / 식사 준비 / "N명 준비해 줘" | `seat_setting {people_count: N, target_seats: [1..N]}` (번호 상차림, 좌표는 `table_layout.yaml` `numbered_seating`) | 세 손가락 콕은 `seat_setting {seats}` (자리 확인만) |
| `table_full_clear`: 전체 치우기 / 다 치워줘 / 정리해줘 | `clear_all {}` | V |

- 동작 로직은 실행층 하나에만 있습니다. 음성은 손동작과 같은 입구로 요청만 보냅니다. RL 정책(현상 님)이 `seat_setting`·`clear_all` 에 들어오면 음성도 그대로 그 동작을 씁니다.
- **지금 상태**
  - 음성 번호 상차림(상엽 님 e1d1162a): 1명 → 1번, 2명 → 1·2번, 3명 → 1·2·3번 자리에 밥그릇·국그릇·숟가락·포크를 사진 좌표대로 놓습니다. 인원을 안 말하면 "몇 명 준비할까요?" 를 묻습니다. 좌표가 `calibrated: false` 인 동안은 `dry_run:=true` 에서만 되고 실물은 실행기가 거부합니다.
  - 세 손가락 콕 `seat_setting {seats}` 은 `SPECIAL_SEAT_CONFIRM_ONLY=true` 라 자리 확인만 하고 로봇은 움직이지 않습니다.
  - `clear_all` 은 규칙 기반 정리(`planner_mode: rule`)가 실제로 움직이고, 끝나면 마무리합니다. V 와 같습니다.
- **충돌 규칙**(`voice_gate`)
  - 손동작 확정이나 손동작 요청 뒤 2 s 동안은 음성을 거부합니다.
  - 콕으로 고르는 중이면 거부합니다.
  - 음성이 일치해도 0.5 s 기다리고, 그 사이 손동작이 오면 음성을 취소합니다.
  - 실행기가 `OBSERVING/IDLE/HOME` 이 아니면 거부합니다. 큐에 쌓지 않고 `/voice/gate_log` 와 로그에만 남깁니다.
- **신뢰도**: 문구 일치 점수(×STT 신뢰도)가 `min_confidence` 0.75 보다 낮거나, 부정("치우지 마")이거나, 두 명령이 섞이면 실행하지 않습니다.
- **확인 단계**: `voice_confirm:=true` 면 실행 전에 "…할까요?" 를 묻고, '네' 를 들어야 실행합니다(8 s).
- **안전 단어**: "멈춰/정지/스톱"은 명령으로 실행하지 않습니다. 안전 단어가 든 문장만 `/voice/command` 로 넘기고 기존 safety_monitor 가 정지합니다. 다른 문장은 넘기지 않습니다(router 도 `/voice/command` 를 해석해서 두 번 나가지 않게).

### 14.2 실행·시험

```bash
ros2 launch assist_special real_gesture.launch.py                                  # 손동작만 (통합 전과 같음)
ros2 launch assist_special real_gesture.launch.py use_voice:=true                  # + 음성 (마이크)
ros2 launch assist_special real_gesture.launch.py use_voice:=true voice_mic:=false # + 음성 (마이크 없이 텍스트)
#   voice_confirm:=true  voice_min_confidence:=0.8
ros2 launch assist_voice voice.launch.py mic:=false                                # 음성 gate 만 (로봇·카메라 없음)

ros2 topic pub --once /voice/text_in std_msgs/msg/String "{data: '두 명 준비해 줘'}"
ros2 topic pub --once /voice/text_in std_msgs/msg/String "{data: '전체 세팅'}"   # → "몇 명 준비할까요?" → '세 명'
ros2 topic pub --once /voice/text_in std_msgs/msg/String "{data: '전체 치우기'}"
ros2 topic echo /assist/request      # task: seat_setting / clear_all, source: voice
ros2 topic echo /voice/gate_log      # 실행/거부 이유
```

마이크는 voice 브랜치 `voice.py`(voice_processing 호출어 + STT, `share/voice_processing/resource/.env` 의 `OPENAI_API_KEY`)를 씁니다. `voice_dev/` 는 독립 음성 시험용입니다(`docs/VOICE_README.md`). 번호 상차림 좌표 보정은 `docs/VOICE_MEAL_INTEGRATION.md` 를 보세요. `intent_node` 안의 `voice_command_node` 는 `enabled: false` 그대로 둡니다(마이크는 `voice_dev_bridge` 하나만).
