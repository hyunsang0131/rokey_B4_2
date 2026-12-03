# RL_final — 강화학습 상차림·정리 실물 시험 (M0609 + RG2 + RealSense)

두산 **M0609** 협동로봇(그리퍼 OnRobot **RG2**, 손목 **RealSense D435i**)이 선반의 식기(국그릇·밥그릇·접시·숟가락·포크)로
식탁 자리 1·2·3에 **상차림**하고, 식사 뒤 다시 선반으로 **정리**한다. 무엇을 어디로 옮길지는 **강화학습(PPO) 정책**이
정하고, 인식·집기·놓기는 실물에서 맞춘 실행기가 한다.

- 실행: `ros2 launch assist_arm rl_test.launch.py` 하나로 로봇·카메라·인식·물체 위치 DB·시험 노드가 켜진다.
- 정책: `src/cobot2/assist_arm/policies/task3g_L2_A_s96.npz` (현재 기본).
- 이 브랜치는 로컬 작업 브랜치 `feat/v2.2-planner-db` 를 그대로 올린 것이다 (2026-12-03 기준).

---

## 목차
1. [시스템 구성](#1-시스템-구성)
2. [폴더 구조](#2-폴더-구조)
3. [환경 준비](#3-환경-준비)
4. [빌드](#4-빌드)
5. [실행 — RL 실물 시험](#5-실행--rl-실물-시험)
6. [작업 배치 (좌표)](#6-작업-배치-좌표)
7. [강화학습 플래너](#7-강화학습-플래너)
8. [인식](#8-인식)
9. [실행기 — 집기·놓기](#9-실행기--집기놓기)
10. [DB](#10-db)
11. [주요 설정](#11-주요-설정)
12. [시험](#12-시험)
13. [도구](#13-도구)
14. [알려진 한계](#14-알려진-한계)
15. [문서](#15-문서)

---

## 1. 시스템 구성

```
 RealSense D435i (손목) ──► yolo-detection 컨테이너: assist_detection 서비스 (/assist/get_3d_position)
                                │  YOLO 분할(merged_v2) + 시간 안정화·겹침·포갬 처리 → 물체별 3D
                                ▼
 rl_table_test (task_manager) ─ TaskManager(robot_io) ─ Executor ─ TablePlanner(RL 정책 / 규칙)
        │  /rl_test/command       │ 인식 자세·다시 보기·집기·놓기     │ 다음 동작 1개 결정
        │                         ▼
        │                  두산 드라이버 (m0609_rg2_bringup)  ── M0609 + RG2(Modbus)
        ▼
 world_bridge (assist_world) ── 물체 위치 DB (~/data/assist_arm/world_state.db)
 재고·작업 기록 DB (~/data/assist_arm/assist_arm.db)
```

| 노드 | 패키지 | 하는 일 |
|---|---|---|
| `bringup` (include) | `m0609_rg2_bringup` | 두산 드라이버 (real, 192.168.1.100) |
| `camera` | `realsense2_camera` | 1280×720 30 fps 컬러, 848×480 깊이(컬러에 정렬), 점구름 |
| `assist_detection` | `assist_yolo` (컨테이너 `yolo-detection` 안) | 인식 서비스. 런치가 `docker exec` 로 켜고 끔 |
| `world_bridge` | `assist_world` | 우리 DB 를 읽기만 해서 물체 위치 DB 로 옮김, 식탁 스냅샷 반영 |
| `rl_table_test` (`task_manager`) | `assist_arm` | 시험 노드. 명령을 받아 세팅·정리. 로봇을 움직이는 유일한 노드 |

---

## 2. 폴더 구조

```
src/cobot2/
├─ assist_arm/                     # 실행기·플래너·인식 연동 (주 패키지)
│  ├─ assist_arm/execution/
│  │   ├─ task_manager.py          # ROS 노드 베이스 (매개변수, 서비스, 작업 루프)
│  │   ├─ robot_io.py              # 로봇 이동·집기·놓기·인식 호출 (실물 보정 대부분 여기)
│  │   ├─ executor.py              # 플래너 결정 1개를 실제 동작으로 (선반 확인, 포갬 밀기, 빈자리 등)
│  │   ├─ table_planner.py         # 다음 동작 후보·쉴드(안전 조건)·규칙 플래너·도달 모델
│  │   ├─ planner_policy.py        # RL 정책(numpy MLP) 불러오기·선택
│  │   ├─ planner_features.py      # 정책 입력 특징 (v5)
│  │   ├─ perception_v2.py         # 선반 수저 배정·더미 구성 추정·빈자리·주변 비키기 계획
│  │   ├─ utensil_grasp.py         # 수저 3D 축 집기·수평 놓기 계산
│  │   ├─ held_utensil.py          # 쥔 수저 재기 (높이·기울기·잡은 거리)
│  │   ├─ dish_nudge.py            # 국그릇 안 밥그릇 밀기 계획
│  │   ├─ skills.py                # 작업 목록 (clear_all, seat_setting, move_dish …)
│  │   └─ rl_table_test.py         # RL 실물 시험 노드 (/rl_test/command)
│  ├─ config/
│  │   ├─ table_layout.yaml        # 식탁·선반·자리·식기 크기·보정값 (가장 중요)
│  │   ├─ waypoints.yaml           # 관절 자세 (홈, 인식 자세, 선반 자세)
│  │   ├─ assist_arm.yaml          # 노드 매개변수 (속도, 플래너 모드 등)
│  │   └─ T_gripper2camera_tcp174.npy/.json   # 손눈 행렬 (TCP 174 기준)
│  ├─ launch/rl_test.launch.py     # ★ 실물 시험 런치
│  ├─ policies/                    # 배포 RL 정책 (+ 학습 설정·해시)
│  ├─ tools/rl/                    # 학습 환경(table_env)·학습·평가 스크립트
│  ├─ tools/                       # 보정·확인 도구 (handeye_check, utensil_check, grasp_calib …)
│  └─ test/                        # 단위 시험 (pytest)
├─ assist_arm_msgs/                # 메시지 (TaskRequest 등)
├─ assist_world/                   # 물체 위치 DB 노드 (호연 DB_1130 + 가운데 접시 좌표 수정)
├─ yolo_container/                 # 인식 컨테이너 소스 (assist_yolo: 인식 서비스·후처리)
└─ robot_control/                  # RG2 그리퍼 (Modbus)
docs/                              # 설계·RL 결과·검증 문서
docker/assist_world/               # world DB 컨테이너 (선택)
```

---

## 3. 환경 준비

| 항목 | 값 |
|---|---|
| OS / ROS | Ubuntu 24.04, ROS 2 Jazzy, Python 3.12 |
| DDS | `ROS_DOMAIN_ID=80`, `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`, `CYCLONEDDS_URI` (로봇 망) |
| 로봇 | M0609 192.168.1.100, 펜던트 TCP **`GripperDA_v1`**(플랜지 +174 mm), 자동 모드 |
| 펜던트 관절 제한 | J2 ±95°, J3 ±135°, J5 ±135° (플래너 도달 모델도 같은 값) |
| 그리퍼 | RG2, Modbus 192.168.1.1:502 (`robot_control.onrobot.RG`) |
| 카메라 | 손목 RealSense D435i |
| 언더레이 | `~/cobot2_ws/install` (두산 `dsr_*`, `onrobot_rg_msgs`, `m0609_rg2_bringup`) |
| 인식 컨테이너 | 이름 `yolo-detection` (GPU). 마운트: `~/corecode/yolo_train → /yolo_train` (모델 `/yolo_train/merged_v2/best.pt`), `~/cobot2_ws/src/cobot2/yolo_container → /ros2_ws/src` |
| 데이터 | `~/data/assist_arm/` (DB, 자리 파일, 쥔 수저 기준, RL 결과) |

`~/.bashrc` 예시 (이미 있으면 생략):

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$HOME/.config/cyclonedds/cyclonedds.xml
alias sod2='source ~/cobot2_ws/install/setup.bash; export PYTHONPATH=$PYTHONPATH:~/cobot2_ws/install/dsr_common2/lib/dsr_common2/imp'
```

인식 모델 클래스 (`merged_v2/best.pt`): `rice_bowl, soup_bowl, plate, cup, spoon, fork, bottle, magic_block, tissue, tissue_box`

---

## 4. 빌드

```bash
cd ~/rokey_B4_2
source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash
colcon build --packages-select assist_arm_msgs od_msg robot_control assist_arm assist_world
```

인식 컨테이너 쪽 코드(`yolo_container/assist_yolo`)를 바꿨으면, 마운트된 사본으로 복사한 뒤 컨테이너 안에서 빌드한다.

```bash
cp -r src/cobot2/yolo_container/assist_yolo/assist_yolo/*.py ~/cobot2_ws/src/cobot2/yolo_container/assist_yolo/assist_yolo/
docker exec yolo-detection bash -lc "cd /ros2_ws && source /opt/ros/jazzy/setup.bash && colcon build --packages-select assist_yolo --merge-install"
```

---

## 5. 실행 — RL 실물 시험

> 로봇이 움직인다. 펜던트 비상정지 담당자를 세우고, 처음에는 펜던트 속도를 20~30 % 로 둔다.

### 5.1 터미널 순서

**터미널 1 — 전부 켜기**

```bash
sod2
source ~/rokey_B4_2/install/setup.bash
ros2 launch assist_arm rl_test.launch.py
```

약 12 초 뒤(`start_delay`) 시험 노드가 뜨고 홈 → 선반 재고를 `rl_test_inventory` 로 넣고(`seed`) 명령을 기다린다.

**터미널 2 — 명령**

```bash
source ~/rokey_B4_2/install/setup.bash
ros2 topic pub --once /rl_test/command std_msgs/msg/String "{data: 'set 1 3'}"   # 자리 1·3 세팅
ros2 topic pub --once /rl_test/command std_msgs/msg/String "{data: 'clear'}"     # 세팅한 자리 정리
```

| 명령 | 하는 일 |
|---|---|
| `set 1 2 3` | 고른 자리(1·2·3 중) 세팅. 자리 좌표는 `seat_presets`, 1, 2 … 로 다시 번호를 매겨 플래너에 넘김 |
| `clear` | 저장된 자리(`~/data/assist_arm/seats.yaml`) 정리 |
| `seed` | 선반 재고 DB 를 `rl_test_inventory` 로 다시 넣음 (선반을 손으로 다시 채운 뒤) |
| `inv` | 지금 DB 재고 보기 |
| `home` | 홈으로 |
| `scan` | 식탁 스냅샷만 (물체 위치 DB 반영) |
| `stop` | 지금 동작 취소 |

### 5.2 런치 인자

| 인자 | 기본 | 설명 |
|---|---|---|
| `robot` | true | 두산 드라이버도 켬. 따로 켰으면 `false` |
| `robot_ip` | 192.168.1.100 | |
| `camera` | true | RealSense |
| `detection` | true | 컨테이너 인식 서비스 (런치 종료 때 같이 끔) |
| `seg_view` | false | 은상 디버그 화면 + rqt_image_view (화면 전용) |
| `seats` | '' | `1,3` 이면 켜자마자 세팅 |
| `seed` | true | 시작 때 재고 넣기 |
| `speed` | normal | slow / normal / full |
| `planner` | rl | rl / expose_rule / rule |
| `world` | true | world_bridge (물체 위치 DB) |
| `dry_run` | false | 로봇·카메라 없이 흐름만 (가짜 검출) — **실제 DB 를 쓰므로 주의** |
| `start_delay` | 12.0 | 드라이버·인식이 뜰 시간 |

### 5.3 한 번의 명령에서 일어나는 일
1. **선반 확인** (세팅·정리 모두, 명령마다): 교시 자세 `shelf_top` 에서 수저 구역을 3D 축으로 보고 U1~U6 재고를 다시 배정,
   그릇 더미마다 바로 위(선반 위 480 mm)에서 내려다보고 맨 위 종류·국그릇 안 밥그릇·바닥 깊이로 더미 구성을 정해 DB 를 맞춘다.
2. **식탁 확인**: `table_top` 에서 보고, 화면 끝에 잘린 물체는 옆 자세(`table_top_left/right`) → 그래도 잘리면 바로 위에서 다시 본다.
   끝내 못 본 물체는 버리지 않고 "애매" 로 남겨 집지 않는다.
3. **플래너**가 다음 동작 1개를 고른다 (RL 정책 → 쉴드를 통과한 후보 중 선택).
4. **실행기**가 집기 직전 그 물체 바로 위에서 다시 보고 집고, 목적지에 놓는다. 1 → 4 를 할 일이 없을 때까지 반복.
5. 끝나면 식탁 스냅샷(물체 위치 DB) → 홈.

---

## 6. 작업 배치 (좌표)

로봇 베이스 기준 mm. 식탁 면 z = `table_z_mm` −2.8 (네오프렌 3 mm 위).

| 구분 | 이름 | 위치 | 비고 |
|---|---|---|---|
| 자리 | 1 | (400, −265) | −y (선반 쪽) |
| | 2 | (400, 265) | +y |
| | 3 | (670, 0) | 맞은편 (fit_seat 뒤 (650, 0)) |
| 선반 더미 | stack_A | (130, −400), z −8 | 국그릇, 최대 4 (국 3 + 맨 위 국그릇 안 밥 1) |
| | stack_B | (300, −400), z −8 | 밥그릇, 최대 3 |
| | stack_C | (490, −477), z −8 | 접시, 최대 3 |
| 수저 칸 | U1~U3 / U4~U6 | x 90·140·190 / 240·290·340, y −563 / −568 | 숟가락 / 포크 (가상 칸 — 실제로는 구역 안 아무 순서) |
| 임시 칸 | temp_1 | (170, −110) | 식탁 위 |
| | temp_2 | (190, 70) | 식탁 위 (J3 135° 한계 안) |

자리 하나의 세팅 (사람 기준 왼쪽부터 밥 → 국 → 숟가락 → 포크, `seat_layout` [u, v]):
밥그릇 (70, 90), 국그릇 (70, −45), 숟가락 (20, −145), 포크 (20, −182). 수저 손잡이는 사람 쪽을 향한다.
가운데 공용 접시는 자리들 가운데에서 다른 식기와 간격을 지키는 가장 가까운 곳(`center_xy`).

시작 재고 `rl_test_inventory`: A [국, 국, 국, 밥(국그릇 안)], B [밥, 밥], C [접시], U1~U3 숟가락, U4~U6 포크.

---

## 7. 강화학습 플래너

- 방식: **순수 PPO** (새 모델, 보상만으로 학습). 정책은 numpy MLP 로 실행 (`planner_policy.py`, torch 불필요).
- 매 단계 플래너가 **쉴드를 통과한 후보 동작**(최대 K=48)을 만들고, 정책이 그중 하나를 고른다. 쉴드에 걸린 동작
  (위에 식기가 얹힌 식기, 위아래 모르는 포갬, 그릇 안 수저, 손가락 틈 부족, 도달 불가, 놓을 자리 없음 …)은 정책이 고를 수 없다.
- 정책 입력 특징 v5 (`planner_features.py`), 학습 환경 `tools/rl/table_env.py` (설정은 `config/table_layout.yaml` 을 그대로 읽음).
- `planner_mode`: `rl`(기본) / `expose_rule`(드러내기 규칙) / `rule`. 정책을 못 불러오면 규칙으로 실행하고 경고한다.

| 정책 | 내용 |
|---|---|
| **`task3g_L2_A_s96.npz`** (기본) | 새 식탁 배치(식탁 x 0~900, y ±325, 자리 1·2·3)에서 재학습. 작업 3g(예외 상황 포함), 밀기 없음(A), 시드 96, 1,114,112 스텝. 검증 G1~G3 통과 |
| `task3g_A_s95.npz` | 예전 배치 3g 정책 (11-28~29 기본) |
| `task3f_s82.npz` | 3f 정책 (비교·예비) |

**최근 평가** (2026-12-02, 지금 배치·지금 플래너, 시뮬레이터 장면 종류별 400개, 규칙 → RL)

| 장면 | 완료 | 동작 수 RL − 규칙 |
|---|---|---|
| 실제 재고 (demo_inventory) | 400 → 400 | 이득 (음수) |
| 부분 세팅 (mixed_partial) | 400 → 400 | 이득 |
| 그릇 안 수저 (contained) | 400 → 400 | 같음 |
| 예외 상황 (exceptions) | 355 → 355 | 이득 |
| 세팅 자리 장애물 (exceptions_set) | 348 → 358 | 이득 |

쉴드 위반 0. 자세한 근거·이전 결과: `docs/RL_RESULTS_*.md`, `docs/RL_VERIFY_2026-11-28g.md`, `policies/README.md`.

> 보관 칸 좌표·개수나 자리 좌표를 크게 바꾸면 다시 학습해야 한다. (temp_2 를 (190, 70) 으로 옮길 때는 평가로 영향 없음을 확인함)

학습·평가 (별도 venv, gymnasium 필요):

```bash
cd ~/rokey_B4_2/src/cobot2/assist_arm
PYTHONPATH=. ~/.venvs/rl/bin/python tools/rl/evaluate_3g.py --help
```

---

## 8. 인식

### 8.1 인식 서비스 (`yolo_container/assist_yolo`)
`/assist/get_3d_position` (od_msg/SrvDepthPosition). 요청 규약:

| 요청 | 응답 |
|---|---|
| `all:a,b` / `alle:a,b` | 물체마다 [x, y, z, score, class, fill] (+ `alle` 는 화면 끝 잘림 표시) |
| `grasp:spoon,fork` | 수저 3D 축 (머리 끝, 방향, 길이, 위아래·애매, 손잡이 폭) |
| `held:spoon` | 쥔 수저 윗면 3D 점 (놓을 높이·잡은 거리 재기) |

후처리 (`stabilize.py`, 약 2 초 20장): 같은 종류 조각 제거 → 가려 나뉜 조각 합치기 → 다른 종류 중복 제거 →
수저는 그릇 위 → **다른 종류 작은 그릇이 큰 그릇 안이면 작은 쪽이 위**(국그릇 안 밥그릇) → 겹침 앞뒤 판정 →
시간 추적·다수결. 그릇 z = 보이는 가장 낮은 안쪽 면(바닥), 바닥이 가려지면 고리 깊이. 카메라 내부값은 늘 최신 camera_info.

### 8.2 실행기 쪽 인식 (`robot_io.py`)
- 테두리 높이 광선 보정: 상자 중심 광선을 테두리 높이에서 잘라 xy (비스듬히 볼 때 바닥 깊이로 구하면 중심이 밀림).
- 자세별 결과 합치기(`merge_views`), 잘린 물체 다시 보기(옆 자세 → 바로 위), 집기 직전 바로 위(카메라 380 mm) 다시 보기.
- 선반 더미 구성 추정(`perception_v2.infer_stack`): 맨 위 종류 + 바닥 깊이 + DB 사전정보.
- 포갬 위아래: 높이 차가 5 mm 미만이거나 작은 그릇이 큰 그릇 테두리 안이면 작은 쪽이 위 (실물만).

---

## 9. 실행기 — 집기·놓기

| 기능 | 내용 | 설정 |
|---|---|---|
| 테두리 집기 | 로봇 쪽 테두리를 잡음. 미리 좁혀 내려감(두께 + 여유 8×2) | `grip_preopen`, `rim.depth_mm` |
| 빈손 감지 | 집은 뒤 RG2 '잡힘 감지' 비트로 확인, 빈손이면 놓지 않고 실패 | `grip_check` |
| 놓을 때 쥔 쪽 돌리기 | 옆 식기·관절 한계에 걸리면 그릇 중심 기준 15° 씩 돌림. 손목 기울기 보정 식기는 받침 쪽을 쥠 | `grip_clearance_mm`, `place_rotate_extra_mm` |
| 손목 기울기 보정 | 벽이 벌어진 식기는 쥔 반대쪽이 내려감 → 놓을 때 손목을 그만큼 돌려 수평 | `rim.hold_tilt_deg` 밥 10.6°, 국 7°, 접시 15.1° |
| 순응 놓기 | 놓을 높이 10 mm 위부터 순응제어(z 300 N/m)로 6 N 밀며 내려가, 힘 4 N 변화(연속 2번) 또는 원래 높이에서 놓음 | `compliant_place` |
| 놓고 올라가기 | 잡을 때 폭만큼만 벌리고 올라간 뒤 다 엶 | — |
| 국그릇 안 밥그릇 밀기 | 잡는 쪽 틈이 모자라면 밥그릇 안에서 2 mm 씩 밀고, 국그릇 벽에 닿으면(힘 2.5 N) 멈춤·2 mm 물러남. 바닥 깊이 검사, 민 뒤 틈 재검사, 잡는 점 안쪽 3 mm | `nested_push` |
| 수저 3D 집기 | 그릇 안 기운 수저: 기울기만큼(최대 25°) 숙여 잡고, 쥔 뒤 높이·기울기·(숙여 잡았으면) 잡은 거리 재서 수평으로 놓음 | `utensil_3d`, `held_axial` |
| 선반 수저 빈자리 | 수저 구역을 보고 옆 수저와 48 mm(모자라면 36 mm) 떨어진 곳. 원래 칸 → 칸 위치 → 빈 구간 가운데. 모자라면 넣을 자리 옆 수저만 비켜 놓음 | `utensil_shape` |
| 임시 칸 | DB 에 임시 칸 재고로 있는 식기는 식탁 물체로 다시 치우지 않고, 다 치운 뒤 자리가 난 보관 칸으로 | — |
| 도달 모델 | 수직 하향 해석 IK + 펜던트 관절 제한, 로봇 쪽 10 mm 안쪽 점도 확인 | `reach_model` |

---

## 10. DB

| DB | 파일 | 내용 | 쓰는 쪽 |
|---|---|---|---|
| 재고·작업 기록 | `~/data/assist_arm/assist_arm.db` | `storage_inventory`(보관 칸별 [아래→위] 종류), `confirmed_storage`, `episodes`, `task_log` | 실행기·플래너 (`common/datadb.py`, 환경변수 `ASSIST_ARM_DB` 로 경로 변경) |
| 물체 위치 | `~/data/assist_arm/world_state.db` | 물체별 종류·자리·좌표·상태, 이벤트, 자리, 재고 사본 | `world_bridge` (우리 DB 는 읽기 전용) |
| 자리 | `~/data/assist_arm/seats.yaml` | 세팅한 자리 좌표 (정리가 씀) | `set` |
| 쥔 수저 기준 | `~/data/assist_arm/held_utensil_ref.yaml` | 평평한 수저를 집었을 때 기준 윤곽 | `utensil_check` |

재고 확인: `ros2 topic pub --once /rl_test/command std_msgs/msg/String "{data: 'inv'}"`,
물체 위치 DB 보기: `ros2 run assist_world world_show`.

---

## 11. 주요 설정

| 파일 | 항목 | 설명 |
|---|---|---|
| `table_layout.yaml` | `seat_presets`, `seat_layout` | 자리·자리별 식기 오프셋 |
| | `storage` (`stacks`, `holders`, `temp_slots`, `stack_on`, `stack_height_mm`) | 보관 칸·포갬 규칙·포갬 높이(실측) |
| | `items.<식기>.rim` | 반경·높이·잡는 깊이·두께·안쪽 깊이·테두리 평면·손목 기울기 |
| | `reach_model` | 도달 모델 (관절 제한 J2 95, J3 135, J5 135) |
| | `nested_push`, `compliant_place`, `grip_check` | 밀기·순응 놓기·빈손 감지 |
| | `rl_test_inventory` | `seed` 재고 |
| `waypoints.yaml` | `teach_views` | 교시 인식 자세 (`table_top`, `table_top_left/right`, `shelf_top`, `add_shelf_top`) |
| | `table_detect_adaptive`, `grasp_refine_view` | 다시 보기 규칙, 바로 위 보기 높이(380 mm) |
| | `shelf_detect_view`, `shelf_stack_camera_above_mm` | 선반 확인 자세, 더미 내려다보기(480 mm) |
| `assist_arm.yaml` | `planner_mode`, 속도, `refine_before_grasp`, `utensil_3d`, `held_measure` | 노드 매개변수 |

---

## 12. 시험

```bash
cd ~/rokey_B4_2 && source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash && source install/setup.bash
cd src/cobot2/assist_arm
PYTHONPATH=.:<gymnasium 경로>:$PYTHONPATH python3 -m pytest -q test
```

- 약 350개 (2026-12-03 기준 모두 통과). RL 학습 환경 시험(`test_task3f_scenes` 등)은 gymnasium 이 필요하다
  (없으면 그 파일은 건너뜀). `~/.venvs/rl` 의 gymnasium·cloudpickle·farama_notifications 를 PYTHONPATH 에 넣으면 된다.
- `onrobot_rg_msgs` 가 필요한 그리퍼 시험이 있어 `~/cobot2_ws/install/setup.bash` 를 같이 source 한다.
- `assist_world`: `cd src/cobot2/assist_world && python3 -m pytest -q test`

---

## 13. 도구 (`src/cobot2/assist_arm/tools/`)

| 도구 | 용도 |
|---|---|
| `handeye_check.py` | 손눈 보정 확인 (가리키기) |
| `utensil_check.py` | 비전 인식 → 한 단계씩 집기·놓기 확인, 쥔 수저 기준 저장 |
| `grasp_calib.py` | 집기 높이 보정 |
| `fit_detect_xy.py` | 가리키기 기록으로 xy 보정식 맞추기 (지금은 미적용) |
| `inventory.py` | DB 재고 보기·넣기 |
| `rl/` | 학습(`train*.py`)·평가(`evaluate_3g.py`, `benchmark_3g.py`)·학습 환경(`table_env.py`) |
| `perception_c3/` | 인식 기하 정확도 시험 |

---

## 14. 알려진 한계

- 팔이 닿는 범위: 로봇에서 약 670 mm 넘게 떨어진 그릇 안 수저는 위에서 접근할 수 없어 `out_of_reach` 로 남는다.
- 가까이(약 310 mm) 본 하얀 그릇 바닥은 깊이 구멍이 잦다 → 바닥 깊이 대신 모양 계산값으로 밀기 높이를 정한다.
- RG2 손가락이 화면 아래 끝에 보이면 포크로 잘못 잡히는 경우가 있다 (잘린 물체로 남아 집지는 않음).
- 정리 시간이 길다 (3인 약 10분): 단계마다 식탁을 다시 보기 때문.
- 실패 횟수는 물체별이 아니라 합쳐서 센다 (서로 다른 물체 실패 3번이면 멈춤).
- `dry_run` 은 실제 DB 를 쓴다 → 흐름 확인 때는 `ASSIST_ARM_DB` 로 임시 DB 를 쓰는 것이 안전.
- 손목 기울기 보정 각도·순응 놓기 힘·밀기 닿음 힘은 실물에서 계속 조정 중인 값이다.

---

## 15. 문서

| 문서 | 내용 |
|---|---|
| `docs/ARCHITECTURE_v2.3.md` | 전체 구조 |
| `docs/RL_3G_DESIGN_2026-11-28.md` | RL 3g 설계 (예외 상황, 쉴드, 보상) |
| `docs/RL_RESULTS_*.md`, `docs/RL_VERIFY_2026-11-28g.md` | 정책별 학습·평가 결과 |
| `docs/PERCEPTION_C3_2026-11-28.md` | 인식 기하 정확도 |
| `docs/VERIFY_*.md` | 검증 기록 |
| `src/cobot2/assist_arm/policies/README.md` | 배포 정책 설명 |
