# 인수인계 (Claude → Gemini) — 2026-12-01 14:50 KST

## 0. Gemini 에 그대로 붙여 넣을 프롬프트

```
너는 Doosan M0609 + RG2 + 손목 RealSense 로봇 팔 프로젝트(ROS 2 Jazzy, Ubuntu 24.04, 노트북 CPU만)를 이어받았다.
먼저 ~/data/integ_1130/HANDOFF_GEMINI.md 를 끝까지 읽고 규칙을 지켜라.
작업 폴더는 ~/data/integ_1130/repo (git, 로컬 커밋만, push 금지).
지금 할 일:
 (1) 물 따르기(pour_water) 전체 동작을 실물 기준으로 완성 — 컵·물통 모두 옆에서 '절반 높이'를 거의 수평으로 잡고,
     물이 들어 있다고 가정하여 웨이터처럼 세운 채(기울이지 않고) 높이 들어 옮긴다. 옆 선반 철 구조물(높이 150 mm)과
     휴지 상자 위로 넉넉히. 기울이는 건 컵 옆에서 따를 때만.
 (2) 닦기(wipe_mirror) 실물 시험 — 노란 선반 매직블록을 집어 사람이 문지른 영역을 5초 뒤 따라 닦음(식탁 위 5 mm 띄움).
코드를 고칠 때마다: colcon build(아래 명령) → pytest → 사람에게 "터미널 2 Ctrl+C 후 run_real.sh 다시"라고 말한다.
실물을 돌리고 있을 때는 preflight.sh·docker 정리·프로세스 kill 을 절대 하지 마라(로그만 읽기).
답은 한국어로 짧게, 결과 먼저.
```

## 1. 형님 규칙 (꼭 지킬 것)
- **항상 실물로** (dry_run 쓰지 않음). 시뮬은 형님이 원할 때만.
- **git push 금지** (로컬 커밋만). 팀원(현상 님) 코드·`~/cobot2_ws`·`ws_dsr` 는 수정하지 않음. 현상 님 `datadb.py` 원본 수정 금지 (복사본 안의 호환 대체만 있음).
- 음성 코드는 상엽 님 것 — 건드리지 않음.
- 노란 선반으로 갈 때는 **1축 마이너스 방향**(−y 쪽)으로 돈다. +y(사람·노트북 쪽)로 지나가지 않음.
- 케이블 꼬임 주의: 6축을 크게 돌리지 말고, 작업 끝날 때 홈을 거친다.
- 실행 중 다른 RealSense(`realsense` 명령, camera_only.sh)를 같이 켜지 않음 → I/O 에러.
- 펜던트 TCP 는 항상 **GripperDA_v1** (플랜지 +174 mm). roboton 을 새로 켜면 ROS 쪽 현재 TCP 가 비어 있어서 **펜던트에서 TCP 를 한 번 적용**해야 시작됨(실행기가 'TCP 불일치'로 멈춤 → 안전장치, 지우지 말 것).
- V(전체 정리)는 **마지막 마무리**: 끝나면 홈에서 멈추고 이후 요청 무시. 나중에 현상 님 RL 정책 오면 `planner_mode: rl`.
- 세 손가락은 지금 **자리 확인만**(로봇 안 움직임, RL 세팅 전).

## 2. 실행 (터미널 3개)
```
# 터미널 1 — 로봇
roboton                      # = sod + sodreal (192.168.1.100). 그다음 펜던트: 자동 모드, TCP GripperDA_v1 적용
# 터미널 2 — 전부 (RealSense + 비전 컨테이너 + 손동작 + 실행기 + world DB)
~/data/integ_1130/run_real.sh          # 먼저 preflight.sh 점검 → 로그 ~/data/integ_1130/logs/latest.log
# 터미널 3 — 손동작 화면 (선택)
source ~/data/integ_1130/repo/install/setup.bash
python3 ~/data/integ_1130/repo/src/cobot2/assist_arm/tools/gesture_viewer.py
```
- 빌드 (ws_dsr 을 source 하지 않은 깨끗한 셸): `cd ~/data/integ_1130/repo && ../cleanenv.sh "colcon build --packages-select assist_special assist_world assist_arm"`
- 테스트: `../cleanenv.sh "cd src/cobot2/assist_special && python3 -m pytest -q -p no:cacheprovider test"`
- 손동작 없이 작업 요청 (실물 움직임!): `source ~/data/integ_1130/repo/install/setup.bash; ROS_DOMAIN_ID=80 ros2 topic pub --once /assist/request assist_arm_msgs/msg/TaskRequest "{task: pour_water, source: test, args: '{}'}"`
- 카메라 화면만 (직접교시용, run_real 과 동시 실행 금지): `~/data/integ_1130/camera_only.sh`
- 스캔 사진: `~/data/integ_1130/logs/scan/<시각>_<자세>.jpg`

## 3. 구조 (무엇이 어디)
- RealSense(손목) → `hand_perception`(손 3D) → `intent_node`(gesture_node·finger_pointer·request_router) → `/assist/request`
- RealSense → 비전 컨테이너 `vision-final`(이미지 `yolo-detection-snap:1130`, 코드 `~/data/vision_jinjja` = JinJJA_Final, 노드 `ros_debug/tableware_seg_depth_amodal.py`, CPU) → `/assist/perception/stable_scene_json`·`scene_json` → `assist_arm/perception/scene_bridge.py` → 서비스 `/assist/get_3d_position`
- 좌표: 현상 님 손눈 행렬 `assist_arm/config/T_gripper2camera_tcp174.npy` (TCP 174 기준) + 그 순간 posx
- 실행기: `assist_special/special_task_manager.py` (현상 님 TaskManager 상속, 노드 이름 task_manager)
- world DB: `assist_world` (`~/data/assist_arm/world_state.db`): objects(식기마다 id·좌표), object_events(좌표 로그), action_log(요청·결과)
- 실행 launch: `assist_special/launch/real_gesture.launch.py`

### 핵심 파일 (모두 `~/data/integ_1130/repo/src/cobot2/` 아래)
| 파일 | 내용 |
|---|---|
| `assist_special/assist_special/special_task_manager.py` | 실행기. movel/movej 오버라이드(노란 선반 +30 mm, 몸 300 mm 밀어내기, 몸통 크게 돌 때 `_cross_by_joints`, 든 채 `_carry_upright`=위로 들고 1축만 회전), `go_rest`(홈 경유·손 관찰 자세), `connect_robot`(TCP 선택 시도), `scan_on_start`, `seat_confirm_only`, `_final_clear`(V 마무리) |
| `assist_special/assist_special/scan_views.py` | 시작 스캔 `scan_all`(자세마다 같은 결과 3번까지, 최대 15초, 안정화+원본 다수결), 노란 선반 물건 찾기 `wrap_detect`, `wrap_mv`(dz·push_out·`reach_fix` 숙이기·`side_mode_switch`), `cup_side_pick/cup_side_place`, `ik_ok/ik_joint`(컨트롤러 ikin 서비스) |
| `assist_special/assist_special/special_skills.py` | 형님 특수 동작 원본: `pour_water`, `bring_tissue`, `wipe_mirror`, `side_pick/side_place`(물통), `top_pick/soft_place`. (특수 동작 스레드도 이 파일을 고침 — 겹치지 않게 주의) |
| `assist_special/assist_special/pour_geom.py` | 옆 잡기 자세 `side_grasp_poses`, 기울이기 `round_poses/tilt_tcp`, 충돌 검사 |
| `assist_special/assist_special/world_recorder.py` | 실행기 집기·놓기마다 식기 인스턴스 좌표를 world DB 에 |
| `assist_special/config/special_skills.yaml` | 모든 설정 (아래) |
| `assist_arm/perception/scene_bridge.py` | 비전 장면 → 서비스, `/assist/robot_still` 받으면 '정지' |

### 설정 키 (`special_skills.yaml`)
- `scan.views`: 최종 스캔 5자세 (형님 `main_table.json`·`main_shelf_add_shelf.json`, config 폴더에 사본) — table_top_right/top/left, shelf_top, add_shelf_top. 구역 `region`(x/y/surface_mm/classes)으로 영역 밖·다른 종류 무시
- `scan.special_shelf`: 노란 선반 `area {x:[-760,-200], y:[-300,220]}`, `surface_mm: 30`(식탁보다 30 높음), `view: [add_shelf_top]`, `ready_j`, `items`(배치 확인 기준)
- `scan.cross_high_j`: 높은 관절 경유 (노란 선반 위·옆 선반 위·식탁 위, TCP z 450~470)
- `scan.hand_view_j`: 손 관찰 자세 `[-10.4, 23.4, 29.3, 0, 127.3, -10.4]`
- `scan.tilt_pitches`, `min_radius_mm`, `rest_rescan_sec`, `view_*`, `task_view_*`
- `pour.grasp_pitch_deg`(지금 10, WIP), `pour.grip_height_mm`(50, 물통 아래 몸통), `pour.cup_side_grasp`(true), `pour.carry_z_mm`(420)
- `tissue.*`(approach 60, pull 100, yaw_offset −175 — 실물 성공), `wipe.hover_mm`(5 mm 로 해야 함 — 특수 동작 스레드 담당)

## 4. 오늘 실물 결과
- ✅ 시작 스캔(5자세): 식탁·옆 선반·노란 선반 물건 다 잡음. 노란 선반: 컵 (−680,−20), 물통 (−647,90), 매직블록 (−376,−204), 휴지 상자 (−442~−532,−181~−196).
- ✅ 휴지: 노란 선반 상자에서 뽑아 손 옆에 놓음.
- ⚠️ 물 따르기: 컵·물통 인식 OK, 컵 잡기 OK → 옮기다 실패 2번
  1) 직선 경유점 거부 → 관절 이동으로 바꿈
  2) 컵을 든 채 옆 선반 철 구조물(150 mm)·휴지 상자에 걸림 → 높게 들기로 바꿈
  3) 형님 요구: 컵·물통은 **위에서 잡지 말고 옆에서 절반 높이**, **세운 채 이동**(물이 있다고 가정) → 마지막 커밋 `bf602e8` (WIP, 실물 미확인)
- ✅ 엄지 척 정지 작동.
- 닦기·세 손가락·콕→두 손가락 옮기기·V 정리: 실물 아직.

## 5. 지금 남은 문제 (다음 할 일)
1. **WIP 커밋 bf602e8 검증**: 옆 잡기 `grasp_pitch_deg 10` + 손목 뒤집힌 해(해 공간 3, J5 음수, 형님 교시 p1 `posj [-197.40, 33.77, 131.17, -17.09, -71.23, -265.70]` 과 같은 형태). 가상 IK 로 노란 선반 컵 (−681,−17)·물통 (−646,89) 옆 잡기는 해 공간 3 에서 닿음. 수직↔옆 전환은 `side_mode_switch`(관절 이동, 물건 들었을 땐 안 함).
   - **test_dry_pour 1개 실패**: pitch 10 이면 식탁에서 따를 때 손끝이 하한(식탁 위)보다 낮아짐(57 mm). → 따르기 단계(식탁)에서의 기울이기 자세 계획(`pour_geom.round_poses`, `plan_pour`)을 옆 잡기 10° 기준으로 다시 맞추거나, 물통을 더 높이(몸통 위쪽은 목이라 안 됨 → 컵 위 높이·따르는 위치 조정) 잡는 방안 검토.
2. **물 따르기 전체 흐름 확정** (형님 구상): ① 노란 선반 컵 옆 잡기 → 세운 채 높이 → 식탁 따르는 자리(450,−250)에 내려놓기 ② 물통 옆(아래 몸통) 잡기 → 세운 채 높이 → 식탁 컵 옆 ③ 기울여 따르기 ④ 물통 세운 채 노란 선반 제자리 ⑤ 컵을 손 옆. 든 채 몸통 도는 건 `_carry_upright`(위로 → 1축만 회전 → 직선).
3. **닦기 실물**: `wipe_mirror` — 매직블록 (−376,−204) 위에서 잡기(수직) → 높은 경로로 식탁 → 손 경로 지그재그(반경 680 안, 5 mm 띄움) → 제자리.
4. 노란 선반에서 비전 '확정'(stable)이 0개로 나오고 원본 다수결로 잡힘 → 좌표는 일관(±5 mm)이지만 시간이 걸림. 작업 중 다시 보기는 최대 6초(`task_view_max_sec`).

## 6. 도구 (가상 M0609 로 IK 확인 — 실물 영향 없음, 도메인 177)
- 에뮬레이터 켜기: `cd ~/data/rviz_sim && ./dsrenv.sh "ros2 launch dsr_bringup2 dsr_bringup2_rviz.launch.py mode:=virtual model:=m0609 host:=127.0.0.1 gui:=false" &` → `./v1130/set_tcp174.sh`
  (꺼진 줄 알았던 이전 launch 가 남아 있으면 응답이 없음 → 도메인 177 의 dsr_bringup2/ros2_control_node/run_emulator 를 다 kill 하고 다시)
- `v1130/ik_pose.py x y z a b c` (해 공간별 관절), `v1130/reach_pitch.py tip 0 20 35`(숙임별 도달), `v1130/look_fk.py 'j1,..,j6'`(카메라 시선), `~/data/integ_1130/tools/solve_lookat.py`
- 실물 실행 중에는 에뮬레이터를 켜지 말 것 (CPU, 그리고 같은 노트북)

## 7. 추가 결정 (12-01 15:40~15:53, 형님)
- **뚜껑은 열어 둔 상태** (스스로 열고 닫기는 안 함 — 그리퍼 하나라 거치대 없이 어려움).
- **수위 측정 안 함**: 컵의 약 60~70 % 만 따르도록 **고정 각도·시간**으로 한 번에 따르기. (지금 pour_water 는 회차마다 물통을 내려놓고 카메라로 수위를 재는 구조 → 이 측정 루프를 빼고 고정 따르기로 바꿔야 함)
- **물통은 내려놓지 않고** 들고 와서 컵 옆에서 바로 기울여 따르고, 세운 채 제자리로.
- 컵·물통 잡기: **위에서 수직으로 내려가 몸통 전체 지름 바깥을 감싸 쥐기** (그리퍼 최대 벌림 ~100 mm), 세운 채 높게 들어 이동. 높이는 depth 로 재지 말고 실측값 사용(비전은 x,y 와 존재 확인만).
- 실측: 컵 높이 91 mm, 윗면 바깥 지름 75~76 mm. 물통 몸통 지름 60 mm, 몸통 높이 약 100 mm(바닥부터), 입구(뚜껑) 47 mm, 전체 140 mm. 돌멩이가 들어 있어 무거움.
- 시나리오 선택 (형님 답 대기): ① 노란 선반 안에서 컵을 로봇 쪽 빈 자리(반경 45~55 cm)로 옮기고 거기서 따르기(원래 시나리오에 가까움, 가상 IK 확인 필요 — 기울이기는 반경 62 cm 안만 됨) ② 컵만 식탁 빈 자리(비전·DB 로 물체 없는 곳 격자 탐색)에 놓고 물통은 들고 와서 바로 따르기.
- 참고: 커밋 bf602e8 의 '옆에서 수평 잡기(10°)' 는 이 결정으로 **필요 없어짐** → 컵·물통 모두 위에서 감싸 잡기로 되돌리고(`pour.cup_side_grasp: false`), 물통 side_pick 대신 top 감싸 잡기 함수를 새로 만들 것.
- (15:55) 형님 방향: **노란 선반 안에서** — 컵을 노란 선반 로봇 쪽 빈 자리(반경 45~55 cm)로 옮기고, 물통을 노란 선반에서 잡아 **그대로 그 자리에서 따르기**. 돌 2 kg 조금 안 되게(추천 1.5 kg부터, RG2 한계 ~2 kg).
- **물통은 위에서 감싸 잡으면 안 됨**: 몸통 가운데(50 mm)를 위에서 쥐면 그리퍼 본체가 ~110 mm 에 오고 물통이 140 mm 라 입구가 그리퍼에 막힘 → 물통은 **옆에서 거의 수평(손목 뒤집힌 해 3, 형님 교시 p1 형태)** 으로 몸통을 잡음. 컵(91 mm)만 위에서 감싸 잡기.
- 남은 확인: 옮긴 컵 위에서 물통 기울이기 자세 IK (가상 M0609, reach_pitch/ik_pose 로).
- (16:2x) 구현: `assist_special/yellow_pour.py` (커밋 이후) — pour_water 를 감싸서 노란 선반 흐름으로. 설정 `pour.yellow.*` (cup_spots, pour_dir_deg 90, pour_angle_deg 105, pour_hold_sec 2, grasp_pitch_deg 10, cup_lift_mm 80). 가상 IK: 컵 후보 5곳 ±90° 110° 까지 해 2·3 닿음. 들고 있을 땐 reach_fix 숙임 안 함. 실물 미확인.
