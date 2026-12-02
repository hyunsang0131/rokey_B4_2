# assist_special (호연) — 특수 동작 3종

현상 님 `task_manager` 를 상속해서 작업만 추가한다. 현상 님 파일(robot_io, skills, task_manager, yaml)은 바꾸지 않는다.
로봇을 움직이는 곳은 여전히 `task_manager` 노드 한 곳이다 (노드 이름도 같음). **bringup_all 과 같이 띄우지 말 것** (task_manager 가 둘이 됨).

| 작업 (`/assist/request` task) | 하는 일 |
| --- | --- |
| `pour_water` | 돌멩이 따르기. 컵 안쪽 depth 로 수위, 회차마다 재서 상한(테두리 −15 mm)을 넘을 것 같으면 멈춤. 무게는 보조. 물통 원위치 → 컵을 손 옆 250 mm 식탁에 |
| `bring_tissue` | 각티슈 상자 윗면 + 20 mm 를 RG2 최대(100 mm)로 벌려 집고 150 mm 뽑아 손 옆 식탁에 놓음 |
| `wipe_mirror` | 사람이 손으로 닦는 경로를 녹화 → 시작 5 초 뒤 매직블록으로 식탁 위 5 mm 에서 같은 경로를 따라 함 |

## 닦기 미러링

1. 관찰 자세(손목 RealSense)에서 `/rs/hand_table` 손바닥(또는 검지 끝) 3D 를 계속 버퍼에 쌓음. 제스처가 확정되기 4 초 전부터 쓰고, 손을 들거나 1 초 멈추면 끝(최대 8 초).
2. 경로 만드는 방식 (`wipe_mode`):
   - **area (기본)**: 손바닥 중심점들의 가운데(중앙값)를 기준으로, 점들의 주축 방향 사각형(5~95 % 범위, 최소 60×40, 최대 400×400 mm)을 영역으로 잡고 그 안을 줄 간격 30 mm 지그재그로 40 mm/s. 인식이 몇 프레임 튀어도 깔끔하고 빠짐없이 닦음.
   - **path**: 손바닥 중심이 지나간 길 그대로 (아래 가공)
   path 가공: 식탁 위 150 mm 보다 높은 점·선반 구역 점 버림 → 0.3 s 평활 → 중심 200 mm 밖과 식탁 범위(`waypoints.workspace`) 밖은 자름 → 8 mm 간격 + RDP 4 mm → 최대 40 점 → 60 mm/s 넘는 구간은 시간을 늘림.
3. 매직블록 집기 → 경로 시작점 위 150 mm 에서 대기. 사람이 시작한 시각 + `delay_sec`(5) 이 지나고, **손·팔이 경로에서 250 mm 밖에 1 초 이상** 있어야 내려감. 15 초 안에 안 비키면 안 함.
4. 따라 하기: 위치 제어(경로) + z 만 부드러운 순응(200 N/m, 안전망). 도중에 손이 250 mm 안으로 오면 `move_pause`, 비키면 재개, 15 초 넘으면 중단하고 바로 위로. 힘이 5 N 넘게 변하면 멈추고 들기.
5. 손 감시 토픽(`/rs/hand_table`, `/user/hand_table`)이 1 초 넘게 안 오면 사람 위치를 몰라서 **실물에서는 하지 않음**.
- 손등 흔들기 제스처는 `wipe_table` 을 보낸다. `wipe_gesture_mirror:=true` 면 그것도 미러링으로 처리.
- 경로를 못 얻으면 손 근처에 기본 지그재그(120×80, 3줄).

## 물 따르기 (11-30 가상 M0609 시험 후 다시 설계)
- 처음 설계(위에서 목을 잡고 로봇 쪽으로 기울이기)는 기울인 자세 59개가 전부 도달 불가였다 (손목이 컵 너머 ~90 cm). 게다가 위에서 잡으면 90° 넘게 기울일 때 입구가 그리퍼를 향한다.
- **지금**: 물통 몸통을 옆에서 30° 숙여 잡고(`grasp_pitch_deg`), 베이스→컵 방향의 **옆(±90°)** 으로 기울인다. 입구 점을 컵 위에 고정한 채 5°씩. 바깥쪽(0°)·45° 는 IK 시험에서 닿지 않는 컵 위치가 많아 뺐다 (`pour_geom.py`, 30 조합 비교).
- 손목 카메라가 옆을 보게 되므로 **회차마다 물통을 내려놓고** 컵 위에서 잰다: 집기 → 따르기 → 컵 옆(비어 있으면) 또는 물통 원래 자리에 놓기 → 컵 위 관찰. 상한 예측 정지는 그대로.
- 움직이기 전에 계획: 컵 자리 × 방향(+90, −90) 중 충돌 검사(물통 바닥·그리퍼–식탁·컵 테두리)와 실물이면 두산 ikin/fkin 을 통과하는 것. 베이스에서 620 mm 넘는 컵은 `pour_spot_xy`(450, −250)로 먼저 옮긴다.
- 컵 depth: `cup_level.measure_cup` (안쪽 60 % 원판 중앙값, 테두리 띠 가까운 20 %). 실물은 `/camera/aligned_depth_to_color/image_raw`, dry_run 은 `FakeCupLevel`.

## 도착 확인
가상 컨트롤러는 닿지 않는 자세에도 성공을 돌려주고 robot_io 는 끝났는지만 본다. 그래서 이 패키지의 모든 직선 이동은 `mv()` 로 하고, 끝난 뒤 실제 TCP 를 목표와 비교해 3 mm·1° 를 넘으면 그 자리에서 멈춘다 (robot_io 는 안 고침). dry_run 은 위치를 읽을 수 없어 건너뛴다.

## 휴지 옮기기
뽑은 높이 그대로 상자와 손 옆의 중간 경유점 → 손 옆 위 `carry_tip_z` 170 mm → 내려놓기. 가상 M0609 에서 (650, 0) 은 손끝 180 mm 까지만 닿는다. 실물에서는 IK 로 확인해 닿을 때까지 20 mm 씩 낮춘다.

## 비전 연결 (아직 학습 전 클래스: tissue_box, magic_block, 새 배경 bottle)
`tm.detect_one / detect_all` 만 쓴다 → 비전이 베이스 좌표 + z 를 주면 그대로 동작. 지금은 dry_run 가짜 검출(waypoints `dry_detections`)이나 설정의 `fallback_*` 자리를 쓴다. scene_bridge(손가락 콕 스레드)와 같은 `/assist/get_3d_position` 경로.

## 기록
결과는 `~/data/assist_arm/special_log.jsonl`, assist_world 가 있으면 `world_state.db` 의 `skill_log` 와 물통·컵 이동(`record_move`).

## 실행
```bash
colcon build --packages-select assist_special && source install/setup.bash
ros2 launch assist_special special.launch.py dry_run:=true wipe_gesture_mirror:=true waypoints_file:=<가짜 검출 포함 waypoints>
ros2 run assist_special fake_hand_wipe          # 가짜 손 (닦는 시늉 → 손 치움 → 요청). -p intrude_at_sec:=8.0 → 도중에 손 넣기
ros2 topic pub --once /assist/request assist_arm_msgs/msg/TaskRequest "{task: pour_water, source: test}"
```
시험(ROS 없이): `PYTHONPATH=src/cobot2/assist_special python3 -m pytest -q src/cobot2/assist_special/test`

## 실물 전에 정할 값 (`config/special_skills.yaml`)
매직블록 튀어나온 길이 `block_protrude_mm`, 물통 입구–손끝 `spout_above_tcp_mm`, 물통 높이, 흐르기 시작 각도, 컵 안지름·깊이, 휴지 튀어나온 높이, RG2 손가락 방향(`bottle_yaw_deg`), amovesx 를 순응제어 중에 쓸 수 있는지(안 되면 `use_spline: false`).
