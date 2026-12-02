# docs/env-robot-spec

팀 참고용 브랜치입니다. 시연 환경(식탁·선반), 식기 실측 스펙, 로봇 이동·집기, 비전 인식·집기를 모았습니다. **RL 플래너(정책·학습 환경)는 넣지 않았습니다.**

- 원본 코드·설정은 `feat/v2.2-planner-db` 브랜치입니다. 이 브랜치의 파일은 그 작업 트리의 사본입니다.
- 이 브랜치만으로는 빌드·실행되지 않습니다. 실물 시험은 원본 작업 트리(`~/rokey_B4_2`)에서 합니다.

## 문서

| 문서 | 내용 |
|---|---|
| [docs/ENV_ROBOT_SPEC.md](docs/ENV_ROBOT_SPEC.md) | 11-29: 식탁·선반 높이, 보관 자리, 식기 실측, 집기 보정값, pick/place 순서, 집기 보정 도구 |
| [docs/CHANGES_2026-11-30.md](docs/CHANGES_2026-11-30.md) | 11-30: 새 손눈 보정, 인식 자세·보정, 수저 3D 인식과 비전 집기, 선반 수저 비전, 새 식탁 배치 |
| [docs/CHANGES_2026-12-02.md](docs/CHANGES_2026-12-02.md) | 12-01~02: 관절 한계·temp_2, 놓을 때 쥔 쪽 돌리기, 포갠 그릇 밀기·잡기 보정, 선반 더미 인식, 정리 때 수저 빈자리, 비전 후처리 단계 |
| [docs/layout_robot_base_20261130.svg](docs/layout_robot_base_20261130.svg) | 로봇 베이스 기준 배치도 (식탁, 선반, 더미, 수저 칸, 임시 칸, 좌석 식기, 인식 영역) |
| `docs/calib_records/` | 11-29 집기 보정 원기록 (`grasp_calib`) |
| `docs/test_records/` | 11-30 손눈 보정 확인·비전 집기 원기록 |

## 들어 있는 코드 (사본)

| 경로 | 내용 |
|---|---|
| `assist_arm/common/geometry.py` | 좌표 변환, 손눈 행렬 읽기, 테두리 높이 광선 보정 |
| `assist_arm/execution/robot_io.py` | 로봇 이동·집기·놓기, 인식 호출과 보정, 수저 3D 집기 |
| `assist_arm/execution/utensil_grasp.py` | 수저 잡는 점·높이·숙임·미리 좁히기·수평 놓기 계산 |
| `assist_arm/execution/executor.py` | 계획된 동작 실행 (비전 수저 집기, 선반 수저 비전 연결, 좌석 당기기) |
| `assist_arm/execution/table_planner.py` | 좌석 식기 배치(`seat_frame`, `fit_seat`), 공용 접시 위치(`center_xy`). RL 정책을 붙이는 자리(`_choose`)는 있지만 정책은 없음 |
| `assist_arm/execution/perception_v2.py` | 선반 수저 → 가상 칸 배정, 잡는 점 |
| `assist_arm/execution/skills.py`, `task_manager.py` | 파라미터(`utensil_3d`, `detect_pose`, `shelf_perception`) |
| `config/*.yaml`, `config/T_gripper2camera_tcp174.*` | 배치·식기·자세 설정, 새 손눈 행렬 |
| `tools/grasp_calib.py` | 집기 높이 보정 (11-29) |
| `tools/handeye_check.py` | 손눈 보정 확인 |
| `tools/utensil_check.py` | 비전 인식 → 한 단계씩 집기·놓기 |
| `tools/fit_detect_xy.py` | 가리키기 기록으로 xy 보정식 맞추기 (지금은 미적용) |
| `yolo_container/assist_yolo/assist_yolo/assist_detection.py`, `utensil_line.py` | 인식 서비스 (`all:`, `grasp:`), 수저 3D 축 |
| `assist_arm/execution/held_utensil.py`, `dish_nudge.py` | 쥔 수저 상태, 그릇 밀기 계산 |
| `yolo_container/.../stabilize.py`, `temporal_*.py`, `occlusion_merge.py`, `containment_filter_v2.py` | 인식 안정화·가림 처리 |
| `test/test_executor.py`, `test_perception_v2.py`, `test_detect_adaptive.py`, `test_dish_nudge.py`, `test_held_utensil.py`, `test_shield_stacks.py` | 12-02 기능 단위 시험 |
| `test/test_stabilize.py` | 비전 후처리(안정화·겹침·포갠 그릇·바닥 깊이) 시험 |
| `test/test_handeye_rim_plane.py`, `test_utensil_grasp.py`, `test_utensil_line.py` | 위 기능 단위 시험 |

---

# 실물 시험 방법

## 0. 안전

- 처음에는 **펜던트 속도를 낮게**(20–30%) 둡니다. **비상정지 버튼은 손에** 쥡니다.
- 도구는 단계마다 멈추고 Enter를 기다립니다. 화면에 나온 목표 위치가 실제 물체 바로 위인지 **눈으로 확인한 뒤** Enter를 누릅니다.
- 도구 안에서 `q`를 누르면 그 동작을 멈추고 접근점(위)으로 올라갑니다.
- 로봇이 무언가를 쥐고 있으면 도구는 끝날 때 홈으로 가지 않습니다. `p`로 놓거나 펜던트로 정리합니다.

## 1. 터미널 4개 띄우기 (모든 시험 공통)

호스트 `~/.bashrc`에 다음이 설정되어 있어야 합니다.
- `ROS_DOMAIN_ID=80`
- `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`
- `CYCLONEDDS_URI`
- 별칭 `sod2`, `sodreal`, `realsense`

### 터미널 1: 로봇 (실물 bringup)

```bash
sod2
```
```bash
sodreal
```

`sodreal`은 `ros2 launch m0609_rg2_bringup bringup.launch.py mode:=real host:=192.168.1.100 port:=12345 model:=m0609`입니다. 로봇 없이 흐름만 볼 때는 `sodvir`(가상)를 씁니다.

### 터미널 2: RealSense

```bash
sod2
```
```bash
realsense
```

컬러 1280×720 과 깊이 848×480 을 정렬해서 `/camera/...` 토픽으로 냅니다. 화면을 보고 싶으면 다른 터미널에서 다음을 실행합니다.

```bash
ros2 run rqt_image_view rqt_image_view /camera/color/image_raw
```

### 터미널 3: 인식 서비스 (은상 컨테이너 `yolo-detection`)

컨테이너는 호스트 `~/cobot2_ws/src/cobot2/yolo_container`를 `/ros2_ws/src`로, `~/corecode/yolo_train`을 `/yolo_train`으로 읽습니다.
- 인식 코드를 고쳤다면 먼저 저장소의 `src/cobot2/yolo_container/assist_yolo`를 `~/cobot2_ws/src/cobot2/yolo_container/assist_yolo`로 복사합니다.
- 모델은 `~/corecode/yolo_train/tableware_v4/best.pt`에 둡니다.

```bash
docker start yolo-detection
```
```bash
docker exec -it yolo-detection bash
```

컨테이너 안에서 실행합니다. 인식 코드가 바뀐 뒤 처음 한 번은 빌드합니다. `--merge-install`을 꼭 붙입니다.

```bash
source /opt/ros/jazzy/setup.bash && export ROS_DOMAIN_ID=80 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=file:///cyclonedds.xml && cd /ros2_ws && colcon build --merge-install --packages-select assist_yolo && source install/setup.bash
```
```bash
ros2 run assist_yolo assist_detection --ros-args -p model_path:=/yolo_train/tableware_v4/best.pt
```

서비스 이름은 `/assist/get_3d_position`입니다. 요청이 오면 `all: [...] → N개`, `grasp: ...` 로그가 찍힙니다.

자주 쓰는 옵션:
- `-p min_score:=0.2`: 검출 기준 점수를 낮춥니다(기본 0.4).
- `-p min_support:=0.5`: 모은 영상 중 이 비율 이상에서 보인 물체만 씁니다.
- `-p axis_frames:=8`: 수저 방향을 평균할 영상 수입니다.

### 터미널 4: 시험 도구

터미널 3에서 서비스가 뜬 뒤 실행합니다. 아래 2–5절의 도구 중 하나를 실행합니다. 앞부분은 항상 같습니다.

```bash
source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash && source ~/rokey_B4_2/install/setup.bash && python3 ~/rokey_B4_2/src/cobot2/assist_arm/tools/<도구>.py
```

도구는 실행하자마자 로봇 속도를 낮게 설정합니다(자유 이동 60 mm/s, 마지막 접근 15–20 mm/s, 관절 20°/s). 처음에 `홈으로 이동할까요? [Enter / q]`가 나오면 Enter를 누릅니다. 로봇이 홈 자세로 갑니다.

---

## 2. 손눈 보정 확인 — `handeye_check.py`

**목적**: 인식된 그릇 위치가 실제 위치와 몇 mm 다른지 봅니다. 새 행렬(TCP 174 기준)과 예전 행렬을 같은 인식 결과로 비교합니다.

```bash
source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash && source ~/rokey_B4_2/install/setup.bash && python3 ~/rokey_B4_2/src/cobot2/assist_arm/tools/handeye_check.py
```

홈으로 간 뒤 그리퍼가 **닫힙니다**. 닫은 손끝으로 점을 가리키는 데 씁니다.

| 입력 | 로봇 동작 / 결과 |
|---|---|
| `p 400 50` | 손끝이 식탁 (400, 50) 위 40 mm 로 내려가 멈춥니다(접근점 80 mm 위를 거쳐 천천히). 그 아래에 그릇 중심을 맞춰 놓습니다. 이 점이 정답 xy 가 됩니다 |
| `v` | 인식 자세로 가서 인식합니다. 정답 y ≥ 0 이면 첫 번째 자세, y < 0 이면 두 번째 자세입니다. 검출마다 실행 계산(새 행렬 + 테두리 높이) / 새 / 예전 행렬의 **xy 오차**와 **z 기대값(안쪽 바닥)**을 보여 줍니다 |
| `s` | 마지막 `v` 결과를 기록합니다 |
| `t 400 50` | 로봇을 움직이지 않고 정답 xy 만 지정합니다(그릇을 손으로 재서 놓았을 때) |
| `q` 또는 빈 줄 | 홈으로 가서 끝냅니다 |

**순서 예**
1. `p 400 50`: 손끝 아래에 밥그릇 중심을 맞춥니다.
2. `v`: 오차를 봅니다.
3. `s`: 기록합니다.
4. 위치와 그릇을 바꿔 반복합니다(`p 500 -100`, `p 550 150`, 국그릇·접시).

그릇은 인식 영역(x 110–750, y −260…250) 안에 둡니다. 화면 가장자리에 잘린 그릇은 버립니다.
기록은 `~/data/assist_arm/handeye_check/<시각>.yaml`에 쌓입니다. 11-30 결과는 실행 계산 기준 2–4 mm 였습니다.

---

## 3. 비전 집기 — `utensil_check.py`

**목적**: 인식 → 잡는 계획 → 한 단계씩 집기·놓기를 확인합니다. 그릇·접시·컵(테두리 잡기)과 수저(3D 축 잡기)를 모두 다룹니다.

```bash
source /opt/ros/jazzy/setup.bash && source ~/cobot2_ws/install/setup.bash && source ~/rokey_B4_2/install/setup.bash && python3 ~/rokey_B4_2/src/cobot2/assist_arm/tools/utensil_check.py
```

홈으로 간 뒤 그리퍼가 **열립니다**.

### 명령

| 입력 | 로봇 동작 / 결과 |
|---|---|
| `v` | 식탁 인식 자세 두 곳을 차례로 돌며 인식하고 합칩니다. 물체마다 번호를 붙이고 정보를 보여 줍니다(아래 참고) |
| `vs` | **선반 수저 구역** 관찰 자세로 가서 수저만 인식합니다. 가상 칸 배정(U1–U6)과 수저마다 잡는 계획을 보여 줍니다. 11-30 추가, 실물 미확인 |
| `g 2` | 2번 물체를 집습니다. 단계마다 Enter (아래 참고) |
| `p stack_B 1` | 들고 있는 그릇을 선반 더미 stack_B 에 놓습니다. 숫자는 **이미 쌓여 있는 개수**이고 비어 있으면 생략합니다. stack_A 국그릇, stack_B 밥그릇, stack_C 접시 |
| `p temp_1` | 식탁 임시 칸에 놓습니다(`temp_2`도 가능) |
| `p U3` | 들고 있는 수저를 선반 칸 U3 에 **수평으로** 놓습니다. 머리 끝은 수저 구역 변(y −490)에 맞춥니다. 숟가락은 U1–U3, 포크는 U4–U6 입니다 |
| `p 400 -150` | 식탁 (400, −150)에 놓습니다. 수저는 수평으로 놓습니다 |
| `t 2` | 2번 물체의 **로봇이 계산한 잡는 점** 위 15 mm 를 닫은 손끝으로 가리킵니다. 위치 오차를 잴 때 씁니다(아래 참고) |
| `o` | 지금 자리에서 그리퍼를 엽니다(비상용) |
| `q` 또는 빈 줄 | 끝냅니다. 들고 있지 않으면 홈으로 갑니다 |

`v` / `vs`에서 보여 주는 정보:
- **그릇·접시·컵**: 위치, 잡는 TCP, 미리 벌릴 폭
- **수저**
  - 기울기, 길이, 손잡이 폭, 위아래(단독 / 위 / 아래 / 모름)
  - 잡는 곳(그릇 안 / 테두리 위 / 밖), 머리에서 잡는 점까지 거리, 미리 좁힐 폭
  - 높이 기준(평평 → 면 + 2 mm, 기울어짐 → 낮은 끝을 면에 맞춤), 숙임 각도, 손끝 z
  - "애매"이거나 "아래" 수저는 실제 정리 실행에서는 집지 않습니다(도구에서는 표시만 합니다)

### `g N` 집기 단계 (수저)

1. `접근점(잡는 점 위 120 mm)으로 갑니다` → Enter. 로봇이 수저 위로 갑니다. 이때 손목 방향이 손잡이와 맞는지 봅니다.
2. `그리퍼를 N mm 로 좁히고 잡는 높이로 천천히 내립니다` → Enter. 그리퍼가 손잡이 폭 + 여유로 좁혀진 뒤 내려갑니다.
3. **닫기 전 조정** 입력 줄이 나옵니다. 손끝이 손잡이 가운데에 있으면 Enter 로 닫습니다.
   - `-1` / `+1`: 1 mm 내리기 / 올리기
   - `a2` / `b2`: A / B 손가락 쪽으로 2 mm. 화면에 A·B 가 베이스 어느 방향인지 나옵니다
   - `h2` / `m2`: 손잡이 끝 쪽 / 머리 쪽으로 2 mm
   - `r+3` / `r-3`: 손목 3° 회전
   - 한계는 높이 ±15, 옆 ±20 mm, 회전 ±30° 입니다. 맞춘 양은 기록되어 오차 분석에 씁니다
4. `들어 올립니다` → Enter.
5. `잘 잡혔나요? (y / n / 메모)`에 답하면 기록됩니다.

그릇·접시 집기(`g N`)도 같은 방식입니다. 접근 → 미리 벌리고 테두리 높이로 → 닫기 → 들기 순서로 Enter 를 누릅니다.

### `p` 놓기 단계

`놓을 자리 위로 갑니다` → Enter → `내립니다` → Enter → `엽니다` → Enter. 끝나면 `잘 놓였나요?`에 답합니다.
수저는 위로 갈 때 이미 수평으로 돌린 자세입니다.

### `t N` 가리키기 (위치 오차 재기)

1. `t 2`: 손끝이 계산한 잡는 점 위 15 mm 에 멈춥니다. 화면에 A·B 손가락 방향이 나옵니다.
2. 손끝이 실제 손잡이 가운데(그릇이면 테두리 위 가운데)에 오도록 옮깁니다. 한 번에 10 mm, 합계 40 mm 까지입니다.
   - `a3` / `b3`: A / B 손가락 쪽으로 3 mm (손잡이 옆 방향)
   - `h3` / `m3`: 손잡이 끝 / 머리 쪽으로 3 mm
   - `x+1` / `y-2`: 로봇 베이스 기준 (x+ 사람 쪽, y− 선반 쪽)
3. `s`로 기록합니다. 움직인 합계가 비전 오차입니다. `q`는 기록 없이 끝냅니다.

### 권하는 시험 순서

식기는 인식 영역 안, 가능하면 화면 가운데 쪽에 놓습니다.

| # | 놓을 것 | 입력 | 볼 것 |
|---|---|---|---|
| 1 | 밥그릇 하나 (예: (400, 80)) | `v` → `g 1` → `p stack_B N` | 테두리를 정확히 잡는지, 더미 높이 |
| 2 | 국그릇 하나 | `v` → `g 1` → `p stack_A N` | 미리 좁힌 폭으로 테두리에 걸리지 않고 들어가는지 |
| 3 | 접시 하나 | `v` → `g 1` → `p stack_C` | 들 때 기울지 않는지(접시는 160 mm 들고 천천히 놓음) |
| 4 | 평평한 숟가락 | `v` (기울기 약 0°, 손잡이 폭 약 13.5) → `g N` → `p U3` | 손잡이 가운데를 잡는지, 수평으로 놓이는지 |
| 5 | 포크 | 위와 같음 → `p U4` | 포크도 같은 정확도인지 |
| 6 | 국그릇에 걸친 숟가락 | `v` ("그릇 안"으로 계획되는지) → `g N` | 손가락·그리퍼 몸체가 그릇 벽에 닿지 않는지 |
| 7 | 숟가락 위에 걸친 포크 | `v` (위/아래가 맞는지) → 위(포크)부터 `g N` | 아래 수저를 건드리지 않는지 |
| 8 | 선반 수저 구역에 흩어 놓은 숟가락·포크 | `vs` → `g N` → `p 400 -150` | 11-30 추가. 선반 관찰 자세로 갈 때 관절 한계에 걸리지 않는지, 위치 오차 |

기록은 `~/data/assist_arm/utensil_check/<시각>.yaml`에 쌓입니다. 11-30 결과는 식탁 숟가락 4/4 성공, 옆 방향 오차 2 mm 이하였습니다.

---

## 4. xy 보정식 맞추기 — `fit_detect_xy.py` (선택)

`utensil_check`의 `t` 기록이 여러 점 쌓였을 때 씁니다. 남은 위치 오차를 식 하나로 보정합니다. 로봇은 움직이지 않습니다.

```bash
cd ~/rokey_B4_2/src/cobot2/assist_arm && python3 tools/fit_detect_xy.py --since 14:30
```

- 오늘 14:30 이후 기록으로 보정식과 남는 오차를 보여 줍니다.
- 옵션
  - `--model similarity` (기본) | `affine` | `shift`
  - `--date 20261130`
- 결과가 좋으면 `--apply`로 `table_layout.yaml`의 `detect_xy_affine`에 씁니다.
- 지금은 적용하지 않은 상태입니다.

```bash
cd ~/rokey_B4_2/src/cobot2/assist_arm && python3 tools/fit_detect_xy.py --since 14:30 --apply
```

## 5. 집기 높이 보정 — `grasp_calib.py` (11-29)

선반 더미·수저 칸·식탁에서 잡는 높이를 재는 도구입니다. 사용법은 [ENV_ROBOT_SPEC.md](docs/ENV_ROBOT_SPEC.md)의 집기 보정 도구 절에 있습니다.

---

## 6. 막힐 때

| 증상 | 확인할 것 |
|---|---|
| 도구에서 `v` → "서비스 없음" | 터미널 3 서비스가 떴는지. 터미널 3과 4의 `ROS_DOMAIN_ID`(80)·DDS 설정이 같은지 |
| "검출 없음" | 터미널 3 로그에 `all: [...] → 0개`인지. 0개면 터미널 2 카메라 토픽, 조명, 물체가 인식 영역 안인지 |
| 수저 "3D 축 없음" | 컨테이너를 최신판으로 다시 빌드했는지(`grasp:` 지원). 빌드할 때 `--merge-install` |
| 컨테이너 빌드 오류 | `--merge-install`을 빠뜨렸는지. 인식 노드는 컨테이너 안의 `object_detection`, `od_msg`를 씁니다 |
| 한 물체가 두 번 검출 | 밥그릇·국그릇으로 이중 검출이면 서비스가 합칩니다(IoU 0.8). 계속되면 `dup_iou`를 낮춥니다 |
| 알람 1207 (관절 한계) | J5 ±135° 를 넘었습니다. 펜던트에서 알람을 해제하고 홈으로 갑니다. 도구는 계획 단계에서 막도록 되어 있으니, 어떤 명령에서 났는지 알려 주세요 |
| 작업 범위 밖 검출 무시 경고 | 식탁·선반 밖(바닥, 옆자리)의 오검출을 버린 것입니다. 정상입니다 |

## 아직 실물로 확인하지 않은 것

- 인식 자세 두 개로 실제 이동(관절 한계)
- temp_2 테이프 위치를 (140, 230)으로 옮기기
- 그릇 안 수저·기울어진 수저·포크 위 숟가락 잡기
- 선반 수저 비전(`vs`, 세팅 중 `shelf_perception`)
- 새 좌석·공용 접시 위치에 실제로 놓기
- 정리 → 세팅 전체 흐름
