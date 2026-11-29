# Tableware YOLO11 Seg + Depth + Temporal Stabilization (ROS 2 Jazzy)

현재 프로젝트 `cobot2_tableware_vision_v23`의 실제 `tableware_seg_depth_click.py`를 복사해 **별도의 신형 노드**로 구현했습니다. 기존 스크립트, 기존 모델, 데이터셋은 **덮어쓰지 않습니다**.

## 포함 파일

- `ros_debug/tableware_seg_depth_stable.py`: 기존 RGB/Aligned Depth YOLO 마스크, Camera XYZ, TF, 클릭 모드를 유지하고 안정화 결과와 시각화를 추가.
- `ros_debug/temporal_filter.py`: ROS 독립 Python 추적/Temporal filter.
- `tests/test_temporal_filter.py`: 합성 프레임 7개 단위 테스트.

## 구현 내용

1. Ultralytics ByteTrack(`persist=True`) 또는 BoT-SORT 사용. 자체 마스크/박스/깊이 매칭으로 ID 연속성을 추가 보호. `tracker_backend:=none`은 자체 geometry matching만 사용.
2. 객체별 최근 5프레임 중 최소 4회 검출될 때 확정 후보.
3. 최근 클래스 예측의 Confidence 가중 투표. 3회 이상 지지, 누적 점수 비율 65% 이상.
4. Confidence EMA(alpha=0.3). 이는 표시 안정화 지표이며 보정된 실제 확률이 아님.
5. Depth 품질(유효 비율, depth spread) 검사 후 최근 프레임의 Camera XYZ 중앙값. 큰 3D 이상값 제거.
6. **마스크 투표**: 최근 5개 마스크를 현재 객체 중심에 정렬하고 픽셀별 60% 이상 투표. 얇은 물체에서 마스크가 사라지는 경우 원본 마스크로 되돌림. 이는 시각화 및 클릭 디버그용이지 마스크 진실값을 복원하는 기술이 아님.
7. 과도하게 겹친 마스크, 모호한 ID 매칭, 갑작스러운 마스크 면적 변화, 3D/2D 튐, 현재 프레임 검출 누락 시 안정화 객체 **발행 보류**. 손 자체를 검출하는 별도 손 모델은 없음.
8. 안정화 이미지에서 겹치는 라벨을 자동으로 아래로 이동시켜 읽기 쉽게 표시.
9. ROS 호스트와 Docker는 기존과 동일하게 `ROS_DOMAIN_ID=80`, `rmw_cyclonedds_cpp`.
10. 원본 raw 토픽은 유지, 안정화된 토픽은 분리. Robot/gripper/service action 호출은 **전혀 없음**.

## 1. Ubuntu 호스트에서 설치

압축 파일을 `~/Downloads/tableware_temporal_stabilization.zip`에 저장했다고 가정합니다.

```bash
PROJECT="$HOME/corecode/yolo_train/cobot2_tableware_vision_v23"
unzip -o "$HOME/Downloads/tableware_temporal_stabilization.zip" -d "$PROJECT"
ls -lh "$PROJECT/ros_debug/tableware_seg_depth_stable.py" \
       "$PROJECT/ros_debug/temporal_filter.py"
```

압축의 경로는 `ros_debug/...`이므로 기존 스크립트를 변경하지 않습니다.

## 2. RealSense 실행 — Ubuntu 호스트 터미널 1

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
ros2 launch realsense2_camera rs_launch.py \
  enable_color:=true enable_depth:=true \
  align_depth.enable:=true enable_sync:=true
```

이미 실행되어 있으면 중복으로 실행하지 마세요.

## 3. 안정화 노드 실행 — Docker 터미널 2

```bash
docker start yolo-detection
docker exec -it yolo-detection bash
```

Docker 내부:

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
cd /yolo_train/cobot2_tableware_vision_v23
MODEL="$PWD/runs/rice_soup_bottle_v4_cleaned/weights/best.pt"
ls -lh "$MODEL"
python3 ros_debug/tableware_seg_depth_stable.py --mode infer --ros-args \
  -p "model:=$MODEL" \
  -p rgb_topic:=/camera/camera/color/image_raw \
  -p depth_topic:=/camera/camera/aligned_depth_to_color/image_raw \
  -p camera_info_topic:=/camera/camera/color/camera_info \
  -p device:=cuda:0 \
  -p conf:=0.25 \
  -p imgsz:=640 \
  -p max_fps:=5.0 \
  -p tracker_backend:=bytetrack \
  -p stationary_mode:=assume
```

**중요:** `stationary_mode:=assume`은 카메라가 실제로 정지해 있는 **테이블 실험용**입니다. 코드가 로봇 정지를 감지했다는 뜻이 아닙니다. 손목 카메라를 움직이거나 로봇에 연결한 상태라면 이 옵션을 쓰지 마세요.

기존 v4 모델 위치가 다르면 `find runs -name best.pt`로 찾은 실제 경로로 `MODEL`을 교체하세요. 다른 YOLO 추론 노드가 이미 돌고 있으면 `Ctrl+C`로 종료하여 중복 Publisher가 생기지 않게 합니다.

ByteTrack에서 누락된 의존성/트래커 초기화 오류가 나면 우선 `-p tracker_backend:=none`으로 geometry 추적과 필터 기능을 검증할 수 있습니다. ByteTrack 및 BoT-SORT 지원은 실행 환경의 Ultralytics 버전에 따라 다릅니다.

## 4. 출력 확인 — Ubuntu 호스트 터미널 3

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
ros2 topic list | grep /assist/perception
ros2 topic echo /assist/perception/stable_scene_json --once --field data
ros2 run rqt_image_view rqt_image_view
```

RQT에서 **`/assist/perception/stable_debug_image`** 선택.

기존 원본과 비교하려면 **`/assist/perception/debug_image`** 선택.

### 출력 토픽

| 토픽 | 타입 | 의미 |
|---|---|---|
| `/assist/perception/scene_json` | `std_msgs/String` | 이전과 동일한 원본 단일 프레임 결과 |
| `/assist/perception/debug_image` | `sensor_msgs/Image` | 이전과 동일한 원본 YOLO 마스크 이미지 |
| `/assist/perception/instance_ids` | `sensor_msgs/Image` | 원본 단일 프레임 인스턴스 번호 |
| `/assist/perception/stable_scene_json` | `std_msgs/String` | **조건을 통과한 객체만** stable `objects`로 제공. 전체 후보는 `candidates`에 실패 이유와 함께 포함 |
| `/assist/perception/stable_debug_image` | `sensor_msgs/Image` | 안정화된 마스크 투표 결과와 추적 ID, 정리된 라벨 |
| `/assist/perception/stable_instance_ids` | `sensor_msgs/Image` | 안정화된 클릭용 인스턴스 맵 |

초기 5프레임 또는 가림이 심할 때는 `stable_scene_json`의 `objects: []`가 **정상적인 안전 동작**입니다. `candidates`의 `status`를 확인하세요.

## 5. 안정화된 마스크/XYZ를 마우스로 클릭 — Ubuntu 호스트 터미널 4

```bash
python3 ~/corecode/yolo_train/cobot2_tableware_vision_v23/ros_debug/tableware_seg_depth_stable.py \
  --mode click --ros-args \
  -p image_topic:=/assist/perception/stable_debug_image \
  -p ids_topic:=/assist/perception/stable_instance_ids \
  -p scene_topic:=/assist/perception/stable_scene_json
```

마우스 클릭은 정확한 해당 시각의 안정화 객체를 선택하고 화면을 정지합니다. Space로 재개, Q 종료. 이동 명령은 절대 발행하지 않습니다.

## 6. 로봇 통합 모드 — 정지 신호 필수

로봇 손목에 RealSense가 장착되어 있을 때는 **반드시** 다음으로 변경하세요.

```
-p stationary_mode:=require_topic
-p stationary_topic:=/assist/perception/robot_stationary
```

신뢰 가능한 로봇 상태 로직이 `std_msgs/msg/Bool`을 이 토픽에 1Hz 이상으로 발행해야 합니다. 마지막 신호가 1초 초과해 오래되거나 False이면 안정화 이력을 폐기하고 `objects: []`를 발행합니다. **이 토픽은 프로젝트에 자동으로 존재하지 않으며, 실제 로봇 정지·빈손 관측·안전 상태를 확인하는 상위 시스템에서 공급해야 합니다.** 단순히 `ros2 topic pub true`로 만들어 로봇 이동에 사용하면 안 됩니다. 실제 TF 보정과 검증이 되지 않으면 BASE 좌표는 `null`입니다.

아무리 안정화해도 **YOLO가 두 물체를 하나로 합친 마스크나 완전히 가려진 물체를 복원할 수는 없습니다**. Tracking ID도 가림이나 교차 상황에서 바뀔 수 있습니다. 불확실하면 대상 확정을 보류/재관측하는 설계입니다.

## 7. 필터 주요 설정

| 설정 | 기본값 | 의미 |
|---|---|---|
| `temporal_window` | 5 | 프레임 이력 길이 |
| `temporal_min_hits` | 4 | 최근 5프레임 중 최소 검출 횟수 |
| `temporal_ema_alpha` | 0.3 | Confidence 표시 EMA |
| `temporal_max_center_spread_px` | 35.0 | 최근 5프레임 2D 중심 위치 튐 판정 (픽셀) |
| `temporal_max_xyz_spread_m` | 0.025 | 유효한 XYZ 위치 튐 판정 (m) |
| `temporal_min_depth_ratio` | 0.2 | 최소 Depth 유효 비율 |
| `temporal_max_depth_spread_m` | 0.08 | 개별 프레임 Depth 분산 허용 상한 (m) |
| `smooth_masks` | true | 마스크 시간적 투표 |
| `mask_vote_ratio` | 0.60 | 픽셀 투표율 |
| `tracker_backend` | bytetrack | bytetrack / botsort / none |
| `stationary_mode` | require_topic | require_topic (로봇용), assume (실험실 고정 카메라 전용) |

## 8. 단위 테스트 (ROS 필요 없음)

```bash
cd ~/corecode/yolo_train/cobot2_tableware_vision_v23
python3 -m unittest discover -s tests -v
```

순수 로직 7개 테스트가 통과해야 합니다. 테스트는 합성 마스크/좌표를 사용하며 실제 ROS2 Jazzy, RealSense, DSR 하드웨어 실측 검증을 대체하지 않습니다.
