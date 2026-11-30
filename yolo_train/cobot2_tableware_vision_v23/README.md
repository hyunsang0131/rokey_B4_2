# COBOT2 — YOLO11 Segmentation, RGB-D Geometry & Temporal Stabilization

ROS 2 Jazzy · Intel RealSense · YOLO11n-seg · M0609 + RG2

최종 공유 모델: **`runs/merged_v2/weights/best.pt`**

이 프로젝트는 식기 작업대와 생활용품 작업대의 객체를 하나의 Segmentation 모델로 인식하고, RealSense RGB-D를 이용해 카메라 기준 3D 좌표, 테이블 기준 높이 및 국소 표면 기울기를 측정하는 인식/디버깅 시스템입니다. 기존 버전의 스크립트와 모델은 최종 모델과 별도로 관리합니다.

> 현재 결과는 인식 및 기하 검증용입니다. 이 노드들은 로봇 이동, 그리퍼 제어, RL 실행 명령을 발행하지 않습니다. 측정된 위치는 검증된 grasp pose가 아닙니다.

## 1. 현재 구현 범위

- 10개 클래스 통합 YOLO Instance Segmentation (작업대별 모델 전환 불필요).
- RGB와 RGB에 정렬된 Depth를 동기화하고 마스크 내 유효 Depth로 Camera XYZ 계산.
- 이미지 타임스탬프의 TF가 존재하면 `base_link` 기준 객체 좌표도 디버그 JSON에 제공.
- ByteTrack / BoT-SORT 또는 자체 geometry matching을 통한 인스턴스 추적.
- 최근 프레임의 클래스 투표, Confidence EMA, 3D 좌표 중앙값 및 마스크 투표.
- 안정화 마스크 내 임의 픽셀 클릭으로 국소 XYZ 측정, 국소 평면 추정, 테이블 상대 높이 및 기울기, 동일 객체의 두 지점 간 기울기 계산.
- 불확실하거나 현재 프레임에서 검출되지 않은 객체의 안정화 결과 발행 보류.
- 원본 결과와 안정화 결과를 별도 ROS 토픽으로 발행.

아직 이 공유본에서 확인되지 않은 기능: 최종 Hand-Eye Calibration 파일, TCP 조준점 및 실제 RG2 폭 표시, 객체별 grasp point/width, 포갬 상태 판정, 최종 `/assist/get_3d_position` 서비스 구현. 다른 팀 모듈의 구현 여부와는 별개입니다.

## 2. 주요 파일

| 경로 | 역할 |
|---|---|
| `runs/merged_v2/weights/best.pt` | 최종 통합 모델 |
| `runs/merged_v2/args.yaml` | 실제 학습 설정 |
| `runs/merged_v2/results.csv` | 학습 및 Validation 기록 |
| `dataset_merged_v2/data.yaml` | 최종 데이터셋 경로 및 클래스 정의 |
| `dataset_merged_v2/images/`, `labels/` | 학습·평가용 데이터 (추론만 할 때는 불필요) |
| `ros_debug/tableware_seg_depth_surface.py` | 최신 YOLO + Depth + TF + 안정화 추론 노드 |
| `ros_debug/tableware_surface_click.py` | 안정화 영상 및 픽셀/표면 기하 측정 GUI |
| `ros_debug/temporal_filter.py` | ROS 독립 추적 및 Temporal filter |
| `ros_debug/surface_geometry.py` | Depth 샘플링, 3D 역투영 및 평면/기울기 계산 |
| `ros_debug/tableware_seg_depth_stable.py` | 이전 안정화 노드 (호환/비교용) |
| `tools/capture_tableware.py` | ROS RGB 이미지 촬영 |
| `tools/merge_datasets_v2.py` | 기존 식기 데이터셋과 Utility V2 병합 |
| `tests/test_temporal_filter.py` | 안정화 단위 테스트 |
| `tests/test_surface_geometry.py` | 표면 기하 단위 테스트 |

`tableware_surface_click.py`는 `stable_depth_image`를 필요로 하므로 최신 `tableware_seg_depth_surface.py`와 함께 사용해야 합니다.

## 3. 모델 및 클래스 구성

`dataset_v4`(식기)와 `dataset_utility_v2`(생활용품)를 클래스 이름 기준으로 병합한 `dataset_merged_v2`로 학습했습니다. Utility V2에는 패턴을 그리기 전후의 매직블럭과 티슈박스 이미지가 포함됩니다. 기존 7개 클래스 ID는 유지하고 신규 3개 클래스를 추가했습니다.

| ID | 클래스 | 객체 |
|---:|---|---|
| 0 | `rice_bowl` | 밥그릇 |
| 1 | `soup_bowl` | 국그릇 |
| 2 | `plate` | 접시 |
| 3 | `cup` | 컵 |
| 4 | `spoon` | 숟가락 |
| 5 | `fork` | 포크 |
| 6 | `bottle` | 물병 |
| 7 | `magic_block` | 매직블럭 |
| 8 | `tissue` | 휴지 |
| 9 | `tissue_box` | 각티슈 상자 |

`tissue`는 휴지 마스크 클래스이며, 그리퍼가 집을 `tissue_tip`의 3D 위치를 직접 출력하는 모델은 아닙니다.

최종 데이터셋: Train 1,043장 / Validation 299장 / Test 149장 (총 1,491장).

실제 `args.yaml` 기준 초기 가중치 `merged_v1/best.pt`, epochs 300(설정 상한), batch 8, imgsz 640, AdamW, patience 30, seed 42. 실제 완료 epoch 및 Validation 지표는 `results.csv`를 참조하세요. 독립 실물 테스트와 구분해야 합니다.

## 4. 실행 환경 및 설치

기존 Ubuntu 호스트와 Docker 환경을 기준으로 합니다.

| 항목 | 설정 |
|---|---|
| ROS | ROS 2 Jazzy |
| ROS_DOMAIN_ID | `80` |
| RMW | `rmw_cyclonedds_cpp` |
| Docker 컨테이너 | `yolo-detection` |
| Host 프로젝트 | `~/corecode/yolo_train/cobot2_tableware_vision_v23` |
| Docker 프로젝트 | `/yolo_train/cobot2_tableware_vision_v23` |
| GPU | CUDA (실시간 추론 `cuda:0`, YOLO CLI `device=0`) |

공유 폴더를 Host 프로젝트 위치에 배치합니다. ZIP에 `yolo_train/` 상위 폴더가 들어 있다면 압축 내부 구조를 확인하여 경로가 중첩되지 않도록 합니다.

**Host:**

```bash
PROJECT="$HOME/corecode/yolo_train/cobot2_tableware_vision_v23"
ls -lh "$PROJECT/runs/merged_v2/weights/best.pt"
docker start yolo-detection
docker inspect yolo-detection --format '{{range .Mounts}}{{println .Source "->" .Destination}}{{end}}'
```

기존 bind mount `~/corecode/yolo_train` → `/yolo_train` 및 GPU/ROS 네트워크 설정을 확인합니다. 컨테이너가 없다면 기존 팀 Docker 환경을 먼저 구성해야 합니다.

**Docker 접속 후:**

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
cd /yolo_train/cobot2_tableware_vision_v23
python3 -c 'import rclpy, cv_bridge, message_filters, tf2_ros, cv2, numpy, ultralytics, torch; print("CUDA:", torch.cuda.is_available())'
```

기존 패키지가 설치되어 있다면 재설치하지 않습니다. GUI에는 OpenCV HighGUI와 정상적인 DISPLAY 연결이 필요합니다.

## 5. 실시간 인식 실행

### 터미널 1 — Ubuntu Host: RealSense

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
ros2 launch realsense2_camera rs_launch.py \
  enable_color:=true enable_depth:=true \
  align_depth.enable:=true enable_sync:=true
```

이미 실행 중이면 중복 실행하지 않습니다. 다른 Host 터미널에서 동일 ROS 환경을 설정한 뒤 실제 토픽을 확인합니다.

```bash
ros2 topic list | grep camera
ros2 topic hz /camera/camera/color/image_raw
```

아래 실행 명령은 프로젝트에서 사용한 `/camera/camera/...` 네임스페이스 기준입니다. 카메라 토픽 이름이 다르면 실제 이름으로 변경합니다.

### 터미널 2 — Docker: 최신 통합 모델 추론

Host에서 `docker exec -it yolo-detection bash` 실행 후 Docker 내부:

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
cd /yolo_train/cobot2_tableware_vision_v23
MODEL="$PWD/runs/merged_v2/weights/best.pt"
ls -lh "$MODEL"

python3 ros_debug/tableware_seg_depth_surface.py \
  --mode infer --ros-args \
  -p "model:=$MODEL" \
  -p rgb_topic:=/camera/camera/color/image_raw \
  -p depth_topic:=/camera/camera/aligned_depth_to_color/image_raw \
  -p camera_info_topic:=/camera/camera/color/camera_info \
  -p base_frame:=base_link \
  -p device:=cuda:0 \
  -p conf:=0.25 \
  -p imgsz:=640 \
  -p max_fps:=5.0 \
  -p tracker_backend:=none \
  -p stationary_mode:=assume
```

**`assume`은 물리적으로 정지된 카메라의 수동 디버깅 전용입니다.** 로봇 통합 시에는 9절의 `require_topic`으로 변경합니다. 기존 추론 노드가 있다면 종료하여 동일 토픽에 중복 Publisher가 생기지 않도록 합니다.

### 터미널 3 — Ubuntu Host: GUI 접근 권한 (Docker에서 GUI를 띄울 경우)

```bash
xhost +SI:localuser:root
echo "$DISPLAY"
```

Docker에는 Host DISPLAY 및 `/tmp/.X11-unix` 접근이 구성되어 있어야 합니다. root 컨테이너의 로컬 X11 접근만 허용하며, 환경에 따라 Xauthority 설정이 추가로 필요할 수 있습니다.

### 터미널 4 — Docker: 표면 측정 GUI

새 Host 터미널에서 `docker exec -it yolo-detection bash` 실행 후:

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export QT_X11_NO_MITSHM=1
cd /yolo_train/cobot2_tableware_vision_v23
python3 ros_debug/tableware_surface_click.py
```

Host에 필요한 ROS/Python GUI 의존성이 설치되어 있다면 GUI 노드만 Host에서 실행해도 됩니다. Docker GUI 연결 시 `echo "$DISPLAY"`로 Host와 동일한 디스플레이인지 확인하세요.

테스트 종료 후 Ctrl+C로 추론을 종료하고, Host에서 `xhost -SI:localuser:root`로 접근 권한을 회수합니다.

## 6. 마우스 클릭, 높이 및 기울기 측정

| 조작 | 기능 |
|---|---|
| 마우스 왼쪽 클릭 | 안정화 마스크 내부 지점 측정 및 스냅샷 고정 |
| `T` (또는 `t`) | 커서를 빈 테이블 영역에 둔 뒤 테이블 평면 추정 |
| 같은 객체에서 왼쪽 클릭 2회 | 최근 두 지점 A/B의 3D 좌표와 optical slope 계산 |
| `c` | 측정 지점 및 현재 결과 초기화 (테이블 평면 유지) |
| `Space` | 실시간 영상 재개, 테이블 평면과 측정 지점 초기화 |
| `q` 또는 `ESC` | 종료 |

권장 측정 순서:

1. 카메라와 물체를 정지시키고 안정화 마스크가 나타날 때까지 기다립니다.
2. 물체가 없는 평평한 테이블 영역에 커서를 놓고 `T`를 누릅니다. 평면 적합이 성공하면 법선, RMS 오차 및 inlier 수가 터미널에 출력됩니다.
3. 접시 또는 그릇 마스크 내부의 측정할 지점을 왼쪽 클릭합니다.
4. 동일 객체의 다른 지점을 클릭해 A/B 기울기를 확인합니다. 다른 객체를 선택하면 A/B 이력이 초기화됩니다.
5. 새 장면을 관찰하려면 Space를 누르고 테이블 평면을 다시 설정합니다.

### 좌표 및 기하 결과 해석

- `camera_xyz_m`: 클릭 위치의 카메라 optical frame XYZ (m). Z는 카메라 깊이 방향입니다.
- `used_depth_m`: 클릭점에 사용된 Depth. 주변 동일 인스턴스의 유효 픽셀로 보완될 수 있습니다.
- `height_above_table_mm`: 추정 테이블 평면으로부터의 부호 있는 수직 거리 (mm). 단순 Camera Z 차이와 다릅니다.
- `local_tilt_to_optical_deg`: 국소 평면의 optical 축 기준 기울기.
- `local_tilt_to_table_deg`: 국소 평면과 테이블 평면 사이 각도. 테이블 설정 및 국소 평면 추정이 필요합니다.
- `two_point_A_B`: 동일 객체의 두 측정 지점으로 계산한 optical slope 관련 값. 테이블 평면 기준 국소 기울기와 동일하지 않습니다.
- `image_long_axis_deg`: 수저류 마스크의 이미지 평면 주축. 3D yaw 또는 손잡이 끝 방향이 확정된 값이 아닙니다.

클릭 높이는 선택 지점의 높이이며 그릇 전체의 최대 높이(`z_top`)를 자동 추정하는 기능이 아닙니다. 평면 기반 높이와 Base Z 높이는 테이블이 Base XY 평면과 평행한 경우에만 일치합니다.

## 7. Temporal Stabilization

- 최근 5프레임 중 최소 4회 검출을 요구합니다.
- 클래스 Confidence 가중 투표: 최소 3회 지지, 누적 점수 비율 65% 이상.
- Confidence EMA(alpha=0.3)는 표시 안정화 지표이며 보정된 확률이 아닙니다.
- 유효 Depth 비율과 분산 검사, 3D 이상값 제거 후 Camera XYZ 중앙값 계산.
- 마스크를 현재 객체 중심에 정렬하여 시간축 60% 투표. 얇은 마스크의 과도한 소실을 방지하기 위한 원본 마스크 fallback을 포함합니다.
- 과도한 겹침, 모호한 ID 매칭, 면적/위치 변화, 현재 검출 누락 등으로 확정이 어려운 객체는 안정화 결과에서 보류합니다.
- `tracker_backend:=none`은 자체 geometry matching 사용, `bytetrack`/`botsort`는 외부 ID를 보조 정보로 활용합니다.

| 파라미터 | 코드 기본값 |
|---|---:|
| `temporal_window` | 5 |
| `temporal_min_hits` | 4 |
| `temporal_ema_alpha` | 0.3 |
| `temporal_max_center_spread_px` | 35.0 px |
| `temporal_max_xyz_spread_m` | 0.025 m |
| `temporal_min_depth_ratio` | 0.20 |
| `temporal_max_depth_spread_m` | 0.080 m |
| `smooth_masks` | true |
| `mask_vote_ratio` | 0.60 |
| `tracker_backend` | bytetrack (실행 예시에서는 none) |
| `stationary_mode` | require_topic |
| `stationary_ttl_sec` | 1.0 s |

Temporal filter의 허용 임계값은 최종 로봇 집기 정확도를 보장하지 않습니다. 마스크 투표로 완전히 가려진 객체나 병합된 잘못된 마스크를 복원할 수 없으며, 손 검출 전용 모델은 포함되어 있지 않습니다.

## 8. ROS 2 입출력 토픽

### 입력

| 토픽 | 타입 |
|---|---|
| `/camera/camera/color/image_raw` | `sensor_msgs/msg/Image` |
| `/camera/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/msg/Image` |
| `/camera/camera/color/camera_info` | `sensor_msgs/msg/CameraInfo` |
| `/tf`, `/tf_static` | `tf2_msgs/msg/TFMessage` |
| `/assist/perception/robot_stationary` | `std_msgs/msg/Bool` (로봇 통합용) |

### 출력 (디버그 전용)

| 토픽 | 타입 | 내용 |
|---|---|---|
| `/assist/perception/scene_json` | `std_msgs/msg/String` | 단일 프레임 결과 |
| `/assist/perception/debug_image` | `sensor_msgs/msg/Image` | 원본 YOLO 마스크 영상 |
| `/assist/perception/instance_ids` | `sensor_msgs/msg/Image` | 원본 인스턴스 맵 |
| `/assist/perception/stable_scene_json` | `std_msgs/msg/String` | 확정 객체 `objects`, 보류 후보 및 이유 `candidates` |
| `/assist/perception/stable_debug_image` | `sensor_msgs/msg/Image` | 안정화 마스크, 추적 ID 및 라벨 |
| `/assist/perception/stable_instance_ids` | `sensor_msgs/msg/Image` | 안정화 클릭용 인스턴스 맵 |
| `/assist/perception/stable_depth_image` | `sensor_msgs/msg/Image` | 해당 처리 프레임의 aligned Depth 재발행 |
| `/assist/perception/surface_click_json` | `std_msgs/msg/String` | GUI 클릭 지점의 국소 기하 측정 결과 |

`stable_depth_image` 자체가 여러 프레임의 Depth 평균 영상이라는 의미는 아닙니다. 최신 코드에서는 해당 RGB와 동기화한 Depth 메시지를 재발행하며, 객체 XYZ 안정화와 클릭점 국소 Depth 계산은 별도 처리입니다.

**Host (동일 ROS 환경):**

```bash
ros2 topic list | grep /assist/perception
ros2 topic echo /assist/perception/stable_scene_json --once --field data
ros2 topic echo /assist/perception/surface_click_json --once --field data
ros2 run rqt_image_view rqt_image_view
```

RQT에서는 `stable_debug_image` 또는 `debug_image`를 선택합니다. 초기 프레임, 가림, 정지 신호 부재 시 `objects: []`가 나올 수 있습니다. `candidates` 상태를 함께 확인합니다.

## 9. TF 및 로봇 통합 시 주의사항

실제 로봇 연동에서는 추론 명령의 정지 관련 옵션을 다음으로 교체합니다.

```bash
-p stationary_mode:=require_topic \
-p stationary_topic:=/assist/perception/robot_stationary
```

상위 시스템에서 실제 정지·빈손 관측 상태를 확인한 뒤 Bool 신호를 지속 발행해야 합니다. 신호 TTL은 기본 1초이므로 충분한 여유를 두고 발행합니다(예: 5 Hz). 신호가 False 또는 만료되면 다음 처리 프레임에서 안정화 이력을 무효화합니다. 카메라 프레임 자체가 중단된 경우를 대비한 수신 측 freshness 검사도 필요합니다.

- 임의의 `True` 신호를 로봇 이동 허가로 사용하지 않습니다.
- `base_link`에서 카메라 optical frame까지의 실제 Hand-Eye 변환 및 로봇 자세 TF가 필요합니다.
- 다음 명령은 TF 연결 확인용이며 정확도 검증을 대체하지 않습니다.

```bash
ros2 run tf2_tools view_frames
ros2 run tf2_ros tf2_echo base_link camera_color_optical_frame
```

실제 frame 이름은 CameraInfo의 `header.frame_id`를 확인해 적용합니다. 코드에서는 RGB 타임스탬프의 TF를 조회하며 조회 실패 시 Base 좌표를 사용할 수 없습니다. TF 연결만으로 보정값이 정확하다는 뜻은 아닙니다.

최종 Hand-Eye Calibration 폴더 및 결과 파일은 현재 확인한 공유 ZIP에 없습니다. 별도 보존본에서 복구 및 실측 검증해야 합니다. 클릭 GUI는 Camera XYZ 및 테이블 상대 높이 계산을 제공하며, 클릭점의 Base XYZ 및 TCP 조준점 표시까지 구현된 것은 아닙니다.

### 향후 팀 서비스 연동 (2026-11-28 제안서 기준)

다음은 구현 완료 항목이 아니라 통합 시 준수할 제안 인터페이스입니다. 실제 저장소 및 팀 최종 합의를 확인해야 합니다.

- 서비스: `/assist/get_3d_position`, 타입 `od_msg/SrvDepthPosition`.
- Request: `target: string`; Response: `depth_position: float64[]`.
- 기존 `all:`: `[x, y, z, score, class_idx, fill]` 유지.
- 확장 `all2:` / `shelf2:`: `[x, y, z_top, score, class_idx, fill, yaw_deg, size_mm, stack_state, uncertain]`.
- 서비스 위치·각도 단위는 mm/deg, Camera 좌표 반환 후 `task_manager`에서 Base 변환. 디버그 JSON의 m 단위와 혼동하지 않습니다.
- `class_idx`는 모델 ID가 아니라 요청 클래스 목록 인덱스입니다.
- 포갬, 손잡이 방향, 크기, `tissue_tip`, 불확실도 등은 최종 후처리 구현·검증 필요. `magic_block`의 서비스 표현 역시 팀 합의가 필요합니다.
- 로봇 이동, 재관측, DB 및 RL 실행은 상위 모듈의 책임입니다.

## 10. Test Set 평가 및 결과 시각화

최종 데이터셋의 images/labels가 함께 공유된 경우에만 실행할 수 있습니다. YOLO CLI는 **Docker 내부**에서 실행합니다.

```bash
cd /yolo_train/cobot2_tableware_vision_v23
PROJECT="$PWD"
MODEL="$PROJECT/runs/merged_v2/weights/best.pt"
DATASET="$PROJECT/dataset_merged_v2"

yolo segment val \
  model="$MODEL" data="$DATASET/data.yaml" split=test \
  imgsz=640 batch=8 device=0 plots=True \
  project="$PROJECT/runs/evaluation" name=merged_v2_test

yolo segment predict \
  model="$MODEL" source="$DATASET/images/test" \
  imgsz=640 conf=0.25 iou=0.7 device=0 retina_masks=True \
  show_boxes=False show_labels=True show_conf=True save=True \
  project="$PROJECT/runs/predictions" name=merged_v2_test
```

**Host:**

```bash
xdg-open ~/corecode/yolo_train/cobot2_tableware_vision_v23/runs/predictions/merged_v2_test
```

재실행 시 결과 폴더 이름에 번호가 붙을 수 있습니다. 작업대별 정량 평가는 통합 클래스 ID로 재매핑된 라벨을 사용합니다. V1 학습에 사용한 이미지가 V2 Test에 포함될 가능성이 있으므로, 최종 성능은 별도 촬영 세션의 독립 실물 데이터로 추가 검증합니다.

## 11. 사진 촬영, 병합 및 재학습 (선택)

**Host — 기존 RGB 토픽에서 Enter로 촬영:**

```bash
python3 ~/corecode/yolo_train/cobot2_tableware_vision_v23/tools/capture_tableware.py \
  --topic /camera/camera/color/image_raw \
  --out ~/corecode/yolo_train/cobot2_tableware_vision_v23/dataset/raw/session_06
```

Enter 촬영, Ctrl+C 종료. `session_06`은 새 세션 예시입니다. 기존 폴더와 충돌하지 않는 이름을 선택합니다.

**Docker — 병합:** `dataset_v4`와 `dataset_utility_v2`가 모두 존재하고 출력 `dataset_merged_v2`가 아직 없을 때만 `python3 tools/merge_datasets_v2.py`를 실행합니다. 현재 완성된 데이터셋을 덮어쓰지 않습니다.

**Docker — 최종 모델을 기반으로 새 버전 학습:**

```bash
cd /yolo_train/cobot2_tableware_vision_v23
PROJECT="$PWD"
yolo segment train \
  model="$PROJECT/runs/merged_v2/weights/best.pt" \
  data="$PROJECT/dataset_merged_v2/data.yaml" \
  epochs=150 imgsz=640 batch=8 device=0 workers=4 \
  patience=30 seed=42 lr0=0.001 optimizer=AdamW \
  project="$PROJECT/runs" name=merged_v3
```

이는 추가 Fine-tuning 예시이며 기존 V2 학습을 처음부터 재현하는 명령은 아닙니다. V2 재현에는 원래 `merged_v1/best.pt`, 동일 데이터셋·환경 및 `runs/merged_v2/args.yaml` 설정이 필요합니다.

## 12. 단위 테스트 및 검증

NumPy, OpenCV가 설치된 Host 또는 Docker에서 프로젝트 루트 기준:

```bash
python3 -m unittest discover -s tests -v
```

`test_temporal_filter.py`, `test_surface_geometry.py`의 합성 데이터 기반 테스트를 실행합니다. 실물 RealSense, Hand-Eye 보정 정확도, M0609/RG2 집기 성능을 대체하지 않습니다. 팀 통합 전 위치 ±5 mm, z_top ±5 mm(목표 ±3 mm), 수저 yaw ±10°의 제안 목표를 별도로 검증합니다.

## 13. Git 공유 범위

최종 추론에 필요한 모델과 코드, 설정 및 README를 우선 공유합니다. 이전 모델, 원본 촬영 이미지, 평가/예측 결과, 중복 데이터셋은 로컬에 보존하되 Git에서 제외할 수 있습니다. 재학습이 필요하면 최종 `dataset_merged_v2` 전체를 함께 공유합니다.

기존 `.gitignore`의 `runs/*`, `*.pt` 규칙은 최종 모델도 제외할 수 있습니다. 프로젝트 루트 `.gitignore` 마지막에 다음 예외를 추가하고 확인합니다.

```gitignore
!runs/merged_v2/
runs/merged_v2/*
!runs/merged_v2/weights/
!runs/merged_v2/args.yaml
!runs/merged_v2/results.csv
!runs/merged_v2/results.png
runs/merged_v2/weights/*
!runs/merged_v2/weights/best.pt
```

```bash
git check-ignore -v --no-index runs/merged_v2/weights/best.pt
git status --short
```

`git check-ignore -v`의 마지막 일치 규칙이 `!`로 시작하는 예외라면 해당 규칙에서는 무시되지 않습니다. 상위 저장소 규칙과 실제 staged 목록도 확인합니다. 이미 Git에 추적된 이전 데이터는 `.gitignore`만으로 제외되지 않습니다.

최신 학습·평가는 `dataset_merged_v2/data.yaml`을 직접 사용합니다. 이전 7개 클래스용 `configs/data_runtime.yaml` 및 구버전 README의 모델 경로는 최종 실행 기준이 아닙니다.
