# RGB-D Tableware Perception System

## 1. Project Overview

본 프로젝트는 가정용 협동로봇의 식탁 정리 및 식기 조작을 위한
YOLO11 기반 RGB-D 객체 인식 시스템이다.

RealSense 카메라와 Instance Segmentation을 이용하여 식기의 종류,
마스크, 3차원 위치 및 기하학적 정보를 추출한다.

일반적인 YOLO 객체 인식에서 발생하는 검출 불안정성, 객체 가림,
중복 검출, 마스크 분리 등의 문제를 개선하기 위한 후처리
알고리즘을 포함한다.

### Hardware

- Doosan Robotics M0609
- OnRobot RG2 Gripper
- Intel RealSense RGB-D Camera
- Eye-in-Hand Camera Configuration

### Software

- Ubuntu 24.04
- ROS 2 Jazzy
- Docker
- Python
- PyTorch / CUDA
- Ultralytics YOLO11
- OpenCV
- NumPy
- Cyclone DDS

---

## 2. Trained Model

### Model Architecture

YOLO11n-seg 기반 Fine-tuning 모델

### Final Model

    runs/merged_v2/weights/best.pt

### Dataset

    dataset_merged_v2/

최종 학습 데이터셋은 총 1,491장의 이미지로 구성되었다.

기존 식기 데이터셋과 신규 작업 환경 데이터를 통합했으며,
잘못된 Annotation 제거, 클래스 재매핑 및 데이터셋 병합을
수행하였다.

### Object Classes

| ID | Class | Description |
|---:|---|---|
| 0 | rice_bowl | 밥그릇 |
| 1 | soup_bowl | 국그릇 |
| 2 | plate | 접시 |
| 3 | cup | 컵 |
| 4 | spoon | 숟가락 |
| 5 | fork | 포크 |
| 6 | bottle | 물병 |
| 7 | magic_block | 매직블록 |
| 8 | tissue | 휴지 |
| 9 | tissue_box | 각티슈 |

위 ID는 학습 모델의 클래스 번호이며,
RL 서비스에서 사용하는 클래스 인덱스와는 구분해야 한다.

---

## 3. Perception Pipeline

    RealSense RGB-D Camera
              |
              v
    YOLO11 Instance Segmentation
              |
              v
    Containment Duplicate Filtering
              |
              +-----------------------------+
              |                             |
              v                             v
    Occlusion Instance Merging       Amodal Reconstruction
              |                             |
    RGB-D Geometry Estimation        Connected Components
              |                             |
    Depth-aware Overlap              Convex Hull
              |                             |
    Class & Depth-aware Tracking     Robust Ellipse Fitting
              |                             |
    Temporal Stabilization           Template Memory
              |                             |
    Confidence EMA                   Rim Reconstruction
              |                             |
    Surface Geometry                       |
              |                             |
              +--------------+--------------+
                             |
                   Integrated Visualization
                             |
                   XYZ / Height / Tilt

위 구조는 전체 기능의 개념적 데이터 흐름이다.
측정용 데이터와 복원된 시각화 데이터는 분리하여 관리한다.

---

## 4. Implemented Algorithms

### 4.1 YOLO Instance Segmentation

Bounding Box뿐만 아니라 객체별 Pixel-level Mask를 추출한다.

객체별 Class, Confidence, Bounding Box 및 Segmentation Mask를
이후 후처리 알고리즘의 입력으로 사용한다.

### 4.2 RGB-D Fusion

RGB 영상과 Aligned Depth 영상을 이용하여 각 객체의
3차원 좌표를 계산한다.

Camera Intrinsic Parameter를 이용한 역투영:

    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    Z = depth(u, v)

유효하지 않은 Depth 및 Outlier를 제외하고,
유효 픽셀의 통계값을 이용하여 위치를 추정한다.

### 4.3 Temporal Stabilization

여러 프레임의 검출 결과를 비교하여 일시적인 오검출 및
마스크 불안정성을 감소시킨다.

주요 설정:

- Temporal Window: 5 frames
- Minimum Hits: 3 frames
- Maximum Inference FPS: 10

객체 중심, 마스크 면적, 깊이 및 검출 이력을 활용한다.

### 4.4 Confidence EMA

Exponential Moving Average를 이용하여 Confidence의
시간축 변동을 완화한다.

    EMA(t) = alpha * confidence(t)
             + (1 - alpha) * EMA(t-1)

현재 권장 Alpha 값: 0.15

Alpha는 Confidence 평활화 계수이며,
YOLO 검출 임계값과는 별개의 파라미터이다.

### 4.5 Class & Depth-aware Tracking

프레임 간 동일 객체를 추적하기 위해 다음 정보를 사용한다.

- Object Class
- Bounding Box IoU
- Mask IoU
- Object Center Distance
- Depth Consistency
- Previous Tracking History

객체별 Tracking ID가 불필요하게 변경되는 현상을 완화한다.

### 4.6 Hysteresis

일시적인 검출 누락으로 인해 객체 마스크가 즉시 사라지는
현상을 줄이기 위한 시각화 알고리즘이다.

이전 객체의 형상 및 검출 이력을 짧은 시간 동안 유지한다.

기본 Display Hold Time: 0.45 sec

유지된 마스크는 현재 측정된 XYZ로 취급하지 않는다.

### 4.7 Occlusion Instance Merging

숟가락이나 포크에 의해 하나의 객체가 여러 인스턴스로
분리되는 경우를 처리한다.

판단 요소:

- 동일 클래스
- 마스크 간 거리
- Depth Consistency
- 전체 객체 형상의 타당성
- Occluder 존재 여부

동일 객체의 조각이라는 근거가 충분한 경우 병합한다.

### 4.8 Depth-aware Overlap Separation

객체 마스크가 서로 겹치는 경우 RGB-D 정보를 이용하여
관측된 표면을 구분한다.

실제 포개진 그릇과 수저에 의한 가림을 고려한다.

겹침 자체를 무조건 중복 검출로 판단하지 않는다.

### 4.9 IoS-based Containment Duplicate Filtering

정상적인 전체 객체 내부에 작은 중복 객체가 생성되는
문제를 처리하기 위한 알고리즘이다.

IoU:

    IoU(A, B) = Intersection(A, B) / Union(A, B)

IoS:

    IoS(A, B) = Intersection(A, B) / min(Area(A), Area(B))

작은 객체가 큰 객체에 완전히 포함된 경우,
IoU는 낮더라도 IoS는 1에 가까워질 수 있다.

추가 판단 요소:

- Class Consistency
- Bounding Box Containment
- Mask Containment
- Mask Area Ratio
- Ellipse Shape Consistency
- Cutlery Boundary Evidence
- Depth Continuity

실제로 포개진 동일 종류의 그릇을 잘못 제거하지 않도록
IoS만을 기준으로 객체를 삭제하지 않는다.

### 4.10 Amodal Segmentation

가려진 부분을 포함하는 전체 객체 형상을 추정한다.

실제 관측된 Visible Mask와 추정된 Amodal Mask를
별도로 관리한다.

가려진 그릇의 전체 외곽 및 중심을 추정하여
시각화 안정성을 개선한다.

### 4.11 Template Memory

객체가 가려지지 않았을 때의 정상 마스크를 저장하고,
이후 가림이 발생했을 때 기존 형상을 활용한다.

현재 위치, 클래스 및 관측 형상과 일치하는 경우에만
이전 Template을 활용한다.

### 4.12 Connected Component Analysis

하나의 Instance Mask 내부에 여러 연결 영역이 존재하는지
판단한다.

하나의 객체가 여러 인스턴스로 검출되는 문제와,
하나의 인스턴스 내부에서 마스크가 분리되는 문제를
구분한다.

OpenCV connectedComponentsWithStats를 활용한다.

### 4.13 Convex Hull

분리된 마스크 영역의 외곽점으로부터 전체 형상 후보를
생성한다.

그릇 외곽선 복원 및 Ellipse Fitting의 입력으로 활용한다.

### 4.14 Robust Ellipse Fitting

비스듬한 카메라 시점에서 원형 그릇이 타원으로 관측되는
특성을 활용하여 전체 외곽선을 추정한다.

    x'^2 / a^2 + y'^2 / b^2 = 1

가림 경계와 이미지 경계에서 잘린 점을 제외하고
외곽 형상을 추정하도록 개선하였다.

### 4.15 Rim-based Mask Reconstruction

최신 V3 형상 복원 알고리즘이다.

다음 알고리즘을 종합적으로 활용한다.

- Connected Component Analysis
- External Contour Extraction
- Convex Hull
- Robust Ellipse Fitting
- Template Memory
- Occluder-aware Mask Completion

화면 경계에 걸린 그릇도 영상 내부 범위에서
복원할 수 있도록 개선하였다.

### 4.16 RANSAC Plane Estimation

RGB-D Point Cloud에서 테이블 평면을 추정한다.

    ax + by + cz + d = 0

RANSAC을 이용하여 평면에 속하지 않는 Outlier의
영향을 감소시킨다.

SVD 기반 평면 보정을 이용하여 표면 기하 정보를
추정한다.

### 4.17 Surface Geometry

관측된 3차원 데이터를 이용하여 다음 정보를 계산한다.

- Camera XYZ
- Base XYZ (TF 연결 및 검증 시)
- Table Plane
- Object Height
- Surface Normal
- Surface Tilt
- Two-point Angle

PCA 등 기하학적 분석을 활용한다.

### 4.18 Hand-Eye Calibration

Eye-in-Hand 카메라와 로봇 사이의 좌표 변환을 위한
Calibration 관련 코드를 포함한다.

실제 로봇 시스템에서 사용하기 전 변환 방향,
좌표계, 단위 및 Calibration 정확도를 검증해야 한다.

---

## 5. Project Structure

    PROJECT_DIR/
    |
    |-- dataset/
    |-- dataset_merged_v1/
    |-- dataset_merged_v2/
    |-- dataset_utility_v1/
    |
    |-- runs/
    |   `-- merged_v2/
    |       `-- weights/
    |           `-- best.pt
    |
    |-- ros_debug/
    |   |-- tableware_seg_depth_surface.py
    |   |-- tableware_seg_depth_occlusion.py
    |   |-- tableware_seg_depth_hysteresis.py
    |   |-- tableware_seg_depth_amodal.py
    |   |-- tableware_seg_depth_containment.py
    |   |-- tableware_seg_depth_containment_v2.py
    |   |-- tableware_seg_depth_rim_v3.py
    |   |
    |   |-- temporal_filter.py
    |   |-- temporal_occlusion.py
    |   |-- occlusion_merge.py
    |   |-- containment_filter.py
    |   |-- containment_filter_v2.py
    |   |-- amodal_preview.py
    |   |-- amodal_clean_v2.py
    |   |-- rim_reconstruction.py
    |   |-- surface_geometry.py
    |   |
    |   |-- tableware_surface_click.py
    |   `-- tableware_rim_click.py
    |
    |-- handeye_m0609_realsense/
    |-- tests/
    |-- tools/
    `-- README.md

위 구조는 지금까지 개발한 주요 파일을 기준으로 작성하였다.
실제 배포 브랜치에 포함된 파일은 별도로 확인한다.

기존 버전의 Python 파일은 최신 코드에서 참조할 수 있으므로
의존 관계를 확인하기 전에는 삭제하지 않는다.

---

## 6. Installation

### Step 1. Download Repository

기존 팀 Git 저장소에서 다음 명령어를 실행한다.

```bash
git fetch origin
git switch Final_model
git pull --ff-only origin Final_model
```

기존 변경사항이 있는 경우 먼저 확인하고 보존한다.

### Step 2. Environment

기존 YOLO Docker 환경을 사용한다.

Docker 내부에서 프로젝트 디렉토리와 학습 모델에
접근할 수 있도록 Volume Mount가 설정되어 있어야 한다.

프로젝트 경로는 각자 환경에 맞게 설정한다.

```bash
PROJECT_DIR=""
```

필수 Python 라이브러리:

- ultralytics
- torch
- numpy
- opencv-python

ROS 2 관련 의존성:

- rclpy
- sensor_msgs
- std_msgs
- cv_bridge
- message_filters
- tf2_ros
- rmw_cyclonedds_cpp
- realsense2_camera

실제 설치된 버전과 CUDA 호환성을 확인해야 한다.

---

## 7. Execution

최신 실행 기준은 Rim Reconstruction V3이다.

### Terminal 1 — RealSense Camera (Host)

```bash
source /opt/ros/jazzy/setup.bash

export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

ros2 launch realsense2_camera rs_launch.py \
  enable_color:=true \
  enable_depth:=true \
  align_depth.enable:=true \
  enable_sync:=true
```

이미 카메라가 실행 중이라면 중복 실행하지 않는다.

### Terminal 2 — Camera Verification (Host)

```bash
source /opt/ros/jazzy/setup.bash

export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

ros2 topic list | grep camera
```

필수 카메라 토픽:

    /camera/camera/color/image_raw
    /camera/camera/aligned_depth_to_color/image_raw
    /camera/camera/color/camera_info

영상 발행 속도 확인:

```bash
ros2 topic hz /camera/camera/color/image_raw
```

Ctrl+C로 확인을 종료한다.

### Terminal 3 — Inference Node (Docker)

기존 컨테이너 확인:

```bash
docker ps -a
```

컨테이너 시작:

```bash
docker start yolo-detection
```

기존 추론 프로세스 확인:

```bash
docker exec yolo-detection pgrep -af 'tableware_seg_depth'
```

기존 테스트용 추론 노드가 실행 중이라면,
해당 프로세스를 확인한 뒤 종료한다.

```bash
docker exec yolo-detection pkill -TERM -f '[t]ableware_seg_depth'
```

공용 시스템에서 다른 팀원이 사용 중인 노드는
임의로 종료하지 않는다.

Docker 접속:

```bash
docker exec -it yolo-detection bash
```

ROS 환경 설정:

```bash
source /opt/ros/jazzy/setup.bash

export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export QT_X11_NO_MITSHM=1
```

Docker 내부 프로젝트 경로를 입력한다.

```bash
PROJECT_DIR=""

cd "${PROJECT_DIR:?Set PROJECT_DIR first}"

MODEL="$PWD/runs/merged_v2/weights/best.pt"

ls -lh "$MODEL"
```

최신 추론 노드 실행:

```bash
python3 ros_debug/tableware_seg_depth_rim_v3.py \
  --mode infer \
  --ros-args \
  -p "model:=$MODEL" \
  -p rgb_topic:=/camera/camera/color/image_raw \
  -p depth_topic:=/camera/camera/aligned_depth_to_color/image_raw \
  -p camera_info_topic:=/camera/camera/color/camera_info \
  -p device:=cuda:0 \
  -p conf:=0.25 \
  -p imgsz:=640 \
  -p max_fps:=10.0 \
  -p tracker_backend:=none \
  -p stationary_mode:=assume \
  -p temporal_window:=5 \
  -p temporal_min_hits:=3 \
  -p temporal_ema_alpha:=0.15 \
  -p occlusion_merge_enable:=true \
  -p containment_enable:=true
```

IMPORTANT:

stationary_mode:=assume은 디버깅 전용 설정이다.

로봇과 카메라가 완전히 정지한 상태에서만 사용한다.
실제 로봇 연동 시에는 정지 상태를 검증하는 인터페이스가
필요하다.

### Terminal 4 — RQT Visualization (Host)

```bash
source /opt/ros/jazzy/setup.bash

export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp

ros2 run rqt_image_view rqt_image_view
```

전체 형상 복원 결과:

    /assist/perception/amodal_debug_image

통합 측정 시각화:

    /assist/perception/rim_click_image

순수 YOLO 검출 결과:

    /assist/perception/containment_raw_image

### Terminal 5 — Interactive XYZ Measurement (Docker)

Docker의 GUI 출력 권한 및 DISPLAY 환경이
설정되어 있어야 한다.

```bash
docker exec -it yolo-detection bash
```

```bash
source /opt/ros/jazzy/setup.bash

export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export QT_X11_NO_MITSHM=1

PROJECT_DIR=""

cd "${PROJECT_DIR:?Set PROJECT_DIR first}"

python3 ros_debug/tableware_rim_click.py
```

최신 클릭 시각화는 tableware_rim_click.py를 사용한다.

기존 tableware_surface_click.py는 이전 버전의
측정용 시각화이다.

---

## 8. ROS 2 Topics

| Topic | Description |
|---|---|
| /assist/perception/containment_raw_image | 후처리 전 YOLO 검출 |
| /assist/perception/debug_image | 중복 제거 및 병합 결과 |
| /assist/perception/stable_debug_image | 측정용 안정화 영상 |
| /assist/perception/amodal_debug_image | 전체 형상 복원 영상 |
| /assist/perception/rim_click_image | 통합 클릭 시각화 |
| /assist/perception/rim_click_ids | 클릭 가능 영역 ID |
| /assist/perception/instance_ids | 객체 ID Map |
| /assist/perception/stable_instance_ids | 안정화된 객체 ID Map |
| /assist/perception/stable_depth_image | 측정용 Depth 영상 |
| /assist/perception/scene_json | 객체별 검출 및 좌표 정보 |
| /assist/perception/stable_scene_json | 안정화된 객체 정보 |

실제 발행 토픽 확인:

```bash
ros2 topic list | grep /assist/perception
```

---

## 9. Main Parameters

| Parameter | Default / Execution Value | Description |
|---|---:|---|
| conf | 0.25 | YOLO Confidence Threshold |
| imgsz | 640 | Inference Image Size |
| max_fps | 10.0 | Maximum Inference FPS |
| temporal_window | 5 | Temporal History Window |
| temporal_min_hits | 3 | Minimum Detection Hits |
| temporal_ema_alpha | 0.15 | Confidence EMA Alpha |
| tracker_backend | none | Internal Tracking 사용 |
| occlusion_merge_enable | true | Occlusion Merging |
| containment_enable | true | Duplicate Filtering |
| stationary_mode | assume | Debug-only Stationary Mode |

위 값은 현재 테스트용 실행 설정이며,
실물 검증을 통해 조정할 수 있다.

---

## 10. Troubleshooting

### 10.1 Unstable Mask / Duplicate Publishers

여러 버전의 추론 노드를 동시에 실행하면 같은 ROS Topic에
서로 다른 결과가 발행될 수 있다.

```bash
ros2 topic info /assist/perception/stable_debug_image -v
```

정상 Publisher 개수:

    Publisher count: 1

기존 추론 프로세스 확인:

```bash
docker exec yolo-detection pgrep -af 'tableware_seg_depth'
```

### 10.2 No Camera Image

```bash
ros2 topic list | grep camera

ros2 topic hz /camera/camera/color/image_raw
```

확인 사항:

- RealSense 연결
- Aligned Depth 활성화
- ROS_DOMAIN_ID 일치
- RMW_IMPLEMENTATION 일치
- Docker Network 설정

### 10.3 Mask Splitting / Duplicate Detection

다음 세 가지 토픽을 비교한다.

    /assist/perception/containment_raw_image
    /assist/perception/amodal_debug_image
    /assist/perception/stable_debug_image

객체별 데이터 확인:

```bash
ros2 topic echo \
  /assist/perception/scene_json \
  --field data --once
```

주요 진단 항목:

- containment_raw_count
- containment_removed_count
- containment_audit
- preview_only_audit
- occlusion_merged_pairs
- Connected Component Count
- Reconstruction Method
- Added Pixels

동일 클래스의 객체가 여러 개 검출되는 문제와
한 Instance Mask가 여러 조각으로 분리되는 문제를
구분해야 한다.

### 10.4 TF Not Available

scene_json에서 tf_available이 false인 경우,
Camera 좌표는 계산할 수 있지만 Base 좌표는
사용할 수 없다.

TF 및 Hand-Eye Calibration 상태를 확인한다.

### 10.5 CUDA Error

GPU 인식 여부 확인:

```bash
nvidia-smi
```

```bash
python3 -c "import torch; print(torch.cuda.is_available())"
```

GPU를 사용할 수 없는 경우 추론 노드의 device를
cpu로 변경할 수 있다.

단, CPU 환경에서는 추론 속도가 감소할 수 있다.

---

## 11. Unit Tests

프로젝트 디렉토리에서 다음 명령어를 실행한다.

```bash
python3 -m unittest discover -s tests -v
```

검증 대상:

- Surface Geometry
- Temporal Filtering
- Occlusion Merging
- Hysteresis
- Class & Depth-aware Tracking
- Amodal Preview
- Containment Filtering
- Rim Reconstruction
- Inferred Mask Measurement Blocking

단위 테스트 통과는 실제 로봇 작업에서의
성능 또는 안전성을 보장하지 않는다.

---

## 12. Integration Interface

팀의 인식-RL 인터페이스 제안은 다음 서비스를 사용한다.

    Service: /assist/get_3d_position
    Type: od_msg/SrvDepthPosition

Request:

    string target

Response:

    float64[] depth_position

기존 all 요청은 객체당 6개 데이터를 사용하는 구조이다.

    [x, y, z, score, class_idx, fill]

확장 제안 all2 / shelf2 요청은 객체당 10개 데이터를
사용한다.

    [
        x,
        y,
        z_top,
        score,
        class_idx,
        fill,
        yaw_deg,
        size_mm,
        stack_state,
        uncertain
    ]

단위:

- Position: mm
- Rotation: deg
- Size: mm
- Confidence: 0 to 1
- Fill: 0 to 1, unknown = -1

카메라 좌표에서 Base 좌표로의 변환은
팀 인터페이스 계약에 따라 task_manager에서 처리한다.

ROS TF에서 사용하는 m/rad와 서비스에서 사용하는
mm/deg를 구분해야 한다.

IMPORTANT:

위 서비스는 팀 통합 인터페이스 제안을 설명한 것이다.

현재 디버깅 노드가 해당 서비스를 완전히 구현했다는
의미는 아니다. 실제 서비스 서버, 클래스 매핑 및
응답 필드의 구현 상태는 팀 저장소에서 확인해야 한다.

---

## 13. Safety and Measurement Rules

1. 로봇과 카메라가 완전히 정지한 상태에서 관측한다.
2. 실제 작업용 관측은 로봇이 빈손인 상태에서 수행한다.
3. Amodal Mask는 추정된 전체 형상이다.
4. 복원 영역은 실제 측정된 Depth로 취급하지 않는다.
5. 추정된 마스크를 직접 Grasp Point로 사용하지 않는다.
6. TF가 검증되지 않은 경우 Base 좌표를 사용하지 않는다.
7. 불확실한 포갬 및 가림 객체는 추가 관측이 필요하다.
8. Perception Node는 로봇을 직접 움직이지 않는다.
9. 현재 XYZ 출력은 디버깅용 기하 추정값이다.
10. 실제 Grasp Planning과 안전 검증은 별도로 수행한다.

---

## 14. Development History

| Version | Main Features |
|---|---|
| Surface | RGB-D Fusion, XYZ, Height, Tilt |
| Occlusion | 분리된 인스턴스 병합 |
| Hysteresis | Tracking 및 시간축 안정성 개선 |
| Amodal | Template Memory 및 전체 형상 복원 |
| Containment V1 | IoS 기반 중복 검출 제거 |
| Containment V2 | 측정 및 시각화용 중복 제거 분리 |
| Rim V3 | Connected Components 및 외곽 복원, 클릭 화면 통합 |

---

## 15. Current Limitations and Future Work

- 600 mm 높이에서 수저가 그릇을 가리는 장면의
  추가 학습 및 성능 평가
- 동일 클래스의 실제 포개진 그릇과 중복 검출 구분
- 숟가락 아래에 가려진 포크의 전체 형상 복원
- 길쭉한 수저의 PCA 기반 축 및 형상 연결
- 수저 손잡이 방향 및 Yaw 추정 검증
- Object Grasp Point / Grasp Width
- TCP Crosshair 및 Gripper Width 시각화 통합
- Stack State 및 Uncertainty 판단
- Hand-Eye Calibration 정확도 검증
- RL Service Interface Integration
- 실제 로봇 Pick-and-Place 검증
- 관측 자세별 인식 정확도 및 실시간 FPS 평가

현재 그릇 중심의 Amodal Reconstruction이 구현되어 있으나,
수저끼리 겹칠 때 아래쪽 수저의 완전한 형상 복원은
추가 개선이 필요하다.

---

## 16. Summary

본 프로젝트는 YOLO11 Instance Segmentation을 기반으로
RGB-D Fusion, Temporal Stabilization, Tracking,
Occlusion Handling, IoS Duplicate Filtering,
Amodal Segmentation 및 Rim-based Reconstruction을
통합한 객체 인식 시스템이다.

최신 디버깅용 추론 노드:

    ros_debug/tableware_seg_depth_rim_v3.py

최신 클릭 측정 노드:

    ros_debug/tableware_rim_click.py

최종 모델:

    runs/merged_v2/weights/best.pt

Git Branch:

    Final_model
