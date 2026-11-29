# COBOT2 Tableware Vision v2.3 — YOLO11 Instance Segmentation

**데이터셋은 비어 있습니다.** 카메라가 없더라도 폴더와 학습 코드를 준비하는 프로젝트입니다.
실제 로봇 제어, DSR API, `/assist/get_3d_position` 서비스 구현은 포함하지 않습니다.

## 0. 환경 / 설치 (Ubuntu HOST)

기존 Docker bind mount: `~/corecode/yolo_train` ↔ `/yolo_train`, 컨테이너 `yolo-detection`.
이 폴더를 **`~/corecode/yolo_train/` 아래에** 압축 해제합니다.

```bash
unzip ~/Downloads/cobot2_tableware_vision_v23_starter.zip -d ~/corecode/yolo_train/
ls ~/corecode/yolo_train/cobot2_tableware_vision_v23/train.py

docker start yolo-detection
docker exec -it yolo-detection bash
```

위 명령의 마지막부터는 **Docker** 안에서 작업합니다.

```bash
cd /yolo_train/cobot2_tableware_vision_v23
python3 -c 'import ultralytics, torch, yaml; print("ML packages OK")'
```

Docker에 기존 Ultralytics와 PyTorch가 있다면 다시 설치하지 마세요. torch의 CUDA 사용은 `python3 -c 'import torch; print(torch.cuda.is_available())'`로 확인.

## 1. 클래스 계약 (반드시 실제 저장소에서 확인)

첨부된 팀 v2.3 문서의 **실제 YOLO 코드 클래스 이름** 기준으로 템플릿 작성:

```text
0 bowl         (rice_bowl + soup_bowl 둘 다 포함)
1 plate        (main_plate)
2 cup
3 spoon
4 fork
5 chopsticks   (촬영하지 않았다면 미학습, 신뢰 불가)
```

> **ID 순서는 이 스타터의 제안 순서**입니다. 문서에 있는 이름만으로 기존 `config/yolo_classes.yaml`의 정확한 ID 순서를 확인할 수는 없습니다. Roboflow Export와 실제 `assist_yolo` 코드를 반드시 일치시키세요. 문서 v2.3은 밥그릇/국그릇을 YOLO로 두 클래스로 나누지 않고 *위치*로 구분합니다. `bottle`은 이 v2.3 YOLO 클래스 목록에 없습니다. 클래스 정의를 바꾸려면 팀과 합의해야 합니다.

## 2. 데이터 수집 및 Roboflow Import

- 실물 촬영 원본: `dataset/raw/session_01/` 등. 다른 세션에서 Test를 별도로 확보하세요.
- Roboflow는 Instance Segmentation(Polygon/Mask) 프로젝트. 기본적으로 Train/Val/Test 나눈 뒤 Export.
- 아래 도구는 Roboflow의 `COCO Segmentation` ZIP을 클래스 **이름**으로 매핑합니다. 여러 조각 마스크(RLE, 다중 Polygon)는 자동 처리하지 않고 오류를 냅니다.
- 원본 ZIP을 Ubuntu에서 `~/corecode/yolo_train/cobot2_tableware_vision_v23/exports/roboflow/`로 옮기세요.

**Docker** (ZIP의 정확한 파일명 사용):

```bash
cd /yolo_train/cobot2_tableware_vision_v23
python3 tools/import_roboflow_coco_seg.py --zip exports/roboflow/tableware_coco.zip --dry-run
python3 tools/import_roboflow_coco_seg.py --zip exports/roboflow/tableware_coco.zip --prefix v1_
```

기존 `cutlery_seg`(spoon/fork) polygon을 다시 쓰고 싶으면 새 클래스 ID로 재매핑:

```bash
python3 tools/import_legacy_yolo_seg.py --source /yolo_train/cutlery_seg --dry-run
python3 tools/import_legacy_yolo_seg.py --source /yolo_train/cutlery_seg --prefix oldcutlery_
```

**주의:** COCO ZIP과 legacy가 동일 원본 사진을 중복 포함한다면, 동일 이미지가 Split 간 섞이지 않도록 `check_dataset` 실행 후 검사. 우선 어떤 데이터를 합칠지 결정하고 중복 업로드하지 마세요.

일반 YOLO Segmentation Export가 가능하다면 `dataset/images/{train,val,test}`과 `dataset/labels/{train,val,test}`로 배치하세요. `.txt`의 한 행은 `class x1 y1 ... xn yn` (정규화 좌표). **4점 OBB 라벨을 그대로 사용하면 마스크는 사각형이 됩니다.**

## 3. 학습 전략: 처음부터 학습하지 말고 Fine-tuning

- 기본 모델은 `yolo11n-seg.pt` (**COCO 사전학습 가중치**)입니다. `train.py`는 이 가중치를 불러와 새 YOLO Segmentation 데이터셋의 클래스 수에 맞게 학습합니다.
- 기존 모델이 실제 검은 플라스틱 식기를 잘 인식하지 못한 것은 **사전학습을 사용했다는 사실 자체** 때문이 아닙니다. 라벨 오류, domain shift, 학습 데이터 부족, 겹침/조명/자세 변화가 원인일 수 있습니다.
- 처음부터 학습하는 `yolo11n-seg.yaml`은 무작위 가중치에서 시작하며, 지금과 같은 소규모 이미지 데이터에서는 보통 더 많은 이미지와 훈련이 필요해 **추천하지 않습니다.**
- 현재 `dataset/data.yaml`은 v2.3 문서에 언급된 6개의 YOLO **이름**을 사용하지만, **클래스 ID 순서는 실제 `config/yolo_classes.yaml`과 대조해야 합니다.**

## 4. 데이터 검사 및 Fine-tuning (Docker)

```bash
cd /yolo_train/cobot2_tableware_vision_v23
python3 train.py --check-only
# 데이터 준비 후에만 통과 (아직 비어 있으면 오류가 정상)

python3 train.py --model yolo11n-seg.pt --epochs 3 --batch 4 --device cpu --name seg_smoke
python3 train.py --model yolo11n-seg.pt --epochs 50 --batch 4 --device cpu --name tableware_v1
```

더 빠른 CUDA 머신에서 `torch.cuda.is_available()`가 True이면 `--device 0`; 그렇지 않으면 `cpu`.
학습 중 온라인 증강: ±20° 회전, 이동/크기 변형, 좌우·상하 뒤집기, 약한 HSV. Roboflow 대량 증강은 초기에는 생략.
출력은 `runs/tableware_v1/weights/best.pt`; 경로가 다르면 `find runs -name best.pt`로 확인.

## 5. Test 사진 예측 (Docker, 학습 완료 후)

```bash
cd /yolo_train/cobot2_tableware_vision_v23
MODEL=/yolo_train/cobot2_tableware_vision_v23/runs/tableware_v1/weights/best.pt
ls -l "$MODEL"

# Bounding box + 마스크 그려진 Test 이미지 생성
yolo segment predict model="$MODEL" source=/yolo_train/cobot2_tableware_vision_v23/dataset/images/test \
  imgsz=640 conf=0.25 device=cpu save=True \
  project=/yolo_train/cobot2_tableware_vision_v23/runs/predictions name=test_preview

# TEST 정량 평가 (튜닝 완료 후 마지막에 수행)
yolo segment val model="$MODEL" \
  data=/yolo_train/cobot2_tableware_vision_v23/configs/data_runtime.yaml \
  split=test imgsz=640 device=cpu
```

출력 이미지: `runs/predictions/test_preview/` (재실행하면 번호가 붙을 수 있음).
Test를 반복 튜닝에 쓰지 말고 Val을 튜닝에 사용하세요.

## 6. RealSense RGB 실시간 마스크 보기 (하드웨어 이용 가능해진 후)

**Ubuntu 호스트 터미널 1**:

```bash
realsense
```

**Docker 터미널 2**: `docker exec -it yolo-detection bash` 후

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
MODEL=/yolo_train/cobot2_tableware_vision_v23/runs/tableware_v1/weights/best.pt
ls "$MODEL"
python3 /yolo_train/cobot2_tableware_vision_v23/ros_debug/tableware_seg_view.py \
 --ros-args -p "model:=$MODEL" -p image_topic:=/camera/color/image_raw \
 -p output_topic:=/assist/perception/debug_image -p device:=cpu -p conf:=0.25 -p imgsz:=640
```

**Ubuntu 호스트 터미널 3**:

```bash
ros2 run rqt_image_view rqt_image_view
```

프로그램의 토픽 선택 메뉴에서 `/assist/perception/debug_image` 선택. ROS_DOMAIN_ID / RMW 구현이 두 환경에서 일치해야 합니다.
이 ROS 디버그 노드는 **로봇을 움직이지 않고 RGB 시각화만** 합니다. 실제 `/assist/get_3d_position`(od_msg 서비스), Depth-3D, mm/deg/TF 변환은 실 저장소의 인터페이스 확인 후 별도로 연동해야 합니다.

## 7. 빈 폴더 및 권한

ZIP은 `dataset` 등 디렉터리와 `.gitkeep`만 포함하고, **학습 사진/라벨/가중치 파일은 포함하지 않습니다.**
원본 파일은 호스트에서 관리하고 Docker 공유 폴더에 두세요.
호스트에서 `Permission denied`면 소유권을 확인하고 **이 프로젝트 폴더에만** 적용:

```bash
sudo chown -R "$USER":"$(id -gn)" ~/corecode/yolo_train/cobot2_tableware_vision_v23
```
