# soup_rice separated.v1i.coco-segmentation.zip → YOLO11 Segmentation v2

원본 데이터셋: 512 images, 1,335 COCO RLE annotations. Roboflow resize 432×432 Stretch.

**이 ZIP은 기존 `dataset/`, `train.py`, `runs/`를 변경하지 않습니다.**
새 데이터셋은 `dataset_v2/`이며, Python 기존 `train.py --data dataset_v2/data.yaml`로 학습합니다.

## 클래스 ID (새로 학습하는 모델 전용)

```yaml
names:
  0: rice_bowl
  1: soup_bowl
  2: plate
  3: cup
  4: spoon
  5: fork
```

COCO 원본 클래스 ID와 다르므로 기존 YOLO TXT와 섞지 마세요.
원본 Roboflow의 `soup-rice-separated` category ID 0은 상위 분류명일 뿐 실제 어노테이션에 쓰이지 않았습니다.
`chopsticks`는 새 ZIP에 없으므로 모델 학습에 포함하지 않았습니다.

## 주의 사항

- 원본 마스크 전부 압축 RLE. 기존 `tools/import_roboflow_coco_seg.py`는 RLE를 받지 않으므로 이 ZIP에는 RLE를 변환한 실제 YOLO polygon 파일을 동봉했습니다.
- 물체로 보기 어려운 <32 pixel 마스크 162개를 제거했습니다. 1,173개 유효 Polygon이 남았습니다. Train/Val/Test = 358/103/51장.
- 객체가 없는 이미지도 유지됩니다 (10장). 단, 이 이미지 중 라벨 누락이 아닌지 QA 필요.
- 같은 촬영 세션의 연속 이미지가 Train/Val/Test에 나뉘었을 가능성이 있으므로 Test 점수를 실제 일반화 성능으로 단정하지 마세요. 물리적으로 겹치거나 포개진 두 그릇 사진은 일부만 확인되므로 추가 촬영·라벨 검수 권장.
- 원본 이미지 432×432 Stretch; 향후 재수집·export 시 aspect ratio 보존 권장.
- 클래스 이름을 `rice_bowl`, `soup_bowl`로 나눈 건 v2.3의 기존 `bowl` 인터페이스와 다릅니다. 실제 로봇 서비스 및 task_manager는 별도 변경이 필요합니다.

## Ubuntu HOST: 설치

```bash
PROJECT="$HOME/corecode/yolo_train/cobot2_tableware_vision_v23"
ls -lh "$PROJECT/train.py"     # 프로젝트가 정확히 존재하는지 확인
ls -ld "$PROJECT/dataset_v2"  # 이미 존재하면 덮어쓰지 말고 확인
unzip -n "$HOME/Downloads/tableware_rice_soup_v2_yolo_seg_ready.zip" -d "$PROJECT/"
```

다운로드한 원본 ZIP 보존 (선택):

```bash
mkdir -p "$PROJECT/exports/roboflow"
cp "$HOME/Downloads/soup_rice separated.v1i.coco-segmentation.zip" \
   "$PROJECT/exports/roboflow/soup_rice_v2_original.zip"
```

## Docker: 검사 → smoke → 100 Epoch

```bash
docker start yolo-detection
docker exec -it yolo-detection bash
# 이후는 Docker 내부
cd /yolo_train/cobot2_tableware_vision_v23
python3 train.py --data dataset_v2/data.yaml --check-only
python3 train.py --data dataset_v2/data.yaml --model yolo11n-seg.pt \
  --epochs 3 --imgsz 640 --batch 4 --device cpu --name rice_soup_v2_smoke
python3 train.py --data dataset_v2/data.yaml --model yolo11n-seg.pt \
  --epochs 100 --imgsz 640 --batch 4 --device cpu --patience 30 \
  --name rice_soup_v2_100ep
```

학습한 모델(별도 폴더): `runs/rice_soup_v2_100ep/weights/best.pt`.
프로젝트의 `train.py`는 학습 때 `configs/data_runtime.yaml`을 새로 작성합니다.

## Docker: 저장된 이미지 평가

```bash
cd /yolo_train/cobot2_tableware_vision_v23
MODEL="$PWD/runs/rice_soup_v2_100ep/weights/best.pt"
# 눈으로 마스크 확인 (최종 test 점수와는 별개)
yolo segment predict model="$MODEL" source="$PWD/dataset_v2/images/test" \
  imgsz=640 conf=0.25 device=cpu save=True \
  project="$PWD/runs/predictions" name=rice_soup_v2_test
# 학습이 완료된 후에만 데이터 경로가 정확히 반영됨
python3 - <<'PY'
import yaml
x=yaml.safe_load(open('configs/data_runtime.yaml'))
print(x)
PY
# 정량 평가(반복 튜닝에는 split=val 사용, 최종 평가만 split=test)
yolo segment val model="$MODEL" data="$PWD/configs/data_runtime.yaml" \
  split=test imgsz=640 device=cpu
```

## RealSense 실시간 RGB 마스크 테스트

카메라 실행 후 Docker 내부:

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
python3 /yolo_train/cobot2_tableware_vision_v23/ros_debug/tableware_seg_view.py \
  --ros-args \
  -p model:=/yolo_train/cobot2_tableware_vision_v23/runs/rice_soup_v2_100ep/weights/best.pt \
  -p image_topic:=/camera/color/image_raw \
  -p device:=cpu -p conf:=0.25
```

Ubuntu에서 `ros2 run rqt_image_view rqt_image_view`를 열고 `/assist/perception/debug_image` 선택.
RGB 시각화만 하며 DSR 로봇을 움직이지 않습니다.

## 다른 Roboflow COCO RLE ZIP에 재사용하기

업로드한 새 ZIP을 `exports/roboflow/`에 둔 뒤, `dataset_v3/`처럼 비어있는 새로운 경로로 변환합니다.

```bash
python3 tools/import_roboflow_rle_to_yolo_v2.py \
  --zip 'exports/roboflow/soup_rice_v2_original.zip' \
  --output dataset_v3 --dry-run
python3 tools/import_roboflow_rle_to_yolo_v2.py \
  --zip 'exports/roboflow/soup_rice_v2_original.zip' \
  --output dataset_v3
```

이 변환기는 정확히 여섯 클래스 (`rice_bowl`, `soup_bowl`, `plate`, `cup`, `spoon`, `fork`)만 받으며,
새 폴더가 이미 존재하고 비어 있지 않으면 중단합니다. 변경된 새 클래스에는 클래스 목록을 수정해야 합니다.
