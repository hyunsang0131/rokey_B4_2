# Rim V3 — 단일 인스턴스 마스크 복원 + 클릭 측정 화면 통합

기준: JinJJA_Final.zip + tableware_containment_v2_patch.zip. 기존 가중치와 측정용 처리(Containment/Fragment Merge/Overlap/Temporal/Depth/TF)는 유지. 이 패치는 별도 추론·뷰어 파일과 시각화용 모듈을 추가한다. 이전 V2의 두 보조 모듈도 동일본으로 포함한다. 모델 학습, RL 서비스 및 실제 집기 동작은 변경하지 않는다.

## 설치 (Host)

```bash
cd ~/corecode/yolo_train/cobot2_tableware_vision_v23
unzip -n ~/Downloads/tableware_rim_v3_patch.zip
docker exec yolo-detection pkill -TERM -f '[t]ableware_seg_depth'
docker exec yolo-detection pkill -TERM -f '[t]ableware_surface_click|[t]ableware_rim_click'
```

`-n`은 기존 파일을 보존한다. 기존 프로세스가 없으면 pkill의 종료 코드는 1일 수 있다. 다른 Host/컨테이너 추론 노드도 확인하고, `/assist/perception/stable_debug_image` Publisher가 0개(또는 토픽 없음)인 상태에서 새 노드 하나만 시작한다. RealSense는 유지한다.

## 추론 (Docker)

```bash
docker exec -it yolo-detection bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
cd /yolo_train/cobot2_tableware_vision_v23
MODEL="$PWD/runs/merged_v2/weights/best.pt"
python3 ros_debug/tableware_seg_depth_rim_v3.py --mode infer --ros-args \
  -p "model:=$MODEL" \
  -p rgb_topic:=/camera/camera/color/image_raw \
  -p depth_topic:=/camera/camera/aligned_depth_to_color/image_raw \
  -p camera_info_topic:=/camera/camera/color/camera_info \
  -p device:=cuda:0 -p conf:=0.25 -p imgsz:=640 -p max_fps:=10.0 \
  -p tracker_backend:=none -p stationary_mode:=assume \
  -p temporal_window:=5 -p temporal_min_hits:=3 -p temporal_ema_alpha:=0.15 \
  -p occlusion_merge_enable:=true -p containment_enable:=true
```

assume은 물리적으로 정지한 카메라 디버깅에 한정. 실운영에는 권위 있는 stationary 신호 및 빈손/관측 자세 검증 필요.

## 새 클릭 창 (다른 Docker 터미널)

```bash
docker exec -it yolo-detection bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export QT_X11_NO_MITSHM=1
cd /yolo_train/cobot2_tableware_vision_v23
python3 ros_debug/tableware_rim_click.py
```

기존 `tableware_surface_click.py`가 아니라 새 파일을 실행한다. GUI X11 권한 문제 시 Host에서 `xhost +SI:localuser:root` 후 재시도. RQT에서도 `/assist/perception/amodal_debug_image` 또는 `/assist/perception/rim_click_image`로 동일 복원 화면 확인 가능. `stable_debug_image`는 비교용 기존 측정 화면이다.

## 변경 사항
- 8-connectivity CCA로 원본 / 실제 측정 / 안정화 마스크 연결 영역 수를 따로 기록. 유의 영역은 25px 이상이면서 전체 면적의 1% 이상.
- 관측 외곽의 convex hull 및 실제 외곽 호를 추출. 가림 경계와 화면 경계 근처의 점을 제외하고 타원 피팅, 각도 구간 지지율과 면적 검증. 충분한 가림 근거가 있는 내부 결손을 채운다. 지원되는 hull 및 기존 정상 템플릿도 사용 가능. 화면 밖은 복원하지 않음.
- 같은 종류의 서로 다른 객체를 CCA만으로 합치지 않는다. V2의 IoS/병합은 유지한다. 새 알고리즘은 복원용 형상에만 적용된다.
- 외부 그릇과 내부 그릇의 면적·관측 영역을 고려하여 표시. 관측 픽셀을 복원 픽셀보다 우선해서 그린다. 이것은 물리적 stack state 판정이 아니다.
- 복원 화면과 대응 ID map을 RGB stamp로 같이 발행. 기존 stable_scene 및 실제 depth stamp를 사용한다. 측정 가능 ID는 기존 stable map에 이미 있던 같은 ID만 허용한다. 복원/불확실/숨김/시각화에서 제거된 객체 영역은 65535로 차단하여 클릭 및 테이블 평면 계산 대상에서 제외한다.
- `~`는 전체 형상에 추정이 포함됨을 의미한다. 화면이 완전히 연결되어 보이더라도 실제 숟가락 아래 그릇 깊이를 측정한 것은 아니다.

## 확인

```bash
ros2 topic info /assist/perception/rim_click_image -v
ros2 topic echo /assist/perception/scene_json --field data --once
ros2 topic echo /assist/perception/stable_scene_json --field data --once
python3 -m unittest discover -s tests -p test_rim_reconstruction.py -v
```

`raw_mask_components`: YOLO 원본, `objects[].measured_components`: overlap separation 이후 측정용 마스크, `rim_reconstruction`: 표시용 복원 결과. stable_scene의 `stable_mask_components`는 temporal voting 이후 실제 ID map. `significant_components: 2`, `completed_components: 1`이면 표시용 연결 복원 성공. `method`: RIM_ELLIPSE / SUPPORTED_HULL / TEMPLATE / LEGACY_* / VISIBLE / HOLD. `rim_preview_ok: false`는 화면 복원 실패로 기존 측정 화면을 대체 발행한 경우.

## 검증 범위와 한계

원본 ZIP + V1/V2 패치 + V3의 로컬 테스트 93개 통과(신규 14개 포함), Python 문법 검사. 합성 분리 마스크와 잘린 타원, nested mask, 실제/추정 ID 분리 테스트. ROS 2/RealSense/GPU 실환경 실행 및 실제 RGB-D 데이터 재추론은 수행하지 않았으며 실제 FPS, 복원률, 3D 오차, 팀 서비스 통합 여부는 미검증. 신뢰할 외곽 호가 부족하면 일부 마스크는 VISIBLE 그대로 표시된다. 10 FPS는 상한이지 보장값이 아니다.
