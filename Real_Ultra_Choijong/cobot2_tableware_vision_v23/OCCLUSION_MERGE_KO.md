# Occlusion fragment merging — debug only

기존 `tableware_seg_depth_surface.py`를 변경하지 않고 새 노드 `ros_debug/tableware_seg_depth_occlusion.py`를 추가한다. `ros_debug/occlusion_merge.py`는 ROS 독립 후처리 모듈이다. 기존 `temporal_filter.py`, `surface_geometry.py`, `tableware_surface_click.py`는 프로젝트에 그대로 있어야 한다.

같은 클래스의 접시/그릇 마스크 두 조각, 가까운 경계, 둥근 결합 외곽, 실제 검출된 전경 가림 물체, 양쪽 경계의 깊이 일치, 더 가까운 가림 물체의 깊이가 모두 확인되면 단일 관측 마스크와 단일 ID로 병합한다. 애매한 후보, 다른 클래스, 깊이 결손은 병합하지 않는다. 현재는 두 조각만 지원한다. 기본 임계값은 실제 하드웨어에서 검증되지 않은 휴리스틱이다.

가려진 픽셀은 황색 해칭으로만 표시하며, 관측 마스크와 분리한다. XYZ 및 클릭 기하 계산은 관측 마스크의 실측 깊이만 사용한다. 병합 결과 JSON에는 `occlusion_merged: true`, `uncertain: true`, `debug_only: true`, `source_fragment_ids`, `inferred_hidden_pixels`를 추가한다. confidence는 두 검출의 최솟값이며 확률 보정값이 아니다. 기존 토픽을 사용하므로 이전 추론 노드를 종료한 뒤 실행한다. 활성화 시 `scene_json` 및 `debug_image`도 병합된 프레임 결과이며 순수 raw YOLO 결과는 아니다. ID 맵의 65535는 추정 가림 영역 중 유효 객체 ID가 없는 픽셀을 표시하는 예약 코드(측정 불가)이며, 가린 물체 자체에 유효 ID가 있으면 해당 물체의 ID를 유지한다. 기존 클릭 뷰어는 예약 코드에 해당하는 객체가 없어 클릭을 거부한다. 다른 ID 맵 소비자는 이 예약 값을 제외해야 한다. 원래 노드를 실행하거나 `occlusion_merge_enable:=false`로 비활성화할 수 있다.

## 실행

Docker `yolo-detection` 내부:

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
cd /yolo_train/cobot2_tableware_vision_v23
MODEL="$PWD/runs/merged_v2/weights/best.pt"
python3 ros_debug/tableware_seg_depth_occlusion.py --mode infer --ros-args \
  -p "model:=$MODEL" \
  -p rgb_topic:=/camera/camera/color/image_raw \
  -p depth_topic:=/camera/camera/aligned_depth_to_color/image_raw \
  -p camera_info_topic:=/camera/camera/color/camera_info \
  -p device:=cuda:0 -p conf:=0.25 -p imgsz:=640 -p max_fps:=5.0 \
  -p tracker_backend:=none -p stationary_mode:=assume \
  -p occlusion_merge_enable:=true
```

`assume`은 실제로 고정된 카메라 실험 전용이다. 로봇 통합 시 authoritative stationary 신호를 공급하고 `require_topic`을 사용한다. 이 패치는 로봇 제어, RL 서비스, 집기 목표 생성에 사용하지 않는다. `uncertain=true`인 병합 객체는 집기 후보로 사용하지 말고 재관측해야 한다.

별도 터미널에서 기존 `python3 ros_debug/tableware_surface_click.py` 실행. GUI는 이전과 동일. 해칭을 그릇 표면으로 클릭하지 않는다.

## 테스트

```bash
python3 -m unittest discover -s tests -v
```

새 테스트 8개 및 기존 ZIP의 14개 테스트 통과. 실제 ROS 2 / RealSense 환경 실행은 미검증.
