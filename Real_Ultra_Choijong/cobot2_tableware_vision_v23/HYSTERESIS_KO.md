# Merged V2 — Occlusion-aware temporal preview (debug only)

기존 노드와 모델을 덮어쓰지 않는 추가 패치. `tableware_occlusion_merge_patch.zip`이 설치된 기존 프로젝트를 기준으로 한다. 기존 `ros_debug/occlusion_merge.py`, `ros_debug/temporal_filter.py`, `ros_debug/tableware_surface_click.py`, `surface_geometry.py`가 필요하다. 기존 ROS 2 Jazzy 환경과 `runs/merged_v2/weights/best.pt`를 사용한다.

## 실행 (Host에서 unzip, Docker에서 추론)

```bash
cd ~/corecode/yolo_train/cobot2_tableware_vision_v23
unzip ~/Downloads/tableware_hysteresis_patch.zip
```

기존 추론 노드를 종료한다. `ros2 topic info /assist/perception/stable_debug_image -v`에서 Publisher가 0인 것을 확인하고 아래 노드 하나만 실행한다. 카메라가 이미 동작 중이면 재실행하지 않는다.

```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
cd /yolo_train/cobot2_tableware_vision_v23
MODEL="$PWD/runs/merged_v2/weights/best.pt"
python3 ros_debug/tableware_seg_depth_hysteresis.py \
  --mode infer --ros-args \
  -p "model:=$MODEL" \
  -p rgb_topic:=/camera/camera/color/image_raw \
  -p depth_topic:=/camera/camera/aligned_depth_to_color/image_raw \
  -p camera_info_topic:=/camera/camera/color/camera_info \
  -p device:=cuda:0 -p conf:=0.25 -p imgsz:=640 \
  -p max_fps:=10.0 -p tracker_backend:=none \
  -p stationary_mode:=assume \
  -p temporal_window:=5 -p temporal_min_hits:=3 \
  -p occlusion_merge_enable:=true \
  -p display_hold_sec:=0.45 -p show_unconfirmed:=true
```

`assume`는 로봇/카메라가 물리적으로 정지한 디버깅 전용 설정이다. 실제 통합 시 `require_topic`과 신뢰할 수 있는 정지 신호 및 빈손 상태 확인이 필요하다. 로봇 이동 및 그리퍼 명령을 호출하지 않는다.

다른 Docker 터미널에서 동일 ROS 환경을 설정하고 `python3 ros_debug/tableware_surface_click.py` 실행. Publisher count=1 확인. Host의 rqt_image_view에서도 기존 debug_image, stable_debug_image 토픽 확인 가능.

## 표시 및 데이터
- 색상 채움: 현재 검출과 안정화 조건을 통과한 마스크. 현재 관측과 마스크 투표 교집합만 클릭 가능. 디버그 좌표이지 집기 명령이 아니다.
- HOLD - NO XYZ: 이전 안정화 마스크의 외곽 표시만. 기본 0.45초(최대 1초로 제한), 현재 Depth가 이전 표면과 일부 일치해야 유지한다. 새로 드러난 배경, 위치 변화, 동일 클래스의 모호한 재검출, 카메라 비정지, 시간 역행/큰 간격에서는 폐기. 완전히 가려지거나 이전 안정화 이력이 없으면 유지할 수 없다.
- UNCONFIRMED: 현재 검출됐으나 안정화 실패한 물체 외곽. 실제 클릭/좌표 제공 대상이 아니다.
- OCC-MERGED?: 기존 조각 병합. 노란 해칭은 추정 영역.
- OVERLAP?: 서로 다른 그릇/접시/수저의 겹침에서 국소 Depth로 분리 지지가 있는 경우. 겹친 픽셀은 확실한 전방 표면에만 일부 할당하며 모호한 픽셀은 제외한다. 동일 클래스 겹침 및 근거 부족은 보류한다. 추정된 관계는 uncertain=True로 표시한다.
- HOLD/미확정/소유권이 불명확한 픽셀은 MONO16 ID 65535로 예약하여 클릭 및 빈 테이블 평면 추정에서 제외. 기존 stable_scene_json.objects에는 HOLD 객체를 추가하지 않는다. display_hold_ids는 시각화 상태만 제공한다.
- 클래스별 색상 고정. 동일 클래스 및 35mm 깊이 차이 이내로 연관 후보를 제한(둘 다 유효한 깊이가 있을 때). ID 완전 유지 보장 없음. 기존 5프레임 이력과 3회 최소 검출 유지. 현재 Depth가 유효하지 않으면 과거 이력으로 XYZ 발행하지 않는다.
- `/assist/get_3d_position`, all2/shelf2 변경 없음. 모든 결과는 기존과 같이 디버깅용이며 실물 집기 후보로 검증되지 않았다.

## 비교/검증
`-p display_hold_sec:=0.0`으로 이전 마스크 표시 비활성화, `-p show_unconfirmed:=false`로 미확정 외곽 표시 비활성화. `-p occlusion_merge_enable:=false`는 이전 조각 병합만 끄며 새 겹침/추적 처리는 유지한다. 완전한 기존 버전 비교는 새 노드를 종료한 후 기존 `tableware_seg_depth_occlusion.py`를 실행한다.

```bash
python3 -m unittest discover -s tests -v
```

제작 환경에서 원래 테스트 22개 및 신규 13개, 총 35개 통과. 신규 Python 파일 문법 검사 통과. 실제 ROS/RealSense/GPU 환경 실행 및 첨부 영상의 재추론은 하지 못했다(영상에 RGB-D 원시 데이터 없음). 깊이 임계값은 초기 실험값이다. 실제 로봇 안전 검증을 대체하지 않는다.
