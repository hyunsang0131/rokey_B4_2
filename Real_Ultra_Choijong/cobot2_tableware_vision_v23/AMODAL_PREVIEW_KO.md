# Amodal Preview (merged_v2)

신규 파일만 추가하는 패치. 이전 hysteresis/occlusion 패치와 원본 temporal_filter.py가 이미 설치된 환경을 기준으로 한다. 모델·데이터셋·기존 코드·ROS 서비스는 변경하지 않는다.

`amodal_debug_image`는 **화면 전용 추정 마스크**다. `stable_debug_image`, `stable_scene_json`, `stable_instance_ids`, `stable_depth_image`의 기존 측정 경로는 유지한다. 새 영상에는 클릭/그리퍼 제어를 연결하지 않는다. 새 화면의 모양이 좋아졌다고 XYZ 정확도가 향상되는 것은 아니다.

정지한 카메라에서 먼저 가리지 않은 그릇을 관측시킨다. 클래스별 정상 마스크와 깊이를 최대 30초 기억하고, 현재 보이는 부분과 가림 물체가 지지하면 전체 마스크를 표시한다. 캐시가 없으면 외곽 점의 타원 적합으로 복원한다. 현재 검출이 없으면 이전 정상 관측에서 최대 0.7초 동안, 현재 깊이와 검출된 가림 물체가 뒷받침할 때만 화면에 유지한다. 동종의 분리 조각은 같은 전체 모양으로 설명할 수 있고 병합 후보가 유일할 때만 표시상 병합한다. 가림 물체가 없거나 단서가 부족하면 원래 검출 모양을 표시한다. 같은 클래스의 가림 물체는 병합 근거로 사용하지 않는다. 실제 깊이와 RGB 동기화가 좋지 않거나 가림 물체가 검출되지 않으면 실패할 수 있다.

호스트에서 기존 추론 프로세스 종료:
```bash
docker exec yolo-detection pgrep -af 'tableware_seg_depth'
docker exec yolo-detection pkill -TERM -f '[t]ableware_seg_depth'
```
Docker 내부에서:
```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
cd /yolo_train/cobot2_tableware_vision_v23
MODEL="$PWD/runs/merged_v2/weights/best.pt"
python3 ros_debug/tableware_seg_depth_amodal.py --mode infer --ros-args \
  -p "model:=$MODEL" \
  -p rgb_topic:=/camera/camera/color/image_raw \
  -p depth_topic:=/camera/camera/aligned_depth_to_color/image_raw \
  -p camera_info_topic:=/camera/camera/color/camera_info \
  -p device:=cuda:0 -p conf:=0.25 -p imgsz:=640 -p max_fps:=10.0 \
  -p tracker_backend:=none -p stationary_mode:=assume \
  -p temporal_window:=5 -p temporal_min_hits:=3 -p occlusion_merge_enable:=true
```
`assume`은 로봇 및 카메라가 완전히 정지한 디버그 실험 전용. 실운영은 실제 상태 신호 기반 require_topic. 호스트에서:
```bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
ros2 topic info /assist/perception/stable_debug_image
ros2 topic info /assist/perception/amodal_debug_image
ros2 run rqt_image_view rqt_image_view
```
RQT에서 `/assist/perception/amodal_debug_image` 선택. 각 토픽 publisher count 1 확인. 기존 클릭 측정 화면은 기존 `tableware_surface_click.py`로 실행한다.

테스트: `python3 -m unittest discover -s tests -v`. 합성 로직 45개 통과, 신규 테스트 10개 포함. 실제 ROS/RealSense/GPU 실행 및 원본 RGB-D 재현은 미검증.
