# Containment Duplicate Filtering — A/B 자세 대응 패치

기준: JinJJA_Final.zip의 실제 `tableware_seg_depth_amodal.py`.
기존 파일은 덮어쓰지 않으며 최신 패치 두 파일과 신규 테스트만 추가한다.

## 설치 (Host)
```bash
cd ~/corecode/yolo_train/cobot2_tableware_vision_v23
unzip ~/Downloads/tableware_containment_patch.zip
```
Docker bind mount가 기존과 동일해야 한다. RealSense가 실행 중이고 로봇/카메라가 완전히 정지해 있는 디버깅 환경에서 실행한다.

## 기존 추론 노드 종료 (Host)
```bash
docker exec yolo-detection pkill -TERM -f '[t]ableware_seg_depth'
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
ros2 topic info /assist/perception/stable_debug_image
```
Publisher count 0 또는 토픽 없음 확인. 다른 컨테이너/호스트 publisher가 남아 있으면 따로 종료한다. 클릭 뷰어는 유지 가능.

## 실행 (Docker)
```bash
docker exec -it yolo-detection bash
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=80 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
cd /yolo_train/cobot2_tableware_vision_v23
MODEL="$PWD/runs/merged_v2/weights/best.pt"
python3 ros_debug/tableware_seg_depth_containment.py --mode infer --ros-args \
  -p "model:=$MODEL" \
  -p rgb_topic:=/camera/camera/color/image_raw \
  -p depth_topic:=/camera/camera/aligned_depth_to_color/image_raw \
  -p camera_info_topic:=/camera/camera/color/camera_info \
  -p device:=cuda:0 -p conf:=0.25 -p imgsz:=640 -p max_fps:=10.0 \
  -p tracker_backend:=none -p stationary_mode:=assume \
  -p temporal_window:=5 -p temporal_min_hits:=3 \
  -p occlusion_merge_enable:=true -p containment_enable:=true
```
`assume`은 고정된 카메라에서만 사용. 실제 로봇에서는 검증된 정지 신호를 연결하고 `require_topic`을 사용해야 하며, 빈손 관측 규칙을 준수해야 한다. 이 패치는 서비스 서버나 실제 집기 기능을 구현하지 않는다.

## 원리
같은 그릇 클래스만 검사 (rice_bowl, soup_bowl, bowl). 작은 마스크/큰 마스크 면적 ≤ 0.50, bbox IoS ≥ 0.95, mask IoS ≥ 0.90. 큰 마스크의 convex hull과 타원 IoU ≥ 0.82, 작은 마스크의 타원 IoU < 0.88. 수저와 접촉하는 작은 마스크 경계 비율 ≥ 0.12. 큰 그릇 내부에서 수저와 바깥 테두리를 제외하고 작은 마스크 경계 양쪽 깊이 중앙값을 각도 8구간별로 비교한다. 최소 3개 유효 구간과 깊이 연속성이 필요하다. 8mm 이상의 일관된 단차나 16mm 이상의 단일 구간 단차는 보존 근거로 사용한다. 작은 검출 confidence가 부모보다 0.10 초과로 높아도 보존한다. 모든 조건을 만족할 때만 작은 인스턴스를 제거한다. 원래 큰 마스크 자체를 변형하거나 추정 depth를 추가하지 않는다. 정상적인 같은 클래스 포갬을 항상 구분할 수 있다는 보장은 없다. 판단 대상은 JSON에 uncertain/debug_only로 표시한다. 실제 집기 승인에 사용하지 않는다.

## 비교
Host의 rqt_image_view에서 `/assist/perception/containment_raw_image` (원래 YOLO), `/assist/perception/debug_image` (중복 제거와 가림 병합 후), `/assist/perception/amodal_debug_image` (복원 시각화), `/assist/perception/stable_debug_image` (안정화)를 비교한다. 기존 클릭 노드는 변경하지 않는다.

`scene_json` 및 `stable_scene_json`에 containment_active, containment_raw_count, containment_removed_count, containment_audit 추가. audit의 reason과 removed로 보존/제거 확인. stable 화면의 `dup`은 현재 프레임 제거 수이며 누적값이 아니다.

```bash
ros2 topic info /assist/perception/stable_debug_image
ros2 topic echo /assist/perception/scene_json --field data --once
```
동일 명령의 `-p containment_enable:=false`로 A/B 비교 가능 (기존 노드 Ctrl+C 후 재실행).

## 검증
```bash
python3 -m unittest discover -s tests -v
```
단위 테스트 60개 통과 (기존 45개, 신규 15개). Python 문법 검사 통과. 실제 A/B/J RGB-D 원본 및 ROS/GPU 실기 검증 미수행. 초기 임계값은 실측에 맞춰 조정할 것. 실제 같은 클래스 포갬, 분리된 그릇, 숟가락 없음, 국그릇+밥그릇, 깊이 누락, J 자세도 각각 확인해야 한다.
