# M0609 + RealSense Eye-in-Hand: 일반 체커보드 25 mm 버전

**기존 ChArUco 코드는 삭제하거나 덮어쓰지 않습니다.** 새 촬영기는 `calibration/capture_chessboard.py`, 새 계산기는 `calibration/solve_handeye_chessboard.py`입니다.

## 1. 체커보드 규격 지정 (중요)

- 모든 정사각형 **한 칸의 실제 변 길이**: 기본 `25 mm` (`--square-mm 25`). 인쇄 또는 제작한 보드의 실측 값을 쓰세요.
- `--squares-x`, `--squares-y`는 **검정/흰색 칸의 개수**입니다. 내부 코너 개수가 아닙니다.
- 예: **9칸 × 6칸 체커보드** ⇒ 내부 코너 **8개 × 5개** ⇒ `--squares-x 9 --squares-y 6`.
- 예: **10칸 × 7칸 체커보드** ⇒ 내부 코너 **9개 × 6개** ⇒ `--squares-x 10 --squares-y 7`.
- **본인이 가진 보드의 칸 개수를 직접 세어** 인자를 바꿔야 합니다. 실제 칸 수를 모르기 때문에 프로그램에서 지정하도록 했습니다.
- 일반 체커보드는 ChArUco/ArUco 마커가 필요하지 않습니다. 모든 **내부 코너**가 보여야 저장할 수 있습니다.

### 체커보드 회전 모호성 주의

대칭적인 일반 체커보드는 일부 시점에서 내부 코너 배열을 **180° 반대로 해석**할 수 있습니다. 보드를 고정하고 카메라의 광축 롤을 과하게 바꾸지 말고, 저장하는 각 이미지에서 표시된 코너 연결 방향을 확인하세요. 결과 반복 오차가 크다면 코너 순서 불일치 가능성을 검사해야 합니다. 특히 정사각형 모양의 전체 격자(가로세로 칸 수 동일)는 방향 모호성이 더 커질 수 있으므로 피하는 것이 좋습니다. ChArUco가 아닌 일반 체커보드의 제약입니다.

## 2. 카메라 + 로봇 준비 (Ubuntu 호스트)

```bash
source /opt/ros/jazzy/setup.bash
source ~/doosan_ws/install/setup.bash
export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
```

- RealSense 드라이버가 이미 실행 중이면 중복 실행하지 마세요.
- RealSense가 없을 때만:

```bash
ros2 launch realsense2_camera rs_launch.py \
  enable_color:=true enable_depth:=true align_depth.enable:=true enable_sync:=true
```

- M0609 드라이버는 팀에서 승인한 기존 명령으로 실행하세요. 이 프로그램은 **로봇에 동작 명령을 보내지 않습니다**.
- `ros2 run tf2_tools view_frames`로 실제 BASE 프레임과 카메라 장착 위치에 해당하는 로봇 **Tool/Flange 프레임**을 확인하세요.
- 예: `ros2 run tf2_ros tf2_echo base_link link_6`. 둘 다 **실제로 존재할 때만** 아래 예시를 사용하세요.
- TCP `get_current_posx` 기준 프레임과 URDF의 `link_6`가 다를 수 있으므로 혼동하지 마세요. 캘리브레이션 수집에 사용한 Tool 프레임을 최종 TF 부모로 그대로 사용합니다.

## 3. 수집: 체커보드 촬영 (다른 Ubuntu 터미널)

```bash
source /opt/ros/jazzy/setup.bash
source ~/doosan_ws/install/setup.bash
export ROS_DOMAIN_ID=80
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
cd ~/corecode/yolo_train/cobot2_tableware_vision_v23/handeye_m0609_realsense

python3 calibration/capture_chessboard.py \
  --squares-x 9 \
  --squares-y 6 \
  --square-mm 25 \
  --base-frame base_link \
  --tool-frame link_6 \
  --out calibration/samples_chessboard_25mm
```

**`9`, `6`, `base_link`, `link_6`은 예시**입니다. 실제 보드 칸 수와 실제 TF 프레임으로 교체하세요.

UI에 `DETECTED`가 떠야 합니다. 안전하게 로봇을 **완전 정지**시킨 다음 `s`를 눌러 1개 샘플을 저장합니다. `q` 종료. 20~30개의 다양한 안전한 관측 자세에서 반복하되 보정판은 **절대 움직이지 마세요**. 이동·회전 방향을 다양하게 하되, 보드 전체가 이미지에 들어오도록 합니다.

수집 결과 확인:

```bash
wc -l calibration/samples_chessboard_25mm/samples.jsonl
```

- `Cannot save: robot pose unavailable` → 현재 이미지 **타임스탬프에 맞는** `base_frame → tool_frame` TF가 없는 것. `view_frames`, `/joint_states`, `tf2_echo`, DDS 설정 확인.
- `FULL checkerboard is not detected` → 내부 코너 전체가 보이는지, 칸 수 입력이 맞는지, 흐림/반사/잘림 확인.
- `Reject: reprojection RMS` → 인식 품질이 떨어짐; 보정판 평면도·인쇄 크기·카메라 intrinsic을 확인.
- `Reject: near-duplicate pose` → 이전 샘플과 로봇 자세가 너무 비슷함. 안전한 범위에서 방향을 바꿔 촬영.

팀 TF가 없는 경우 `--pose-file path/to/current_tcp.json` 옵션이 있지만, 해당 JSON을 **매 촬영 직전 실제 최신 BASE→Tool 행렬(m 단위)**로 갱신하는 별도 read-only 로봇 상태 수집기가 필요합니다. 값이 고정된 템플릿 파일로는 Calibration을 할 수 없습니다.

## 4. 계산

```bash
python3 calibration/solve_handeye_chessboard.py \
  --samples calibration/samples_chessboard_25mm \
  --output calibration/handeye_chessboard_25mm_result.json
```

기존 solver와 동일하게 OpenCV `cv2.calibrateHandEye`로 `T_tool_camera_optical`을 계산합니다. 단, 새 solver는 **다른 규격의 체커보드 또는 ChArUco 샘플이 섞이면 중단**합니다. 최소 12개, 권장 20~30개. `holdout_fixed_board_repeatability`는 반복 정밀도를 나타내며 실제 BASE 절대 정확도는 별도로 검증해야 합니다.

## 5. TF 발행

기존 TF 브리지 코드가 `T_tool_camera_optical` 키를 읽을 수 있으므로 결과 파일만 새 파일로 지정하면 됩니다. RealSense 내부 `camera_link → camera_color_optical_frame`은 드라이버가 이미 발행하므로 **`camera_color_optical_frame`에 다른 부모를 추가하지 마세요**. `Tool → camera_link`만 발행해야 합니다.

```bash
ros2 run tf2_ros tf2_echo camera_link camera_color_optical_frame
```

기존에 설치한 `handeye_tf_bridge.py`를 사용하는 경우:

```bash
python3 calibration/handeye_tf_bridge.py \
  --result calibration/handeye_chessboard_25mm_result.json \
  --camera-link camera_link \
  --dry-run
```

Dry run 결과를 확인하고, 검증한 후 `--dry-run`을 제거해 TF를 발행합니다. 이후 `ros2 run tf2_ros tf2_echo base_link camera_color_optical_frame`으로 연결을 확인하고, **서로 다른 로봇 관측 자세에서 같은 고정 기준점의 BASE 좌표**를 재측정해 검증하세요. 실제 파지·로봇 이동은 절대 좌표 정확도를 확인한 뒤 진행해야 합니다.

## 기타

- 원래 `capture_handeye.py`는 ChArUco 전용이므로 일반 체커보드에 사용하지 마세요.
- 기존 ChArUco `calibration/samples`와 새 `calibration/samples_chessboard_25mm`는 절대로 섞지 마세요.
- `cv2.findChessboardCornersSB`를 우선 사용하고 미지원/실패 시 전통적인 `findChessboardCorners + cornerSubPix`로 대체합니다. 일반 보드 검출은 `cv2.aruco`가 필요하지 않습니다.
- 사용자 지정 `--square-mm` 단위는 **mm**, 기록 파일에 쓰는 3D 좌표 단위는 **m**입니다.
