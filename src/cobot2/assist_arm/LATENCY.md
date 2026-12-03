# 손 추적·제스처 지연/떨림 개선 (2026-11-30)

모델(v3, CV macro-F1 0.994)은 그대로. 바뀐 건 파이프라인뿐이고, 모두 `config/assist_arm.yaml` 에서 예전 동작으로 되돌릴 수 있다.

## 측정 결과 (이 노트북, CPU only)

| 단계 | 예전 | 지금 | 비고 |
|---|---|---|---|
| MediaPipe (손 2개, 단독) | 50~60 ms | 같음 | 가장 큰 비용. 손 1개면 27 ms (`num_hands: 1`) |
| MediaPipe (노드 안, 30fps 입력) | 90~160 ms | 70~110 ms | 영상 30fps 를 전부 풀던 것 → 쓰는 프레임만 (`lazy_decode`) |
| 움직임 모델 TCN x5 | 20 ms | 9 ms | onnxruntime 스레드 22 → 2 (`model_threads`) |
| 정지 MLP + 특징 | 1.2 ms | 1.1 ms | |
| 촬영 → 제스처 판단 (끝-끝, 가짜 카메라) | 340~380 ms | 150~190 ms | 같은 부하에서 비교 (다른 작업 DRCF 에뮬레이터가 CPU 4코어 사용 중) |
| rs_hand 처리 fps | 4 | 8 | `pipeline_mode: latest` |
| 검지 끝 떨림 (멈춘 손, 녹화) | 1.6 mm/프레임 (p90 4.3) | 0.5 mm (p90 1.8) | One Euro (`smooth_table`) |

정확도 (녹화 400구간을 이어 붙여 재생, `tools/gesture_decision_sim.py`):
깨끗한 데이터에선 예전/지금 모두 틀린 확정 0. 관절 흔들림 4 mm + 손 놓침 5% 를 넣어도 틀린 확정 3 vs 3, 확정률 0.915 vs 0.925.
모델 입력까지 거르는 것(`smooth_landmarks`)은 틀린 확정이 조금 늘어서 기본 끔.

## 바뀐 것

- **rs_hand** (`perception/rs_hand.py`, `common/rs_camera.py`)
  - `pipeline_mode: latest` — 15Hz 타이머 대신 새 프레임이 오면 전용 스레드가 바로 처리, 밀린 프레임은 버림. 예전 타이머는 Reentrant 그룹이라 tick 이 겹쳐 돌 수 있었음 (timer 모드도 이제 겹치지 않게 막음)
  - `lazy_decode: true` — 영상 메시지를 직렬화된 채 받아 두고 처리할 프레임만 풂
  - `posx_cache_sec: 0.5` — 관찰 중(로봇 정지) 로봇 자세를 재사용, 프레임마다 서비스 왕복 안 함. 관찰 자세에 새로 들어오면 다시 받음
  - `smooth_table: true` — /rs/hand_table 검지 끝·손바닥 One Euro. 120 mm 넘게 튀면(다른 손) 새로 시작
  - `stamp_from_image: true` — /rs/landmarks, /rs/hand_table stamp = 카메라 촬영 시각 (끝-끝 지연 계산용)
  - `/rs/perf` (JSON, 1초): 카메라/처리 fps, 버린 프레임, MediaPipe·깊이 ms, 촬영→발행 ms
- **gesture_node** (`intent/gesture.py`)
  - `seq_hz: 15` — 카메라가 30fps 여도 움직임 모델 입력은 학습 때처럼 15fps. 새 프레임이 안 들어갔으면 모델 다시 안 돌림
  - `confirm_mode: time` — 확정을 초로 (정지 0.45 s, 움직임 0.9 s = 예전 8/15프레임@15fps). 0.3 s 넘게 끊기면 처음부터
  - `stabilize` (기본 **끔**, 정확도·인식 속도 우선) — 켜면 바뀔 때 0.8 / 유지 0.6 히스테리시스 + 최근 3개 다수결. `stop`(엄지 척)은 0.6 만 넘으면 바로 (안전)
  - `model_threads: 2`, `/gesture/perf` (촬영→판단 ms)
- **pose_node**: `observing_rate_hz: 8` — 관찰 자세에선 웹캠(같은 프로세스)을 15 → 8Hz 로 줄여 CPU 를 RealSense 에

## 예전 동작으로 되돌리기

`config/assist_arm.yaml` 에서:
rs_hand_node `pipeline_mode: timer`, `lazy_decode: false`, `posx_cache_sec: 0.0`, `smooth_table: false`, `stamp_from_image: false` /
gesture_node `confirm_mode: frames`, `seq_hz: 0.0`, `stabilize: false`, `model_threads: 0` / pose_node `observing_rate_hz: 15.0`

## 카메라 연결하면 할 것

```bash
# 터미널 1: RealSense (지금 별칭 그대로)
realsense
# 터미널 2: 손 인식 + 제스처
source ~/cobot2_ws/install/setup.bash
ros2 launch assist_arm perception.launch.py        # 또는 평소 쓰는 dry_run
# 터미널 3: 확인 화면 (관찰 신호 같이)
python3 ~/cobot2_ws/src/cobot2/assist_arm/tools/gesture_viewer.py --observe
# 터미널 4: 지연 숫자
python3 ~/cobot2_ws/src/cobot2/assist_arm/tools/perf_watch.py --csv ~/data/assist_arm/bench/live_perf.jsonl
```

perf_watch 의 `g_age`(촬영→판단)가 200 ms 아래면 정상. `proc` 가 `cam` 보다 훨씬 낮은 건 CPU 부족 (프레임을 버리니 지연은 안 쌓임).
비교하려면 위 '되돌리기' 값을 `-p` 로 주고 같은 순서로 한 번 더.

선택 (팀 영향 있어서 기본값 안 바꿈):
- RealSense 해상도 `rgb_camera.color_profile:=848,480,30 depth_module.depth_profile:=848,480,30` — 카메라 노드의 깊이 정렬·전송이 가벼워짐. 화면비 16:9 그대로라 손 관절 차이 0.6 px 뿐. 단 YOLO·얼룩(spill `table_roi` 픽셀 값) 쓰는 팀원과 맞춰야 함
- `rgb_camera.enable_auto_exposure:=false rgb_camera.exposure:=<값>` — 손 흔들 때 번짐↓. 조명에 맞춰 값 찾아야 함
- RealSense temporal filter 는 권장 안 함: 움직이는 손 깊이가 늦게 따라옴 (시간 필터는 One Euro 가 대신)
- `rs_hand_node.num_hands: 1` — MediaPipe 2배 빠름. 대신 처음 잡은 손만 계속 봄 (밥 먹는 손을 잡으면 제스처 손을 놓침)

## 카메라 없이 시험하는 도구

- `tools/latency_bench.py` — 녹화 클립으로 단계별 ms + 떨림
- `tools/gesture_decision_sim.py [--noise_mm 4 --drop 0.05]` — 예전/새 확정 규칙 정확도·확정 시간 비교
- `tools/fake_realsense.py` — mp4 클립을 RealSense 토픽으로 발행 (깊이는 평면), 노드 끝-끝 시험용
- 결과 JSON: `~/data/assist_arm/bench/`

## 2차 (2026-11-30 오후, 실사용 피드백)

- `gesture_viewer.py`: 예전엔 루프 한 번에 메시지 1개만 받고 화면을 그려서, 초당 100개 넘는 메시지(영상 2개·관절·제스처…)가 큐에 밀려 화면이 실제보다 늦게 보였음 → 받기는 별도 스레드, 화면은 최신 영상만 풀어서 그림
- rs_hand `max_rate_hz` 30 → 15 (예전·학습과 같은 속도, CPU 여유), One Euro 약하게 (`min_cutoff` 3.0, `beta` 0.05 → 지연 약 50ms 이내)
- 세 손가락(point3: 중지·약지·새끼) 기준점 = **중지 끝(12)** (rs_hand /rs/hand_table, finger_pointer 웹캠 경로, viewer 표시)
