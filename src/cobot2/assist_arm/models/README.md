# 손동작 최종 모델 (v3, 2026-11-28, 호연)

| 파일 | 내용 |
|---|---|
| `gesture_static_rs.joblib` | 프레임 판단 모델 (sklearn MLP, 특징 v3 = RealSense 깊이 3D). 멈춘 동작 0.5초 확정 |
| `gesture_seq_rs.onnx` + `gesture_seq_rs_labels.json` | 움직임 모델 (TCN 5종 × 2시드 앙상블, 30프레임). 교차검증 macro-F1 0.994 |
| `bench_report_v3.json` | Colab 비교 학습 점수표 (동작별 F1, 혼동행렬, 36개 설정 순위) |

손동작 구성(9개)은 `assist_arm/common/features.py` 상단 표.

## 설치 (gesture_node 기본 경로)

```bash
mkdir -p ~/data/assist_arm/models
cp ~/cobot2_ws/src/cobot2/assist_arm/models/gesture_* ~/data/assist_arm/models/
```
MediaPipe 손 모델 `hand_landmarker.task` 도 `~/data/assist_arm/models/` 에 필요 (구글 배포본, 저장소에 안 넣음).
