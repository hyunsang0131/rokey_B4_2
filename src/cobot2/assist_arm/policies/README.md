# 배포 정책

| 파일 | 내용 |
|---|---|
| `task3f_s82.npz` | 작업 3f 선정 정책. 순수 PPO(새 모델, 보상만), 시드 82, 655,360스텝 체크포인트, 특징 버전 4 |
| `task3f_s82.training.json` | 학습 설정·순수 RL 증거·검증 기록 요약 |
| `task3f_s82.npz.sha256` | 무결성 해시 |

- 선정: 검증 시드에서 학습 전 고정 기준 C1~C6 6/6 (`tools/rl/benchmark_3f.py`). 최종 시드 평가도 전부 통과. 근거: `docs/RL_RESULTS_2026-11-28f.md`.
- 학습 배치: `config/table_layout.yaml`의 3f 선반 배치(보관 칸·temp 2칸·수저 6칸). **보관 칸 좌표나 개수를 바꾸면 다시 학습해야 한다.**
- 실행: `task_manager`의 `planner_mode`(rl | expose_rule | rule). 기본 rl은 이 파일을 쓴다. 불러오기에 실패하면 규칙으로 실행하고 경고를 남긴다.
