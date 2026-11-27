# 작업 3b 섞인 더미 부분 세팅 RL (2026-11-28)

기호 환경에서 규칙·드러내기 규칙·RL을 동일 초기 상태로 비교했다. 전수 탐색은 규칙의 전체 후보를 대상으로 최소 동작 수를 계산했다.

| 성공 기준 | 결과 |
|---|---|
| 시연 (340, 80)에서 5동작·임시 이동 0 | 통과 |
| 부분 세팅에서 규칙 대비 임시 이동 50% 이하·완료율 동등 이상 | 통과 |
| 부분 세팅에서 드러내기 규칙 대비 완료율·동작·임시 이동 동등 이상 | 통과 |
| 기존 분포에서 규칙 대비 평균 동작 +0.02 이내·완료율 동등 이상 | 통과 |
| 콕 정리에서 우선 후보가 있는 순위 3 선택 0 | 통과 |

| 평가 세트 | 플래너 | 완료 | 평균 동작 | 평균 임시 이동 | 최적과 평균 차이 | 최적 도달 |
|---|---|---:|---:|---:|---:|---:|
| 시연 3좌표 | rule | 3/3 | 5.333 | 0.333 | 0.333 | 2/3 (66.7%) |
| 시연 3좌표 | expose_rule | 3/3 | 5.000 | 0.000 | 0.000 | 3/3 (100.0%) |
| 시연 3좌표 | rl | 3/3 | 5.000 | 0.000 | 0.000 | 3/3 (100.0%) |
| 시연 3좌표 | oracle | 3/3 | 5.000 | 0.000 | 0.000 | 3/3 (100.0%) |
| 부분 세팅 | rule | 1000/1000 | 7.306 | 0.314 | 0.314 | 686/1000 (68.6%) |
| 부분 세팅 | expose_rule | 1000/1000 | 7.111 | 0.119 | 0.119 | 881/1000 (88.1%) |
| 부분 세팅 | rl | 1000/1000 | 7.035 | 0.043 | 0.043 | 957/1000 (95.7%) |
| 부분 세팅 | oracle | 1000/1000 | 6.992 | 0.000 | 0.000 | 1000/1000 (100.0%) |
| 기존 분포 | rule | 931/1000 | 15.621 | 0.198 | 0.050 | 885/935 (94.7%) |
| 기존 분포 | expose_rule | 931/1000 | 15.594 | 0.171 | 0.023 | 911/935 (97.4%) |
| 기존 분포 | rl | 931/1000 | 15.594 | 0.172 | 0.023 | 911/935 (97.4%) |
| 기존 분포 | oracle | 935/1000 | 15.545 | 0.150 | 0.000 | 935/935 (100.0%) |
| 콕 정리 | rule | 200/200 | 1.000 | 0.000 | 0.000 | 200/200 (100.0%) |
| 콕 정리 | expose_rule | 200/200 | 1.000 | 0.000 | 0.000 | 200/200 (100.0%) |
| 콕 정리 | rl | 200/200 | 1.000 | 0.000 | 0.000 | 200/200 (100.0%) |
| 콕 정리 | oracle | 200/200 | 1.000 | 0.000 | 0.000 | 200/200 (100.0%) |

정책의 동작·임시 이동 평균에는 중단 전 실행한 동작도 포함한다. 전수 탐색의 평균은 완수 가능 장면으로 한정한다. 최적과의 평균 차이는 양쪽이 완료한 장면 기준이다. 최적 도달률의 분모는 전수 탐색으로 완료 가능한 장면 수다.

| 평가 세트 | RL − 규칙 동작 차 [95% 구간] | RL − 드러내기 규칙 동작 차 [95% 구간] |
|---|---:|---:|
| 시연 3좌표 | -0.333 [-0.987, +0.320] | +0.000 [+0.000, +0.000] |
| 부분 세팅 | -0.271 [-0.303, -0.239] | -0.076 [-0.099, -0.053] |
| 기존 분포 | -0.027 [-0.042, -0.012] | +0.000 [-0.012, +0.012] |
| 콕 정리 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

구간은 에피소드별 대응 차이의 평균과 정규 근사를 사용했다. 3개 고정 시연 좌표의 구간은 이 좌표들에 대한 기술 통계다.

## 시연 동작열

### 자리 (605.0, -175.0)

- rule · spoon holder_spoon→seat1:spoon → fork holder_fork→seat1:fork → rice_bowl stack_B→seat1:rice_bowl → soup_bowl stack_B→seat1:soup_bowl → plate stack_C→center:plate
- expose_rule · rice_bowl stack_B→seat1:rice_bowl → spoon holder_spoon→seat1:spoon → fork holder_fork→seat1:fork → soup_bowl stack_B→seat1:soup_bowl → plate stack_C→center:plate
- rl · spoon holder_spoon→seat1:spoon → fork holder_fork→seat1:fork → rice_bowl stack_B→seat1:rice_bowl → soup_bowl stack_B→seat1:soup_bowl → plate stack_C→center:plate
- oracle · spoon holder_spoon→seat1:spoon → fork holder_fork→seat1:fork → rice_bowl stack_B→seat1:rice_bowl → soup_bowl stack_B→seat1:soup_bowl → plate stack_C→center:plate

### 자리 (615.0, 225.0)

- rule · spoon holder_spoon→seat1:spoon → fork holder_fork→seat1:fork → rice_bowl stack_B→seat1:rice_bowl → soup_bowl stack_B→seat1:soup_bowl → plate stack_C→center:plate
- expose_rule · rice_bowl stack_B→seat1:rice_bowl → spoon holder_spoon→seat1:spoon → fork holder_fork→seat1:fork → soup_bowl stack_B→seat1:soup_bowl → plate stack_C→center:plate
- rl · spoon holder_spoon→seat1:spoon → fork holder_fork→seat1:fork → rice_bowl stack_B→seat1:rice_bowl → soup_bowl stack_B→seat1:soup_bowl → plate stack_C→center:plate
- oracle · spoon holder_spoon→seat1:spoon → fork holder_fork→seat1:fork → rice_bowl stack_B→seat1:rice_bowl → soup_bowl stack_B→seat1:soup_bowl → plate stack_C→center:plate

### 자리 (340.0, 80.0)

- rule · spoon holder_spoon→seat1:spoon → fork holder_fork→seat1:fork → rice_bowl stack_A→seat1:rice_bowl → rice_bowl stack_A→temp_1 (임시) → soup_bowl stack_A→seat1:soup_bowl → plate stack_C→center:plate
- expose_rule · rice_bowl stack_B→seat1:rice_bowl → spoon holder_spoon→seat1:spoon → fork holder_fork→seat1:fork → soup_bowl stack_B→seat1:soup_bowl → plate stack_C→center:plate
- rl · spoon holder_spoon→seat1:spoon → fork holder_fork→seat1:fork → rice_bowl stack_B→seat1:rice_bowl → soup_bowl stack_B→seat1:soup_bowl → plate stack_C→center:plate
- oracle · rice_bowl stack_B→seat1:rice_bowl → spoon holder_spoon→seat1:spoon → fork holder_fork→seat1:fork → soup_bowl stack_B→seat1:soup_bowl → plate stack_C→center:plate

## 콕 정리

시드 5로 200개 무작위 장면을 실행했다. RL 설정에서 DB의 planner는 모두 rule이었다. 순위 3 선택은 0건, 더 나은 후보가 있는데 순위 3을 고른 경우는 0건이었다.

## 범위

부분 세팅 시드는 28000~28999, 기존 분포는 27000~27999다. 시연 시드는 [281, 282, 283]다. 정책 선택에는 학습과 별도 검증 시드만 사용했다. 평가 정책은 `/home/lhs/data/assist_arm/rl/task3b-run2/policy.npz`이다.
최적화와 비교 기준은 기호 환경의 동작 수다. 거리·시간 최적화와 실물의 배치·실패 상황 전체는 평가 범위 밖이다.

[비교 그래프](rl/task3b-comparison.png)
