"""작업 3f 고정 판정 기준과 검증·최종 시드. 학습 전에 고정(2026-11-28, Claude) — 결과를 보고 바꾸지 않는다.

기준 (RL 과 규칙을 같은 시드로 대응 비교):
  C1 완료 비열등: demo_inventory·original·contained·ood_*에서 완료(0/1) 대응 차이 RL−규칙의 95% 구간 하한 ≥ −0.01
  C2 동작 비열등: demo_inventory·original·contained 에서 둘 다 완료한 장면의 동작 수 대응 차이 95% 구간 상한 ≤ +0.05
  C3 부분 세팅: relocates ≤ 규칙의 50%, 완료 ≥ 규칙, expose_rule 대비 파레토(완료·동작·relocates 모두 나쁘지 않음)
  C4 담김: clear_temp·end_temp 평균 ≤ 규칙
  C5 시연 (340, 80): 완료, 5동작, relocates 0, clear_temp 0
  C6 OOD: end_temp 평균 ≤ 규칙
  (콕 정리 200/200 rule·순위 3 오선택 0·담긴 그릇 먼저 집기 0·하한 가드 0 은 최종 평가·통합에서 확인)
"""

import numpy as np

from tools.rl.benchmark_3b import episode, pareto
from tools.rl.table_env import SEAT_ANCHORS, TableEnv

VALIDATION = {
    'demo_inventory': range(61000, 61640), 'mixed_partial': range(62000, 62320), 'original': range(63000, 63320),
    'contained': range(64000, 64320), 'ood_full': range(65000, 65320), 'ood_inventory': range(66000, 66320),
    'ood_small': range(67000, 67320),
}
FINAL = {
    'demo_inventory': range(101000, 103000), 'mixed_partial': range(104000, 105000),
    'original': range(105000, 106000), 'contained': range(106000, 107000), 'ood_full': range(107000, 107300),
    'ood_inventory': range(108000, 108300), 'ood_small': range(109000, 109300),
}
FINAL_DEMO_SEEDS = (109900, 109901, 109902)
VALIDATION_DEMO_SEED = 69991
FINAL_POKE_SEED = 110000
DEMO_SEAT = SEAT_ANCHORS[2]
COMPLETION_MARGIN = -0.01
ACTION_MARGIN = 0.05
COMPLETION_SETS = ('demo_inventory', 'original', 'contained', 'ood_full', 'ood_inventory', 'ood_small')
ACTION_SETS = ('demo_inventory', 'original', 'contained')


def demo_run(planner, select=None, seed=VALIDATION_DEMO_SEED):
    return episode(TableEnv(scenario='mixed_partial'), seed, planner, select, demo_seat=DEMO_SEAT)[0]


def _ci(diffs):
    if len(diffs) < 2:
        return None
    mean = float(np.mean(diffs))
    margin = 1.96 * float(np.std(diffs, ddof=1)) / np.sqrt(len(diffs))
    return [mean - margin, mean + margin]


def completion_ci(after, before):
    """완료(0/1) 대응 차이 RL−규칙. 차이가 전부 0이면 [0, 0]."""
    diffs = [float(bool(a['completed'])) - float(bool(b['completed'])) for a, b in zip(after, before)]
    return [0.0, 0.0] if not any(diffs) else _ci(diffs)


def action_ci(after, before):
    diffs = [a['actions'] - b['actions'] for a, b in zip(after, before)
             if a['completed'] and b['completed'] and a['actions'] is not None and b['actions'] is not None]
    return [0.0, 0.0] if diffs and not any(diffs) else _ci(diffs)


def checks(episodes, rule_episodes, measured, rule, expose, demo):
    eps = 1e-12
    completion = {name: completion_ci(episodes[name], rule_episodes[name]) for name in COMPLETION_SETS}
    actions = {name: action_ci(episodes[name], rule_episodes[name]) for name in ACTION_SETS}
    partial, base_partial = measured['mixed_partial'], rule['mixed_partial']
    contained, base_contained = measured['contained'], rule['contained']
    flags = {
        'C1_completion': all(ci is not None and ci[0] >= COMPLETION_MARGIN - eps for ci in completion.values()),
        'C2_actions': all(ci is not None and ci[1] <= ACTION_MARGIN + eps for ci in actions.values()),
        'C3_partial': (partial['relocates'] <= base_partial['relocates'] / 2 + eps
                       and partial['completed'] >= base_partial['completed'] and pareto(partial, expose)),
        'C4_contained': (contained['clear_temp'] <= base_contained['clear_temp'] + eps
                         and contained['end_temp'] <= base_contained['end_temp'] + eps),
        'C5_demo': bool(demo['completed'] and demo['actions'] == 5
                        and demo['relocates'] == 0 and demo['clear_temp'] == 0),
        'C6_ood': all(measured[name]['end_temp'] <= rule[name]['end_temp'] + eps
                      for name in ('ood_full', 'ood_inventory', 'ood_small')),
    }
    return {name: bool(value) for name, value in flags.items()}, dict(completion=completion, actions=actions)


def validation_score(flags, measured):
    demo, partial = measured['demo_inventory'], measured['mixed_partial']
    return (all(flags.values()), sum(flags.values()), flags['C1_completion'], flags['C2_actions'],
            flags['C3_partial'], demo['completed'], -(demo['actions'] or 0.0),
            -(partial['relocates'] or 0.0), -(partial['actions'] or 0.0))
