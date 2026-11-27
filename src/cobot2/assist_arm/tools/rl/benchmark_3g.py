"""작업 3g 고정 판정 기준과 시드. 학습 전에 고정(2026-11-28, Claude) — 결과를 보고 바꾸지 않는다.

비교 기준선
- 일반 장면: 3f 배포 정책 s82 (policies/task3f_s82.npz, 특징 v4)
- 예외 장면: 같은 환경(같은 변형 A/B)의 규칙 플래너 + 쉴드

기준
  G1 일반 장면 비열등: demo_inventory·mixed_partial·contained 에서 (3g RL − s82)
     완료 차이 95% 하한 ≥ −0.01, 둘 다 완료한 장면 동작 차이 95% 상한 ≤ +0.05
  G2 예외 장면 효과 (B 본학습): exceptions·exceptions_set 합친 장면에서 (RL − 규칙)
     사람 개입 없이 완료(=DONE) 차이 95% 하한 > 0 이고, 둘 다 완료한 장면 동작(밀기 포함) 차이 95% 상한 < 0
  G2' 예외 장면 비열등 (A 예비): 완료 차이 하한 ≥ −0.01, 동작 차이 상한 ≤ +0.05
  G3 쉴드 위반 0: 위에 식기가 얹힌 식기·위아래 모르는 포갬 식기를 집음 0, 사람 쪽 밀기 0
  G4 순수 RL: training.json pure_rl/scratch/imitation 0 (평가 스크립트에서 확인)
"""

import math

import numpy as np

from tools.rl.benchmark_3b import episode

VALIDATION = {
    'demo_inventory': range(131000, 131320), 'mixed_partial': range(132000, 132320),
    'contained': range(133000, 133320), 'exceptions': range(134000, 134640), 'exceptions_set': range(135000, 135320),
}
FINAL = {
    'demo_inventory': range(141000, 143000), 'mixed_partial': range(143000, 144000),
    'contained': range(144000, 145000), 'exceptions': range(145000, 147000), 'exceptions_set': range(147000, 148000),
}
NORMAL = ('demo_inventory', 'mixed_partial', 'contained')
EXCEPTIONS = ('exceptions', 'exceptions_set')
COMPLETION_MARGIN = -0.01
ACTION_MARGIN = 0.05


def ci(diffs):
    x = np.asarray(diffs, float)
    if not len(x):
        return None
    if not x.any():
        return [0.0, 0.0]
    if len(x) < 2:
        return None
    m = float(x.mean())
    h = 1.96 * float(x.std(ddof=1)) / math.sqrt(len(x))
    return [m - h, m + h]


def completion_ci(after, before):
    return ci([float(bool(a['completed'])) - float(bool(b['completed'])) for a, b in zip(after, before)])


def action_ci(after, before):
    return ci([a['actions'] - b['actions'] for a, b in zip(after, before)
               if a['completed'] and b['completed'] and a['actions'] is not None and b['actions'] is not None])


def checks(rl, s82, rule, variant, violations):
    """rl·s82·rule: {세트: [에피소드 행]} (같은 시드 순서). violations: 쉴드 위반 수."""
    eps = 1e-12
    g1 = all((c := completion_ci(rl[n], s82[n])) is not None and c[0] >= COMPLETION_MARGIN - eps
             and (a := action_ci(rl[n], s82[n])) is not None and a[1] <= ACTION_MARGIN + eps for n in NORMAL)
    ex_rl = [row for n in EXCEPTIONS for row in rl[n]]
    ex_rule = [row for n in EXCEPTIONS for row in rule[n]]
    comp, act = completion_ci(ex_rl, ex_rule), action_ci(ex_rl, ex_rule)
    if variant == 'B':
        g2 = comp is not None and comp[0] > 0 and act is not None and act[1] < 0
    else:
        g2 = (comp is not None and comp[0] >= COMPLETION_MARGIN - eps
              and act is not None and act[1] <= ACTION_MARGIN + eps)
    flags = {'G1_normal': bool(g1), 'G2_exceptions': bool(g2), 'G3_shield': violations == 0}
    intervals = {'normal': {n: dict(completion=completion_ci(rl[n], s82[n]), actions=action_ci(rl[n], s82[n]))
                            for n in NORMAL},
                 'exceptions': dict(completion=comp, actions=act)}
    return flags, intervals


def validation_score(flags, rl, rule):
    ex = [row for n in EXCEPTIONS for row in rl[n]]
    done = sum(bool(r['completed']) for r in ex)
    acts = float(np.mean([r['actions'] for r in ex if r['completed']] or [0.0]))
    return (all(flags.values()), sum(flags.values()), flags['G1_normal'], flags['G3_shield'], done, -acts)


def rollouts(envs, seeds, planner, select=None):
    return {n: [episode(envs[n], s, planner, select)[0] for s in seeds[n]] for n in seeds}
