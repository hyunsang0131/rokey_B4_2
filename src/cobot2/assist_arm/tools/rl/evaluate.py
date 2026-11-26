"""Paired symbolic rule/RL evaluation and Torch → NumPy action parity."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from assist_arm.execution.planner_policy import NumpyPolicy
from assist_arm.execution.table_planner import BLOCKED, DONE
from tools.rl.table_env import TableEnv

EVAL_SEED = 27000
EVAL_COUNT = 1000


def run_episodes(env, seeds, select):
    results = []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        done = False
        while not done:
            action = select(obs, env.action_masks())
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        results.append(info)
    return results


def summarize(results):
    episodes = len(results)
    outcomes = Counter(tuple(row['status'].get(k) for k in ('clear', 'set_table')) for row in results)
    totals = {key: sum(row[key] for row in results) for key in
              ('actions', 'relocates', 'distance_mm', 'buried_depth', 'policy_calls',
               'truncated_states', 'dropped_candidates')}
    return dict(
        completed=outcomes[DONE, DONE], blocked=sum(n for statuses, n in outcomes.items() if BLOCKED in statuses),
        episodes=episodes, actions=totals['actions'] / episodes, relocates=totals['relocates'] / episodes,
        distance_mm=totals['distance_mm'] / episodes, buried_depth=totals['buried_depth'] / episodes,
        policy_calls=totals['policy_calls'], truncated_states=totals['truncated_states'],
        dropped_candidates=totals['dropped_candidates'],
    )


def meets_target(rule, rl):
    return rl['completed'] >= rule['completed'] and (
        rl['actions'] < rule['actions'] or rl['relocates'] < rule['relocates'])


def write_report(docs, rule, rl, parity, seed, params, common):
    docs.mkdir(parents=True, exist_ok=True)
    (docs / 'rl').mkdir(exist_ok=True)
    data = dict(seed=seed, rule=rule, rl=rl, action_parity=parity, both_completed=common, training=params)
    (docs / 'rl' / 'evaluation.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    n = rule['episodes']
    passed = '통과' if meets_target(rule, rl) else '미통과'
    rows = [
        ('전체 완료', f"{rule['completed']}/{n} ({rule['completed'] / n:.1%})",
         f"{rl['completed']}/{n} ({rl['completed'] / n:.1%})"),
        ('BLOCKED', f"{rule['blocked']}/{n} ({rule['blocked'] / n:.1%})",
         f"{rl['blocked']}/{n} ({rl['blocked'] / n:.1%})"),
    ]
    metrics = (('actions', '동작 수'), ('relocates', '세팅 중 임시 이동 수'),
               ('distance_mm', '집기→놓기 거리 (mm)'), ('buried_depth', '정리 직후 필요한 식기의 매몰 깊이 합'))
    rows.extend((label, f'{rule[key]:.3f}', f'{rl[key]:.3f}') for key, label in metrics)
    rows.extend((label, str(rule[key]), str(rl[key])) for key, label in (
        ('policy_calls', '후보가 생성된 상태 수'), ('truncated_states', '32개 초과 후보가 나온 상태 수'),
        ('dropped_candidates', '32개 이후 잘라낸 후보 수')))
    table = ''.join(f'| {label} | {a} | {b} |\n' for label, a, b in rows)
    report = f"""# 식탁 정리·세팅 RL 정책 평가 (2026-11-27)

**L3 {passed}.** 같은 초기 상태 {n:,}개에서 두 플래너를 비교했다. 평가 시드는 {seed}부터 {seed + n - 1}까지다.

| 항목 | 규칙 | MaskablePPO |
|---|---:|---:|
{table}
동작·거리·임시 이동·매몰 깊이는 전체 에피소드당 평균이다. 전체 완료는 정리와 세팅이 모두 DONE인 경우다.
규칙 열의 후보 초과 건수는 같은 후보 인코딩을 적용했을 때의 집계다.
매몰 깊이는 정리 직후 필요한 식기 위에 놓인 다른 종류의 개수를 합산한 값이다. 임시 이동은 세팅에서 실제로 실행한 `relocate` 횟수다.

두 방식이 모두 완료한 {common['episodes']:,}개에서는 동작이 규칙 평균 {common['rule_actions']:.3f}회, RL 평균 {common['rl_actions']:.3f}회였다.

L4에서 RL 경로의 서로 다른 에피소드에서 정책 선택 상태 하나씩을 골라 비교했다.
Torch와 NumPy의 마스크 적용 후 결정적 동작이 {parity[0]:,}/{parity[1]:,}개 일치했다.

학습 인자·시드와 원본 집계는 [evaluation.json](rl/evaluation.json)에 있다.
[비교 그래프](rl/comparison.png)는 같은 집계에서 생성했다. 모든 수치는 기호 시뮬레이션에 한한다.
"""
    (docs / 'RL_RESULTS_2026-11-27.md').write_text(report)


def plot_results(docs, rule, rl):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    korean = any(font.name == 'Noto Sans CJK KR' for font in font_manager.fontManager.ttflist)
    if korean:
        plt.rcParams['font.family'] = 'Noto Sans CJK KR'
    series = ('규칙', 'MaskablePPO') if korean else ('Rule', 'MaskablePPO')

    fig, axes = plt.subplots(2, 3, figsize=(10, 5.5), layout='constrained')
    for ax, (key, label, english) in zip(axes.flat, (
        ('completed', '전체 완료 (%)', 'Completed (%)'), ('blocked', 'BLOCKED (%)', 'Blocked (%)'),
        ('actions', '에피소드당 동작 수', 'Actions / episode'),
        ('relocates', '에피소드당 임시 이동 수', 'Relocations / episode'),
        ('distance_mm', '집기→놓기 거리 (mm)', 'Pick-to-place distance (mm)'),
        ('buried_depth', '정리 직후 매몰 깊이 합', 'Burial depth after clearing'),
    )):
        divisor = rule['episodes'] / 100 if key in ('completed', 'blocked') else 1
        values = [rule[key] / divisor, rl[key] / divisor]
        bars = ax.bar(series, values, color=['#527184', '#187d69'], width=0.6)
        ax.bar_label(bars, labels=[f'{value:.2f}' for value in values], padding=3, fontsize=9)
        ax.set_ylim(0, max(values + [0.02]) * 1.2)
        ax.set_title(label if korean else english, fontsize=11)
        ax.spines[['top', 'right']].set_visible(False)
    n = rule['episodes']
    fig.suptitle(f'동일 초기 상태 {n:,}개 기호 시뮬레이션' if korean else f'Symbolic evaluation of {n:,} paired scenes',
                 fontsize=15)
    fig.savefig(docs / 'rl' / 'comparison.png', dpi=180)
    plt.close(fig)


def main():
    import torch
    from sb3_contrib import MaskablePPO

    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--seed', type=int, default=EVAL_SEED)
    parser.add_argument('--count', type=int, default=EVAL_COUNT)
    parser.add_argument('--docs', type=Path, default=Path(__file__).resolve().parents[5] / 'docs')
    args = parser.parse_args()
    if args.count < 1:
        parser.error('--count는 1 이상이어야 합니다')
    torch.set_num_threads(1)
    model = MaskablePPO.load(args.run / 'policy.zip', device='cpu')
    numpy_policy = NumpyPolicy(args.run / 'policy.npz')
    params = json.loads((args.run / 'training.json').read_text())
    env = TableEnv(K=numpy_policy.K)
    seeds = range(args.seed, args.seed + args.count)
    rule_results = run_episodes(env, seeds, lambda obs, mask: 0)
    rule = summarize(rule_results)
    matched = 0
    rl_results = []
    for index, seed in enumerate(seeds):
        obs, _ = env.reset(seed=seed)
        # Vary the matched step across episodes, including clear and set states.
        parity_step = index % (len(env.detections) + 4)
        did_match = False
        done = False
        step = 0
        while not done:
            mask = env.action_masks()
            selected = numpy_policy.predict(obs, mask)
            next_obs, _, terminated, truncated, info = env.step(selected)
            done = terminated or truncated
            if not did_match and (step == parity_step or done):
                torch_action, _ = model.predict(obs, action_masks=mask, deterministic=True)
                matched += int(torch_action == selected)
                did_match = True
            obs = next_obs
            step += 1
        rl_results.append(info)
    rl = summarize(rl_results)
    common_done = [(a['actions'], b['actions']) for a, b in zip(rule_results, rl_results)
                   if all(row['status'] == {'clear': DONE, 'set_table': DONE} for row in (a, b))]
    common = dict(episodes=len(common_done), rule_actions=0.0, rl_actions=0.0)
    if common_done:
        common['rule_actions'], common['rl_actions'] = map(float, np.mean(common_done, axis=0))
    write_report(args.docs, rule, rl, (matched, args.count), args.seed, params, common)
    plot_results(args.docs, rule, rl)
    print(json.dumps(dict(rule=rule, rl=rl, l3=meets_target(rule, rl), parity=[matched, args.count]), indent=2))


if __name__ == '__main__':
    main()
