"""Task 3b official paired benchmark, evaluated only after policy selection."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

from assist_arm.execution.planner_policy import NumpyPolicy
from tools.rl.benchmark_3b import EVAL_SEEDS, PLANNERS, episode, paired_delta, pareto, summarize
from tools.rl.oracle import solve
from tools.rl.table_env import SEAT_ANCHORS, TableEnv

DEMO_SEEDS = (281, 282, 283)


def _trajectory(path):
    return [[a.item, a.src, a.dst, a.kind] for a in path] if path is not None else None


def _evaluate_scene(args):
    name, seed, demo_seat, policy_path = args
    policy = _load_policy(policy_path)
    env = TableEnv(K=policy.K, scenario=name, feature_version=policy.version)
    outcomes, paths = {}, {}
    for planner in PLANNERS[:-1]:
        outcomes[planner], paths[planner] = episode(env, seed, planner, policy.predict, demo_seat)
    incumbent = min((paths[p] for p in paths if outcomes[p]['completed']), key=len, default=None)
    env.reset(seed=seed, options={'demo_seat': demo_seat})
    path = solve(env, incumbent)
    if incumbent is not None and (path is None or len(path) > len(incumbent)):
        raise RuntimeError(f'known completion excluded from oracle: {name}, seed={seed}')
    outcomes['oracle'] = dict(completed=path is not None, actions=len(path) if path is not None else None,
                              relocates=sum(a.kind == 'relocate' for a in path) if path is not None else None)
    paths['oracle'] = path
    if demo_seat is not None:
        return outcomes, {k: _trajectory(v) for k, v in paths.items()}
    return outcomes, None


def _load_policy(path):
    # A worker handles many scenes for the same immutable export.
    if _load_policy.path != path:
        _load_policy.policy = NumpyPolicy(path)
        _load_policy.path = path
    return _load_policy.policy


_load_policy.path = None


def stats(rows):
    oracle = rows['oracle']
    out = {}
    for prefix, result in rows.items():
        n = summarize(result)
        gaps = [p['actions'] - opt['actions'] for p, opt in zip(result, oracle)
                if p['completed'] and opt['completed']]
        n['gap_mean'] = sum(gaps) / len(gaps) if gaps else None
        n['optimal_count'] = gaps.count(0)
        n['oracle_completed'] = sum(item['completed'] for item in oracle)
        out[prefix] = n
    return out


def checks(summary, demo, poke):
    mixed = summary['mixed_partial']
    existing = summary['original']
    target = demo[2]['rl']
    return [
        target['completed'] and target['actions'] == 5 and target['relocates'] == 0,
        mixed['rl']['relocates'] <= mixed['rule']['relocates'] / 2 and
        mixed['rl']['completed'] >= mixed['rule']['completed'],
        pareto(mixed['rl'], mixed['expose_rule']),
        existing['rl']['actions'] <= existing['rule']['actions'] + 0.02 + 1e-12 and
        existing['rl']['completed'] >= existing['rule']['completed'],
        not any(row['better_rank3'] for row in poke['rl']),
    ]


def _mark(success):
    return '통과' if success else '미통과'


def _number(value):
    return f'{value:.3f}' if value is not None else '—'


def write_report(docs, data):
    names = {'demo': '시연 3좌표', 'mixed_partial': '부분 세팅', 'original': '기존 분포', 'poke': '콕 정리'}
    out = [
        '# 작업 3b 섞인 더미 부분 세팅 RL (2026-11-28)', '',
        '기호 환경에서 규칙·드러내기 규칙·RL을 동일 초기 상태로 비교했다. '
        '전수 탐색은 규칙의 전체 후보를 대상으로 최소 동작 수를 계산했다.', '',
        '| 성공 기준 | 결과 |', '|---|---|',
    ]
    labels = ('시연 (340, 80)에서 5동작·임시 이동 0',
              '부분 세팅에서 규칙 대비 임시 이동 50% 이하·완료율 동등 이상',
              '부분 세팅에서 드러내기 규칙 대비 완료율·동작·임시 이동 동등 이상',
              '기존 분포에서 규칙 대비 평균 동작 +0.02 이내·완료율 동등 이상',
              '콕 정리에서 우선 후보가 있는 순위 3 선택 0')
    out.extend(f'| {label} | {_mark(value)} |' for label, value in zip(labels, data['checks']))
    out += ['', '| 평가 세트 | 플래너 | 완료 | 평균 동작 | 평균 임시 이동 | 최적과 평균 차이 | 최적 도달 |',
            '|---|---|---:|---:|---:|---:|---:|']
    for name, planners in data['summary'].items():
        for planner, row in planners.items():
            n = row['oracle_completed']
            percent = f"{row['optimal_count'] / n:.1%}" if n else '—'
            out.append(f"| {names[name]} | {planner} | {row['completed']}/{row['count']} | "
                       f"{_number(row['actions'])} | {_number(row['relocates'])} | "
                       f"{_number(row['gap_mean'])} | {row['optimal_count']}/{n} ({percent}) |")
    out += ['', '정책의 동작·임시 이동 평균에는 중단 전 실행한 동작도 포함한다. '
            '전수 탐색의 평균은 완수 가능 장면으로 한정한다. 최적과의 평균 차이는 양쪽이 완료한 장면 기준이다. '
            '최적 도달률의 분모는 전수 탐색으로 완료 가능한 장면 수다.', '',
            '| 평가 세트 | RL − 규칙 동작 차 [95% 구간] | RL − 드러내기 규칙 동작 차 [95% 구간] |',
            '|---|---:|---:|']
    for name, row in data['paired_delta'].items():
        parts = []
        for baseline in ('rule', 'expose_rule'):
            entry = row[baseline]
            ci = entry['ci95']
            parts.append('—' if ci is None else f"{entry['mean']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
        out.append(f'| {names[name]} | {parts[0]} | {parts[1]} |')
    out += ['', '구간은 에피소드별 대응 차이의 평균과 정규 근사를 사용했다. '
            '3개 고정 시연 좌표의 구간은 이 좌표들에 대한 기술 통계다.',
            '', '## 시연 동작열', '']
    for sample in data['demo']:
        xy = tuple(sample['seat'])
        out.append(f'### 자리 {xy}')
        out.append('')
        for planner, path in sample['paths'].items():
            description = ' → '.join(f'{item} {src}→{dst}' + (' (임시)' if kind == 'relocate' else '')
                                      for item, src, dst, kind in path) if path else '완료 경로 없음'
            out.append(f'- {planner} · {description}')
        out.append('')
    out += ['## 콕 정리', '',
            f"시드 5로 200개 무작위 장면을 실행했다. RL 설정에서 DB의 planner는 모두 rule이었다. "
            f"순위 3 선택은 {data['poke']['rl']['rank3']}건, 더 나은 후보가 있는데 순위 3을 고른 경우는 "
            f"{data['poke']['rl']['avoidable']}건이었다.", '',
            '## 범위', '',
            f"부분 세팅 시드는 28000~28999, 기존 분포는 27000~27999다. 시연 시드는 {list(DEMO_SEEDS)}다. "
            f"정책 선택에는 학습과 별도 검증 시드만 사용했다. 평가 정책은 `{data['policy']}`이다.",
            '최적화와 비교 기준은 기호 환경의 동작 수다. 거리·시간 최적화와 실물의 배치·실패 상황 전체는 평가 범위 밖이다.',
            '', '[비교 그래프](rl/task3b-comparison.png)', '']
    (docs / 'RL_RESULTS_2026-11-28.md').write_text('\n'.join(out))


def plot(docs, data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    folder = docs / 'rl'
    folder.mkdir(parents=True, exist_ok=True)
    korean = any(font.name == 'Noto Sans CJK KR' for font in font_manager.fontManager.ttflist)
    if korean:
        plt.rcParams['font.family'] = 'Noto Sans CJK KR'
    labels = ('규칙', '드러내기 규칙', 'RL', '최적') if korean else ('Rule', 'Expose', 'RL', 'Oracle')
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), layout='constrained')
    specs = (('demo', 'actions', '시연 (340, 80) 동작 수', 'Demo actions at (340, 80)'),
             ('mixed_partial', 'relocates', '부분 세팅의 평균 임시 이동 수', 'Mixed partial relocations per episode'),
             ('original', 'actions', '기존 분포의 평균 동작 수', 'Original distribution actions per episode'))
    for ax, (name, key, title, english) in zip(axes, specs):
        values = [data['demo'][2]['outcomes'][p][key] if name == 'demo' else data['summary'][name][p][key]
                  for p in PLANNERS]
        bars = ax.bar(labels, values,
                      color=('#697887', '#6c7aa9', '#187d69', '#b1844c'))
        ax.bar_label(bars, labels=[f'{v:.3f}'.rstrip('0').rstrip('.') for v in values], padding=3)
        ax.set_ylim(0, max(values) * 1.2 if max(values) else 1)
        ax.set_title(title if korean else english, fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)
    n = data['summary']['original']['oracle']['completed']
    all_n = data['summary']['original']['oracle']['count']
    fig.supxlabel(f'기존 분포에서 최적은 완료 가능한 {n:,}개, 나머지는 전체 {all_n:,}개 기준'
                  if korean else f'Original distribution · Oracle uses {n:,} solvable scenes, others use all {all_n:,}',
                  fontsize=9)
    fig.savefig(folder / 'task3b-comparison.png', dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('poke', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--docs', type=Path, default=Path(__file__).resolve().parents[5] / 'docs')
    args = parser.parse_args()
    path = args.run / 'policy.npz'
    demo = []
    sets = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        todo = [('mixed_partial', seed, xy, path) for seed, xy in zip(DEMO_SEEDS, SEAT_ANCHORS)]
        for (_, seed, xy, _), (rows, paths) in zip(todo, pool.map(_evaluate_scene, todo)):
            demo.append(dict(seed=seed, seat=xy, outcomes=rows, paths=paths))
        sets['demo'] = {p: [sample['outcomes'][p] for sample in demo] for p in PLANNERS}
        for name, seeds in EVAL_SEEDS.items():
            pending = {pool.submit(_evaluate_scene, (name, seed, None, path)): seed for seed in seeds}
            records = {}
            for job in as_completed(pending):
                seed = pending.pop(job)
                row, _ = job.result()
                records[seed] = row
                if len(records) % 100 == 0:
                    print(name, len(records), flush=True)
                if 0 < len(pending) <= 3:
                    print(name, 'pending seeds:', sorted(pending.values()), flush=True)
            sets[name] = {p: [records[seed][p] for seed in seeds] for p in PLANNERS}
    sets['poke'] = json.loads(args.poke.read_text())
    summary = {name: stats(rows) for name, rows in sets.items()}
    data = dict(policy=str(path), summary=summary, demo=demo, training=json.loads((args.run / 'training.json').read_text()),
                checks=checks(summary, [s['outcomes'] for s in demo], sets['poke']),
                paired_delta={name: {p: paired_delta(rows['rl'], rows[p]) for p in ('rule', 'expose_rule')}
                              for name, rows in sets.items()},
                poke={p: dict(rank3=sum(row['rank'] == 3 for row in rows),
                              avoidable=sum(row['better_rank3'] for row in rows))
                      for p, rows in sets['poke'].items()})
    (args.run / 'evaluation.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    write_report(args.docs, data)
    plot(args.docs, data)
    print(json.dumps(dict(checks=data['checks'], summary=summary), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
