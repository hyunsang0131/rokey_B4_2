"""작업 3g 최종 평가. 검증으로 고정한 B·A 정책을 새 최종 시드로 평가한다(수정된 플래너).
G1: 일반 장면 3g RL vs s82, G2: 예외 장면 RL vs 같은 변형의 규칙, G3: 쉴드 위반, G4: 순수 RL 메타데이터.
추가 보고: B vs A 대응 비교(밀기의 순효과), 밀기 횟수."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from assist_arm.execution.planner_policy import NumpyPolicy
from tools.rl.benchmark_3b import episode
from tools.rl import benchmark_3g as B3
from tools.rl.table_env import TableEnv

S82 = str(Path(__file__).resolve().parents[2] / 'policies' / 'task3f_s82.npz')


def job(args):
    name, seeds, policies = args
    pols = {k: NumpyPolicy(v) for k, v in policies.items()}
    envs = {'B': TableEnv(scenario=name, feature_version=5, variant='B'),
            'A': TableEnv(scenario=name, feature_version=5, variant='A'),
            'v4': TableEnv(scenario=name, feature_version=4)}
    rows = []
    for s in seeds:
        row = {'seed': s,
               'rule_B': episode(envs['B'], s, 'rule')[0], 'rule_A': episode(envs['A'], s, 'rule')[0],
               'B': episode(envs['B'], s, 'rl', pols['B'].predict)[0],
               'A': episode(envs['A'], s, 'rl', pols['A'].predict)[0]}
        if name in B3.NORMAL:
            row['s82'] = episode(envs['v4'], s, 'rl', pols['s82'].predict)[0]
        rows.append(row)
    return name, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('selection', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=16)
    args = ap.parse_args()
    sel = json.loads(args.selection.read_text())
    pure = {}
    for v in ('B', 'A'):
        meta = json.loads((Path(sel[v]['policy']).parent / 'training.json').read_text())
        pure[v] = (meta['pure_rl'], meta['init'], meta['imitation_episodes']) == (True, 'scratch', 0)
    policies = {'B': sel['B']['policy'], 'A': sel['A']['policy'], 's82': S82}
    tasks = [(n, list(r)[i::8], policies) for n, r in B3.FINAL.items() for i in range(8)]
    res = {n: [] for n in B3.FINAL}
    with ProcessPoolExecutor(args.workers) as pool:
        for name, rows in pool.map(job, tasks):
            res[name] += rows
    for n in res:
        res[n].sort(key=lambda r: r['seed'])
    out = {}
    for v in ('B', 'A'):
        rl = {n: [r[v] for r in res[n]] for n in res}
        s82 = {n: [r['s82'] for r in res[n]] for n in B3.NORMAL}
        rule = {n: [r[f'rule_{v}'] for r in res[n]] for n in res}
        violations = sum(int(r[v].get('shield_violations', 0)) for n in res for r in res[n])
        flags, intervals = B3.checks(rl, s82, rule, v, violations)
        flags['G4_pure'] = pure[v]
        ex_rl = [r for n in B3.EXCEPTIONS for r in rl[n]]
        ex_rule = [r for n in B3.EXCEPTIONS for r in rule[n]]
        out[v] = dict(policy=sel[v]['policy'], checks=flags, intervals=intervals, shield_violations=violations,
                      exceptions=dict(n=len(ex_rl), rl_done=sum(bool(r['completed']) for r in ex_rl),
                                      rule_done=sum(bool(r['completed']) for r in ex_rule),
                                      nudges=sum(int(r.get('nudges', 0)) for r in ex_rl)),
                      normal={n: dict(rl_done=sum(bool(r['completed']) for r in rl[n]),
                                      s82_done=sum(bool(r['completed']) for r in s82[n])) for n in B3.NORMAL})
    ex_b = [r['B'] for n in B3.EXCEPTIONS for r in res[n]]
    ex_a = [r['A'] for n in B3.EXCEPTIONS for r in res[n]]
    out['B_vs_A'] = dict(completion=B3.completion_ci(ex_b, ex_a), actions=B3.action_ci(ex_b, ex_a),
                         b_done=sum(bool(r['completed']) for r in ex_b), a_done=sum(bool(r['completed']) for r in ex_a))
    args.output.write_text(json.dumps(dict(summary=out, rows=res), indent=1) + '\n')
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
