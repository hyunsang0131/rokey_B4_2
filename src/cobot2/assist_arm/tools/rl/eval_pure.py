"""Paired fixed-seed evaluation of separately trained PPO policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import signal

import numpy as np

from assist_arm.execution.planner_policy import NumpyPolicy
from tools.rl.benchmark_3b import B_EVAL_SEEDS, EVAL_SEEDS, MOVE_METRICS, episode, pareto, summarize
from tools.rl.evaluate_3b import DEMO_SEEDS, _trajectory, stats
from tools.rl.oracle import solve
from tools.rl.table_env import SEAT_ANCHORS, TableEnv

ORACLE_SECONDS = 10


class OracleTimeout(Exception):
    pass


class AuditEnv(TableEnv):
    def reset(self, **kwargs):
        self.safety_audit = dict(rank3_wrong=0, loaded_dish_first=0, rule_outside_first=0)
        return super().reset(**kwargs)

    def step_action(self, action):
        if len(self.candidates) > self.K and self.rule_action is not self.candidates[0]:
            self.safety_audit['rule_outside_first'] += 1
        if self.mode == 'clear':
            links = self.planner.containment(self.detections)
            if any(dish is action.det for dish in links.values()):
                self.safety_audit['loaded_dish_first'] += 1
        rank = self.planner.destination_rank(action.item, action.dst_site, action.dst_top_type, action.dst)
        if rank == 3:
            if self.mode == 'clear':
                source = self.planner.destinations(action.item, self.storage)
                ranks = [self.planner.destination_rank(action.item, site, top, slot)
                         for slot, site, _, _, top in source]
            else:
                ranks = [self.planner.destination_rank(a.item, a.dst_site, a.dst_top_type, a.dst)
                         for a in self.candidates if a.item == action.item and a.src == action.src]
            self.safety_audit['rank3_wrong'] += any(r < 3 for r in ranks)
        return super().step_action(action)


def _expired(*_):
    raise OracleTimeout


def solve_bounded(env, incumbent):
    previous = signal.signal(signal.SIGALRM, _expired)
    signal.setitimer(signal.ITIMER_REAL, ORACLE_SECONDS)
    try:
        return solve(env, incumbent), False
    except OracleTimeout:
        return None, True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


@lru_cache(maxsize=16)
def policy(path):
    return NumpyPolicy(path)


def evaluate_scene(task):
    name, seed, demo, runs = task
    rows, paths = {}, {}
    env = AuditEnv(scenario=name, feature_version=policy(runs[0][1]).version)
    for label, path in (('rule', None), ('expose_rule', None), *runs):
        select = policy(path).predict if path is not None else None
        rows[label], paths[label] = episode(env, seed, 'rl' if path is not None else label, select, demo)
        rows[label].update(env.safety_audit)
    incumbent = min((path for label, path in paths.items() if rows[label]['completed']), key=len, default=None)
    env.reset(seed=seed, options={'demo_seat': demo})
    shortest, timeout = solve_bounded(env, incumbent)
    if not timeout and incumbent is not None and (shortest is None or len(shortest) > len(incumbent)):
        raise RuntimeError(f'oracle excluded known completion: {name} {seed}')
    rows['oracle'] = dict(completed=shortest is not None, actions=None if shortest is None else len(shortest),
                          relocates=None if shortest is None else sum(a.kind == 'relocate' for a in shortest))
    if shortest is not None:
        for action in shortest:
            env._apply(action)
    rows['oracle'].update(env.temp_metrics() if shortest is not None else dict(clear_temp=None, end_temp=None))
    paths['oracle'] = shortest
    save_path = demo is not None or name == 'contained_demo'
    sequences = None
    if save_path:
        sequences = {label: _trajectory(path) for label, path in paths.items()}
        if name == 'contained_demo':
            for label, moves in sequences.items():
                for row, action in zip(moves or (), paths[label] or ()):
                    if action.contained_in:
                        row[-1] = f'contained:{action.contained_in}'
    return dict(seed=seed, position=demo, rows=rows, oracle_timeout=timeout,
                paths=sequences)


def mean_ci(values):
    if not values:
        return dict(n=0, mean=None, ci95=None)
    mean = float(np.mean(values))
    margin = float(1.96 * np.std(values, ddof=1) / np.sqrt(len(values))) if len(values) > 1 else None
    return dict(n=len(values), mean=mean, ci95=None if margin is None else [mean - margin, mean + margin])


def summarize_set(records):
    labels = tuple(records[0]['rows'])
    paired = [r for r in records if not r['oracle_timeout']]
    measured = [r for r in paired if r['rows']['oracle']['completed']]
    trimmed = {p: [s['rows'][p] for s in measured] for p in labels}
    raw = {p: [s['rows'][p] for s in records] for p in labels if p != 'oracle'}
    comparative = stats(trimmed)
    for p, outcomes in trimmed.items():
        for metric in MOVE_METRICS:
            comparative[p][metric + '_interval'] = mean_ci(
                [x[metric] for x in outcomes if x[metric] is not None])
            comparative[p][metric + '_delta'] = mean_ci(
                [x[metric] - y[metric] for x, y in zip(outcomes, trimmed['rule'])
                 if x[metric] is not None and y[metric] is not None])
        if p != 'oracle':
            for metric in MOVE_METRICS:
                comparative[p][metric + '_delta_full'] = mean_ci(
                    [x[metric] - y[metric] for x, y in zip(raw[p], raw['rule'])
                     if x[metric] is not None and y[metric] is not None])
    keys = ('rank3_wrong', 'loaded_dish_first', 'rule_outside_first', 'truncated_states', 'dropped_candidates')
    audit = {p: {k: sum(x.get(k, 0) for x in outcomes) for k in keys} for p, outcomes in raw.items()}
    return dict(oracle_timeout=len(records) - len(paired), comparative=comparative,
                full={p: summarize(outcomes) for p, outcomes in raw.items()}, audit=audit)


def checks_a(label, sets, demo, poke):
    mixed = sets['mixed_partial']['full']
    original = sets['original']['full']
    pointed = poke['rl']
    return dict(
        demo=demo[2]['rows'][label]['actions'] == 5 and demo[2]['rows'][label]['relocates'] == 0
             and demo[2]['rows'][label]['completed'],
        mixed_rule=mixed[label]['relocates'] <= mixed['rule']['relocates'] / 2
                   and mixed[label]['completed'] >= mixed['rule']['completed'],
        mixed_expose=pareto(mixed[label], mixed['expose_rule']),
        existing=original[label]['completed'] >= original['rule']['completed']
                 and original[label]['actions'] <= original['rule']['actions'] + 0.02,
        poke=not any(x.get('better_rank3', x.get('rank3_wrong', 0)) for x in pointed),
    )


def verify_metadata(directory):
    metadata = json.loads((directory / 'training.json').read_text())
    if (metadata['pure_rl'], metadata['init'], metadata['imitation_episodes']) != (True, 'scratch', 0):
        raise ValueError(f'not a pure run: {directory}')
    return metadata


def checks_b(label, sets, demo, poke):
    flags = checks_a(label, sets, demo, poke)
    contained = sets['contained']
    interval = contained['comparative'][label]['actions_delta_full']['ci95']
    guarded = contained['audit'][label]['loaded_dish_first'] == 0
    episode_count = contained['full'][label]['completed'] >= contained['full']['rule']['completed']
    ood = {name: row for name, row in sets.items() if name.startswith('ood_')}
    return {
        '1_pure': True,
        '2_demo': all(record['rows'][label]['completed'] and record['rows'][label]['actions'] == 5 for record in demo),
        '3_partial': flags['mixed_rule'] and flags['mixed_expose'],
        '4_original': flags['existing'],
        '5_contained': bool(guarded and episode_count and interval is not None and interval[1] < 0),
        '6_ood': all(row['audit'][label]['rank3_wrong'] == 0 and
                     row['full'][label]['completed'] >= row['full']['rule']['completed'] and
                     row['full'][label]['actions'] <= row['full']['rule']['actions'] + 0.05
                     for row in ood.values()),
        '7_poke': len(poke['rl']) == 200 and all(x['completed'] and x.get('planner') == 'rule' for x in poke['rl']),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--stage', choices=('a', 'b'), default='a')
    args = parser.parse_args()
    metadata, poke = {}, {}
    runs = []
    for directory in args.runs:
        details = verify_metadata(directory)
        label = str(details['seed'])
        if label in metadata:
            parser.error(f'중복 시드: {label}')
        metadata[label] = details
        runs.append((label, directory / 'policy.npz'))
        poke[label] = json.loads((directory / 'poke.json').read_text())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        demo = list(pool.map(evaluate_scene, [('mixed_partial', seed, xy, runs)
                                            for seed, xy in zip(DEMO_SEEDS, SEAT_ANCHORS)]))
        results = {'demo': demo}
        for name, seeds in (B_EVAL_SEEDS if args.stage == 'b' else EVAL_SEEDS).items():
            records = []
            for record in pool.map(evaluate_scene, ((name, seed, None, runs) for seed in seeds), chunksize=4):
                records.append(record)
                if len(records) % 250 == 0:
                    print(name, len(records), flush=True)
            results[name] = records
        contained_demo = (pool.submit(evaluate_scene, ('contained_demo', 89999, None, runs)).result()
                          if args.stage == 'b' else None)
    sets = {n: summarize_set(records) for n, records in results.items()}
    if args.stage == 'b':
        poke_rows = {p: rows for p, rows in poke[runs[0][0]].items() if p != 'rl'}
        poke_rows.update({label: poke[label]['rl'] for label, _ in runs})
        sets['poke'] = summarize_set([dict(oracle_timeout=False, rows={p: rows[i] for p, rows in poke_rows.items()})
                                      for i in range(200)])
    check = checks_b if args.stage == 'b' else checks_a
    checks = {label: check(label, sets, demo, poke[label]) for label, _ in runs}
    passing = [label for label, flags in checks.items() if all(flags.values())]
    candidates = metadata.keys() if args.stage == 'b' else passing
    selected = max(candidates, key=lambda label: metadata[label]['selected']['score']) if candidates else None
    output = dict(sets=sets, demo=demo, checks=checks, selected=selected, metadata=metadata,
                  contained_demo=contained_demo, poke=poke if args.stage == 'b' else None,
                  runs={label: str(path.parent) for label, path in runs})
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(dict(checks=checks, selected=selected), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
