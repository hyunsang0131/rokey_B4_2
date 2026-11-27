"""Paired fixed-seed evaluation of separately trained PPO policies."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import signal

import numpy as np

from assist_arm.execution.planner_policy import NumpyPolicy
from tools.rl.benchmark_3b import EVAL_SEEDS, episode, pareto, summarize
from tools.rl.evaluate_3b import DEMO_SEEDS, _trajectory, stats
from tools.rl.oracle import solve
from tools.rl.table_env import SEAT_ANCHORS, TableEnv

ORACLE_SECONDS = 10


class OracleTimeout(Exception):
    pass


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
    env = TableEnv(scenario=name, feature_version=policy(runs[0][1]).version)
    for label, path in (('rule', None), ('expose_rule', None), *runs):
        select = policy(path).predict if path is not None else None
        rows[label], paths[label] = episode(env, seed, 'rl' if path is not None else label, select, demo)
    incumbent = min((path for label, path in paths.items() if rows[label]['completed']), key=len, default=None)
    env.reset(seed=seed, options={'demo_seat': demo})
    shortest, timeout = solve_bounded(env, incumbent)
    if not timeout and incumbent is not None and (shortest is None or len(shortest) > len(incumbent)):
        raise RuntimeError(f'oracle excluded known completion: {name} {seed}')
    rows['oracle'] = dict(completed=shortest is not None, actions=None if shortest is None else len(shortest),
                          relocates=None if shortest is None else sum(a.kind == 'relocate' for a in shortest))
    paths['oracle'] = shortest
    return dict(seed=seed, position=demo, rows=rows, oracle_timeout=timeout,
                paths={label: _trajectory(path) for label, path in paths.items()} if demo is not None else None)


def mean_ci(values):
    if not values:
        return dict(n=0, mean=None, ci95=None)
    mean = float(np.mean(values))
    margin = 1.96 * float(np.std(values, ddof=1)) / np.sqrt(len(values)) if len(values) > 1 else None
    return dict(n=len(values), mean=mean, ci95=None if margin is None else [mean - margin, mean + margin])


def summarize_set(records):
    labels = tuple(records[0]['rows'])
    paired = [r for r in records if not r['oracle_timeout']]
    trimmed = {p: [s['rows'][p] for s in paired] for p in labels}
    raw = {p: [s['rows'][p] for s in records] for p in labels if p != 'oracle'}
    comparative = stats(trimmed) if paired else {}
    for p, outcomes in trimmed.items():
        for metric in ('actions', 'relocates'):
            comparative[p][metric + '_interval'] = mean_ci(
                [x[metric] for x in outcomes if x[metric] is not None])
            comparative[p][metric + '_delta'] = mean_ci(
                [x[metric] - y[metric] for x, y in zip(outcomes, trimmed['rule'])
                 if x[metric] is not None and y[metric] is not None])
    return dict(oracle_timeout=len(records) - len(paired), comparative=comparative,
                full={p: summarize(outcomes) for p, outcomes in raw.items()})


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
        poke=not any(x['better_rank3'] for x in pointed),
    )


def verify_metadata(directory):
    metadata = json.loads((directory / 'training.json').read_text())
    if (metadata['pure_rl'], metadata['init'], metadata['imitation_episodes']) != (True, 'scratch', 0):
        raise ValueError(f'not a pure run: {directory}')
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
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
        for name, seeds in EVAL_SEEDS.items():
            records = []
            for record in pool.map(evaluate_scene, ((name, seed, None, runs) for seed in seeds), chunksize=4):
                records.append(record)
                if len(records) % 250 == 0:
                    print(name, len(records), flush=True)
            results[name] = records
    sets = {n: summarize_set(records) for n, records in results.items()}
    checks = {label: checks_a(label, sets, demo, poke[label]) for label, _ in runs}
    passing = [label for label, flags in checks.items() if all(flags.values())]
    selected = max(passing, key=lambda label: metadata[label]['selected']['score']) if passing else None
    output = dict(sets=sets, demo=demo, checks=checks, selected=selected, metadata=metadata,
                  runs={label: str(path.parent) for label, path in runs})
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(dict(checks=checks, selected=selected), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
