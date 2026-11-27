"""Evaluate pointed clearing through the executor with fixed per-case seeds."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from assist_arm.common.datadb import DataDB
from assist_arm.execution.executor import run_plan
from assist_arm.execution.planner_policy import NumpyPolicy
from tools.rl.benchmark_3b import B_POKE_SEED
from tools.rl.expose_rule import expose_rule
from tools.rl.poke_eval_3b import STOCKS


def evaluate(weights):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test'))
    from test_executor import FakeTM, det

    outcomes = {name: [] for name in ('rule', 'expose_rule', 'rl')}
    for seed in range(B_POKE_SEED, B_POKE_SEED + 200):
        rng = np.random.default_rng(seed)
        point = (610.0, float(rng.uniform(-130, 130)))
        dish = str(rng.choice(('rice_bowl', 'soup_bowl', 'plate', 'bowl')))
        contained = seed % 2 == 0
        items = ['spoon', 'fork'] if seed % 4 == 0 else [str(rng.choice(('spoon', 'fork')))]
        dets = [det(1, dish if contained else str(rng.choice(('spoon', 'fork', dish))), point)]
        if contained:
            dets.extend(det(i, item, np.asarray(point) + rng.uniform(-12, 12, 2)) for i, item in enumerate(items, 2))
        group = {d['id'] for d in dets}
        dets.append(det(9, 'plate', (320.0, 410.0)))
        storage = STOCKS[rng.integers(len(STOCKS))]
        for name, callback in (('rule', None), ('expose_rule', expose_rule), ('rl', weights)):
            with TemporaryDirectory(prefix='assist-task3c-point-') as tmp:
                db = DataDB(str(Path(tmp) / 'test.db'), quiet=True)
                for location, stock in storage.items():
                    assert db.inventory_set(location, stock)
                tm = FakeTM(db, dets)
                tm.planner.policy = callback
                status = run_plan(tm, 'clear', seats={}, target_xy=point, max_actions=1)
                row, = db.query('SELECT * FROM episodes')
                audits = dict(rank3_wrong=0, loaded_dish_first=0)
                before = {name: list(stock) for name, stock in storage.items()}
                logs = db.query("SELECT * FROM task_log WHERE skill <> 'pick' ORDER BY id")
                for log in logs:
                    item, dst = log['object_type'], log['dst']
                    candidates = tm.planner.destinations(item, before)
                    ranks = {slot: tm.planner.destination_rank(item, site, top, slot)
                             for slot, site, _, _, top in candidates}
                    audits['rank3_wrong'] += ranks[dst] == 3 and min(ranks.values()) < 3
                    before.setdefault(dst, []).append(item)
                if contained:
                    audits['loaded_dish_first'] = int(any(x['object_type'] == dish for x in logs[:-1]))
                outcomes[name].append(dict(seed=seed, completed=status == 'DONE', actions=row['n_actions'],
                                           relocates=0, planner=row['planner'], contained=contained,
                                           correct_group=tm.dry_removed == group, **audits))
        assert outcomes['rule'][-1] == outcomes['expose_rule'][-1] == outcomes['rl'][-1]
    outcomes['oracle'] = [
        dict(x, actions=(1 + (2 if x['seed'] % 4 == 0 else 1) if x['contained'] else 1))
        for x in outcomes['rule']
    ]
    return outcomes


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('policy', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = evaluate(NumpyPolicy(args.policy))
    args.output.write_text(json.dumps(data, indent=2) + '\n')
    print({p: (sum(x['completed'] for x in rows), sum(x['rank3_wrong'] for x in rows),
               sum(x['loaded_dish_first'] for x in rows)) for p, rows in data.items()})
