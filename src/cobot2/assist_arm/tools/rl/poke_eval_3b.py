"""Run the 200 pointed-cleaning fixtures through Executor and an isolated SQLite DB."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from assist_arm.common.datadb import DataDB
from assist_arm.execution.executor import run_plan
from assist_arm.execution.planner_policy import NumpyPolicy
from tools.rl.expose_rule import expose_rule

POSITIONS = ((605, -175), (615, 225), (340, 80), (520, -40), (700, 60), (450, 250))
CLASSES = ('rice_bowl', 'soup_bowl', 'bowl', 'plate', 'cup', 'spoon', 'fork')
STOCKS = ({}, {'stack_A': ['soup_bowl'] * 2}, {'stack_B': ['rice_bowl'] * 4},
          {'stack_A': ['soup_bowl', 'rice_bowl'], 'temp_1': ['cup']},
          {'stack_C': ['plate'] * 4, 'temp_1': ['cup'], 'temp_2': ['plate']})


def evaluate(policy):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test'))
    from test_executor import FakeTM, det

    rng = np.random.default_rng(5)
    rows = {name: [] for name in ('rule', 'expose_rule', 'rl')}
    for _ in range(200):
        size = rng.integers(1, 5)
        indices = rng.choice(len(POSITIONS), size, replace=False)
        dets = [det(i + 1, str(rng.choice(CLASSES)), list(POSITIONS[j])) for i, j in enumerate(indices)]
        stock = STOCKS[rng.integers(len(STOCKS))]
        target = dets[rng.integers(size)]
        point = np.add(target['xyz'][:2], 30)
        can_reach = min(dets, key=lambda d: np.linalg.norm(np.asarray(d['xyz'][:2]) - point))
        for name, callback in (('rule', None), ('expose_rule', expose_rule), ('rl', policy)):
            with TemporaryDirectory(prefix='assist-task3b-poke-') as directory:
                db = DataDB(str(Path(directory) / 'test.db'), quiet=True)
                for slot, items in stock.items():
                    assert db.inventory_set(slot, list(items))
                tm = FakeTM(db, dets)
                tm.planner.policy = callback
                status = run_plan(tm, 'clear', seats={}, target_xy=point, max_actions=1)
                ep, = db.query('SELECT * FROM episodes')
                assert ep['planner'] == 'rule'
                assert not tm.dry_removed or tm.dry_removed == {can_reach['id']}
                rank = None
                better_rank3 = False
                for log in db.query("SELECT * FROM task_log WHERE skill <> 'pick'"):
                    item = log['object_type']
                    destinations = tm.planner.destinations(item, stock)
                    ranks = {slot: tm.planner.destination_rank(item, site, top, slot)
                             for slot, site, _, _, top in destinations}
                    rank = ranks[log['dst']]
                    better_rank3 = rank == 3 and min(ranks.values()) < 3
                rows[name].append(dict(completed=status == 'DONE', actions=ep['n_actions'], relocates=0,
                                       rank=rank, better_rank3=better_rank3))
        assert rows['rule'][-1] == rows['expose_rule'][-1] == rows['rl'][-1]
    # A successful pointed episode is a single move, hence already optimal.
    rows['oracle'] = [dict(row, actions=row['actions'] if row['completed'] else None) for row in rows['rule']]
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('policy', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = evaluate(NumpyPolicy(args.policy))
    args.output.write_text(json.dumps(data, indent=2) + '\n')
    for name, rows in data.items():
        print(name, dict(Counter(x['rank'] for x in rows)), 'avoidable rank 3:', sum(x['better_rank3'] for x in rows))
