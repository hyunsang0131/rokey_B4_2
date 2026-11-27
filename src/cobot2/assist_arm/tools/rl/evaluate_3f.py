"""Task 3f evaluation (evaluate_3e 기반). 검증 기록만으로 후보를 고정한 뒤 최종 시드를 평가한다.
기준은 benchmark_3f 에 학습 전 고정된 C1~C6."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import yaml

from assist_arm.execution.planner_features import TASK3E_FEATURE_VERSION
from assist_arm.execution.planner_policy import NumpyPolicy
from assist_arm.execution.table_planner import TablePlanner
from tools.rl.benchmark_3b import MOVE_METRICS
from tools.rl.benchmark_3f import FINAL, FINAL_DEMO_SEEDS, FINAL_POKE_SEED, checks
from tools.rl.eval_pure import evaluate_scene, summarize_set, verify_metadata
from tools.rl.evaluate_3b import stats
from tools.rl.expose_rule import expose_rule
from tools.rl.table_env import LAYOUT_PATH, SEAT_ANCHORS, TableEnv, temp_slot_gap

SEEDS = (81, 82, 83)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def freeze_selection(directories, output):
    records = {}
    for directory in directories:
        metadata = verify_metadata(directory)
        seed = metadata['seed']
        if seed in records or seed not in SEEDS or metadata['feature_version'] != TASK3E_FEATURE_VERSION:
            raise ValueError(f'작업 3f 경로 또는 시드가 맞지 않습니다: {directory}')
        if metadata['stage'] != 'f' or metadata['reward']['clear_temp'] != -0.35:
            raise ValueError(f'정리 중 임시 칸 비용이 맞지 않습니다: {directory}')
        record = metadata['selected']
        records[seed] = dict(directory=str(directory.resolve()), run_elapsed_s=metadata['validation'][-1]['elapsed_s'],
                             actual_steps=metadata['actual_steps'], **record)
    if tuple(sorted(records)) != SEEDS:
        raise ValueError('세 학습 시드의 완료 기록이 필요합니다')
    candidate = max(records, key=lambda seed: (tuple(records[seed]['score']), -seed))
    qualified = all(records[candidate]['checks'].values())
    selection = dict(candidate=candidate, qualified=qualified,
                     policy=str(Path(records[candidate]['directory']) / 'policy.npz'), records=records)
    write_json(output, selection)
    print(json.dumps({'candidate': candidate, 'qualified': qualified}, ensure_ascii=False))


def pointed_evaluation(policy):
    from assist_arm.common.datadb import DataDB
    from assist_arm.execution.executor import run_plan
    from tools.rl.poke_eval_3b import STOCKS

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test'))
    from test_executor import FakeTM, det

    layout = yaml.safe_load(LAYOUT_PATH.read_text())
    output = {name: [] for name in ('rule', 'expose_rule', 'rl', 'oracle')}
    for seed in range(FINAL_POKE_SEED, FINAL_POKE_SEED + 200):
        rng = np.random.default_rng(seed)
        point = (610.0, float(rng.uniform(-130, 130)))
        dish = str(rng.choice(('rice_bowl', 'soup_bowl', 'plate', 'bowl')))
        contained = seed % 2 == 0
        items = ['spoon', 'fork'] if seed % 4 == 0 else [str(rng.choice(('spoon', 'fork')))]
        dets = [det(1, dish if contained else str(rng.choice(('spoon', 'fork', dish))), point)]
        if contained:
            dets.extend(det(i, item, np.asarray(point) + rng.uniform(-12, 12, 2)) for i, item in enumerate(items, 2))
        targets = {d['id'] for d in dets}
        dets.append(det(9, 'plate', (320.0, 410.0)))
        initial = STOCKS[rng.integers(len(STOCKS))]
        for label, callback in (('rule', None), ('expose_rule', expose_rule), ('rl', policy)):
            with TemporaryDirectory(prefix='assist-task3f-poke-') as tmp:
                db = DataDB(str(Path(tmp) / 'test.db'), quiet=True)
                tm = FakeTM(db, dets)
                tm.layout = layout
                tm.planner = TablePlanner(layout, layout['planner_workspace'], policy=callback)
                for loc in tm.planner.fixed_utensil_slots:
                    assert db.inventory_set(loc, [])
                for loc, stock in initial.items():
                    assert db.inventory_set(loc, stock[:tm.planner.location(loc).get('max', 1)])
                before = db.inventory(with_confirmed_empty=tm.planner.fixed_utensil_slots)
                status = run_plan(tm, 'clear', seats={}, target_xy=point, max_actions=1)
                episode, = db.query('SELECT * FROM episodes')
                moves = db.query("SELECT object_type, dst FROM task_log WHERE skill <> 'pick' AND success=1 ORDER BY id")
                wrong_rank = 0
                for move in moves:
                    item, destination = move['object_type'], move['dst']
                    ranks = {slot: tm.planner.destination_rank(item, site, top, slot)
                             for slot, site, _, _, top in tm.planner.destinations(item, before)}
                    wrong_rank += int(ranks[destination] == 3 and min(ranks.values()) < 3)
                    before.setdefault(destination, []).append(item)
                output[label].append(dict(seed=seed, completed=status == 'DONE',
                                          planner=episode['planner'], actions=episode['n_actions'],
                                          relocates=0, clear_temp=sum(m['dst'].startswith('temp_') for m in moves),
                                          end_temp=sum(m['dst'].startswith('temp_') for m in moves),
                                          correct_group=tm.dry_removed == targets,
                                          rank3_wrong=wrong_rank,
                                          loaded_dish_first=int(contained and any(m['object_type'] == dish for m in moves[:-1]))))
        if not output['rule'][-1] == output['expose_rule'][-1] == output['rl'][-1]:
            raise RuntimeError(f'콕 정리가 규칙 경로에서 달라졌습니다: {seed}')
        rule_row = output['rule'][-1]
        oracle = dict(rule_row)
        if not rule_row['completed'] or not rule_row['correct_group']:
            oracle.update(completed=False, actions=None, relocates=None, clear_temp=None, end_temp=None)
        else:
            oracle['actions'] = len(targets)
        output['oracle'].append(oracle)
    return output


def shared_optimum_summary(records):
    shared = [record for record in records if all(row['completed'] for row in record['rows'].values())]
    return stats({label: [r['rows'][label] for r in shared] for label in records[0]['rows']})


def evaluate_demo(job):
    _, seed, seat, _ = job
    env = TableEnv(scenario='mixed_partial')
    for _, item, point in env.planner.table_slots({1: {'xy': seat}}):
        for slot, cfg in env.planner.storage['temp_slots'].items():
            gap = temp_slot_gap(env.layout, item, point, cfg)
            if gap <= 0:
                labels = ('rule', 'expose_rule', 'rl', 'oracle')
                rows = {name: dict(completed=False, actions=None, relocates=None, clear_temp=None, end_temp=None)
                        for name in labels}
                return dict(seed=seed, position=seat, rows=rows, oracle_timeout=False, paths=None,
                            geometry_infeasible=dict(item=item, center=point, slot=slot, gap_mm=gap))
    return evaluate_scene(job)


def evaluate_final(selection_path, output, workers):
    """장면 평가(가상환경 파이썬)와 콕 정리·집계(ROS 시스템 파이썬)를 나눌 수 있게 장면 결과를 먼저 저장한다."""
    selection = json.loads(selection_path.read_text())
    runs = [('rl', Path(selection['policy']))]
    policy = NumpyPolicy(selection['policy'])
    scenes_path = output.with_name(output.stem + '-scenes.json')
    if scenes_path.exists():
        results = json.loads(scenes_path.read_text())
        demo = results['demo']
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [('mixed_partial', seed, xy, runs) for seed, xy in zip(FINAL_DEMO_SEEDS, SEAT_ANCHORS)]
            demo = list(pool.map(evaluate_demo, jobs))
            results = {'demo': demo}
            for name, seeds in FINAL.items():
                jobs = ((name, seed, None, runs) for seed in seeds)
                results[name] = list(pool.map(evaluate_scene, jobs, chunksize=4))
                print(name, len(results[name]), flush=True)
        write_json(scenes_path, results)
        print('장면 결과 저장', scenes_path, flush=True)
    if os.environ.get('TASK3F_SCENES_ONLY') == '1':
        return
    poke = pointed_evaluation(policy)
    results['poke'] = [dict(oracle_timeout=False, rows={label: rows[i] for label, rows in poke.items()})
                       for i in range(200)]
    sets = {name: summarize_set(records) for name, records in results.items()}
    for name, records in results.items():
        sets[name]['common_success'] = shared_optimum_summary(records)
    baseline = {name: sets[name]['full']['rule'] for name in FINAL}
    measured = {name: sets[name]['full']['rl'] for name in FINAL}
    episodes = {name: [r['rows']['rl'] for r in results[name]] for name in FINAL}
    rule_episodes = {name: [r['rows']['rule'] for r in results[name]] for name in FINAL}
    flags, intervals = checks(episodes, rule_episodes, measured, baseline,
                              sets['mixed_partial']['full']['expose_rule'], demo[2]['rows']['rl'])
    audit = {name: {key: sum(int(r['rows']['rl'].get(key, 0) or 0) for r in results[name])
                    for key in ('rank3_wrong', 'loaded_dish_first')} for name in FINAL}
    facts = {'pure': True, **flags,
             'poke': len(poke['rl']) == 200 and all(row['completed'] and row['correct_group']
                                                   and row['planner'] == 'rule' for row in poke['rl']),
             'audit_zero': all(v == 0 for a in audit.values() for v in a.values())}
    write_json(output, dict(selection=selection, checks=facts, intervals=intervals, audit=audit, sets=sets,
                            trajectories=demo,
                            final_seeds={n: [span.start, span.stop - 1] for n, span in FINAL.items()},
                            metrics=MOVE_METRICS))
    print(json.dumps(facts, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest='mode', required=True)
    freeze = modes.add_parser('select')
    freeze.add_argument('--output', type=Path, required=True)
    freeze.add_argument('runs', type=Path, nargs='+')
    final = modes.add_parser('final')
    final.add_argument('selection', type=Path)
    final.add_argument('--output', type=Path, required=True)
    final.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    if args.mode == 'select':
        freeze_selection(args.runs, args.output)
    else:
        evaluate_final(args.selection, args.output, args.workers)


if __name__ == '__main__':
    main()
