"""Frozen validation, final evaluation seeds, and task 3e criteria."""

import argparse
import json
from pathlib import Path

from tools.rl.benchmark_3b import B_VALIDATION_SEEDS, episode, paired, paired_delta, pareto, summarize
from tools.rl.table_env import SEAT_ANCHORS, TableEnv


VALIDATION = B_VALIDATION_SEEDS | {
    'ood_full': range(77000, 77320), 'ood_inventory': range(78000, 78320), 'ood_small': range(79000, 79320),
}
FINAL = {
    'mixed_partial': range(92000, 93000), 'original': range(93000, 94000),
    'contained': range(94000, 95000), 'ood_full': range(95000, 95300),
    'ood_inventory': range(96000, 96300), 'ood_small': range(97000, 97300),
}
FINAL_DEMO_SEEDS = (98000, 98001, 98002)
VALIDATION_DEMO_SEED = 79991
FINAL_POKE_SEED = 99000
GUARD_SAMPLE = SEAT_ANCHORS[2]


def rollout(seeds, planner, select=None, envs=None):
    if envs is None:
        envs = {name: TableEnv(scenario=name) for name in seeds}
    return {name: paired(envs[name], span, planner, select) for name, span in seeds.items()}


def demo_run(planner, select=None, seed=VALIDATION_DEMO_SEED):
    return episode(TableEnv(scenario='mixed_partial'), seed, planner, select, demo_seat=GUARD_SAMPLE)[0]


def measures(rows):
    return {name: summarize(items) for name, items in rows.items()}


def checks(measured, rule, expose, demo, contained_delta):
    partial, base_partial = measured['mixed_partial'], rule['mixed_partial']
    original, base_original = measured['original'], rule['original']
    contained, base_contained = measured['contained'], rule['contained']
    interval = contained_delta['ci95']
    eps = 1e-12
    flags = {
        '2_demo': bool(demo['completed'] and demo['actions'] == 5
                       and demo['relocates'] == 0 and demo['clear_temp'] == 0),
        '3_partial': partial['relocates'] <= base_partial['relocates'] / 2 + eps
                     and partial['completed'] >= base_partial['completed'] and pareto(partial, expose),
        '4_original': original['completed'] >= base_original['completed']
                      and original['actions'] <= base_original['actions'] + 0.02 + eps,
        '5_contained': contained['completed'] >= base_contained['completed']
                       and contained['actions'] <= base_contained['actions'] + 0.02 + eps
                       and contained['clear_temp'] <= base_contained['clear_temp'] + eps
                       and contained['end_temp'] <= base_contained['end_temp'] + eps
                       and interval is not None and interval[1] <= 0.05 + eps,
        '6_ood': all(measured[name]['completed'] >= rule[name]['completed']
                     and measured[name]['end_temp'] <= rule[name]['end_temp'] + eps
                     for name in ('ood_full', 'ood_inventory', 'ood_small')),
    }
    return {name: bool(value) for name, value in flags.items()}


def validation_score(flags, measured):
    partial = measured['mixed_partial']
    contained = measured['contained']
    return (all(flags.values()), sum(flags.values()), flags['3_partial'], flags['4_original'],
            flags['5_contained'], flags['6_ood'], flags['2_demo'], -contained['clear_temp'],
            -contained['end_temp'], -partial['relocates'], -partial['actions'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rule_rows = rollout(VALIDATION, 'rule')
    expose_rows = rollout(VALIDATION, 'expose_rule')
    rule, expose = measures(rule_rows), measures(expose_rows)
    demos = {p: demo_run(p) for p in ('rule', 'expose_rule')}
    flags = {p: checks(summary, rule, expose['mixed_partial'], demos[p],
                       paired_delta(rows['contained'], rule_rows['contained']))
             for p, summary, rows in (('rule', rule, rule_rows), ('expose_rule', expose, expose_rows))}
    result = dict(rule=rule, expose_rule=expose, demo=demos, checks=flags)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
