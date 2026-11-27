"""Paired scenes and metrics shared by task 3b training and evaluation."""

import numpy as np

from assist_arm.execution.table_planner import DONE
from tools.rl.expose_rule import expose_rule
from tools.rl.table_env import TableEnv

PLANNERS = ('rule', 'expose_rule', 'rl', 'oracle')
EVAL_SEEDS = {'mixed_partial': range(28000, 29000), 'original': range(27000, 28000)}
VALIDATION_SEEDS = {'mixed_partial': range(72000, 72320), 'original': range(73000, 73320)}


def episode(env, seed, planner, sel=None, demo_seat=None):
    obs, _ = env.reset(seed=seed, options={'demo_seat': demo_seat})
    trajectory = []
    done = False
    while not done:
        if planner == 'rule' or (planner == 'expose_rule' and env.mode == 'clear'):
            action = env.rule_action
        else:
            if planner == 'expose_rule':
                index = expose_rule(env.policy_obs, env.candidates)
            else:
                index = sel(obs, env.action_masks())
                if not 0 <= index < len(env.candidates) or index >= env.K:
                    index = None
            action = env.rule_action if index is None else env.candidates[index]
        trajectory.append(action)
        obs, _, done, truncated, info = env.step_action(action)
        done = done or truncated
    info['completed'] = all(status == DONE for status in info['status'].values())
    return info, tuple(trajectory)


def paired(env, seeds, planner, sel=None):
    return [episode(env, seed, planner, sel)[0] for seed in seeds]


def summarize(items):
    valid = [row for row in items if row['actions'] is not None]
    completed = sum(row['completed'] for row in items)
    return dict(count=len(items), completed=completed, measured=len(valid),
                actions=float(np.mean([row['actions'] for row in valid])) if valid else None,
                relocates=float(np.mean([row['relocates'] for row in valid])) if valid else None)


def pareto(new, baseline):
    return (new['completed'] >= baseline['completed']
            and new['actions'] <= baseline['actions'] + 1e-12
            and new['relocates'] <= baseline['relocates'] + 1e-12)


def paired_delta(after, before):
    diffs = [a['actions'] - b['actions'] for a, b in zip(after, before)
             if a['actions'] is not None and b['actions'] is not None]
    if not diffs:
        return dict(n=0, mean=None, ci95=None)
    mean = float(np.mean(diffs))
    margin = 1.96 * float(np.std(diffs, ddof=1)) / np.sqrt(len(diffs)) if len(diffs) > 1 else None
    return dict(n=len(diffs), mean=mean, ci95=[mean - margin, mean + margin] if margin is not None else None)


def validation_sets(K, version):
    return {name: TableEnv(K=K, scenario=name, feature_version=version) for name in VALIDATION_SEEDS}
