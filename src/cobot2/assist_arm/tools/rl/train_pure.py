"""Train MaskablePPO from a fresh model with rollout observations and rewards."""

import argparse
import json
import math
from pathlib import Path
from time import monotonic

import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from assist_arm.execution.planner_features import (TASK3B_FEATURE_VERSION, TASK3C_FEATURE_VERSION, TASK3E_FEATURE_VERSION,
                                                   TASK3G_FEATURE_VERSION)
from tools.rl.benchmark_3b import (
    B_EVAL_SEEDS, B_POKE_SEED, B_VALIDATION_SEEDS, EVAL_SEEDS, VALIDATION_SEEDS, paired, paired_delta, pareto, summarize,
)
from tools.rl.model import CandidatePolicy, export
from tools.rl import benchmark_3e, benchmark_3f, benchmark_3g
from tools.rl.table_env import MIXED_PARTIAL_SHARE, TASK3C_PROPORTIONS, TASK3F_PROPORTIONS, TASK3G_PROPORTIONS, TableEnv

PRIOR = 0.12


class Validation(BaseCallback):
    """Use separate fixed evaluation seeds to select each run's checkpoint."""

    def __init__(self, output, every, metadata, validation_seeds, layout=None, time_limit=None):
        super().__init__()
        self.output = output
        self.every = every
        self.metadata = metadata
        self.started = monotonic()
        self.time_limit = time_limit
        self.validation_seeds = validation_seeds
        variant = metadata.get('variant')
        self.envs = {name: TableEnv(layout=layout, scenario=name, feature_version=metadata['feature_version'],
                                    variant=variant)
                     for name in validation_seeds}
        if metadata['stage'] == 'g':
            from assist_arm.execution.planner_policy import NumpyPolicy
            s82 = NumpyPolicy(Path(__file__).resolve().parents[2] / 'policies' / 'task3f_s82.npz')
            self.s82_rows = {n: paired(TableEnv(scenario=n, feature_version=s82.version), validation_seeds[n], 'rl',
                                       s82.predict) for n in benchmark_3g.NORMAL}
        self.baseline_episodes = {name: paired(env, validation_seeds[name], 'rule')
                                  for name, env in self.envs.items()}
        self.baseline = {name: summarize(rows) for name, rows in self.baseline_episodes.items()}
        self.expose = (summarize(paired(self.envs['mixed_partial'], validation_seeds['mixed_partial'], 'expose_rule'))
                       if 'contained' in self.envs else None)
        self.best = None
        self.selected = None
        self.records = []
        print('validation rule', json.dumps(self.baseline), flush=True)

    def _on_step(self):
        return self.time_limit is None or monotonic() - self.started < self.time_limit

    def _on_rollout_start(self):
        if self.num_timesteps and self.num_timesteps % self.every == 0:
            self.checkpoint()

    def _on_training_end(self):
        self.checkpoint()

    def checkpoint(self):
        def select(obs, mask):
            return int(self.model.predict(obs, action_masks=mask, deterministic=True)[0])

        episodes = {name: paired(env, self.validation_seeds[name], 'rl', select)
                    for name, env in self.envs.items()}
        rows = {name: summarize(items) for name, items in episodes.items()}
        if 'original' in rows:
            mixed, original = rows['mixed_partial'], rows['original']
            base = self.baseline['original']
            ok = original['completed'] >= base['completed'] and original['actions'] <= base['actions'] + 0.02
            score = (ok, mixed['completed'], -mixed['relocates'], -mixed['actions'],
                     original['completed'], -original['actions'])
        if self.metadata['stage'] == 'g':
            violations = sum(int(r.get('shield_violations', 0)) for items in episodes.values() for r in items)
            flags, intervals = benchmark_3g.checks(episodes, self.s82_rows, self.baseline_episodes,
                                                   self.metadata['variant'], violations)
            score = benchmark_3g.validation_score(flags, episodes, self.baseline_episodes)
            nudges = sum(int(r.get('nudges', 0)) for n in benchmark_3g.EXCEPTIONS for r in episodes[n])
            rows.update(checks=flags, intervals=intervals, shield_violations=violations, nudges=nudges)
        elif self.metadata['stage'] == 'f':
            demo = benchmark_3f.demo_run('rl', select)
            flags, intervals = benchmark_3f.checks(episodes, self.baseline_episodes, rows, self.baseline,
                                                   self.expose, demo)
            score = benchmark_3f.validation_score(flags, rows)
            rows.update(demo=demo, checks=flags, intervals=intervals)
        elif self.metadata['stage'] == 'e':
            delta = paired_delta(episodes['contained'], self.baseline_episodes['contained'])
            demo = benchmark_3e.demo_run('rl', select)
            flags = benchmark_3e.checks(rows, self.baseline, self.expose, demo, delta)
            score = benchmark_3e.validation_score(flags, rows)
            rows.update(contained_delta=delta, demo=demo, checks=flags)
        elif 'contained' in rows:
            contained = rows['contained']
            delta = paired_delta(episodes['contained'], self.baseline_episodes['contained'])
            contained_ok = bool(contained['completed'] >= self.baseline['contained']['completed']
                                and delta['ci95'][1] < 0.0)
            mixed_ok = (pareto(mixed, self.expose)
                        and mixed['relocates'] <= self.baseline['mixed_partial']['relocates'] / 2)
            score = (all((ok, mixed_ok, contained_ok)), sum((ok, mixed_ok, contained_ok)), ok,
                     mixed_ok, contained['completed'], -contained['actions'], *score[1:])
            rows['contained_delta'] = delta
        record = dict(steps=self.num_timesteps, elapsed_s=round(monotonic() - self.started, 1),
                      score=list(score), **rows)
        self.records.append(record)
        print(json.dumps(record), flush=True)
        if self.best is None or score > self.best:
            self.best, self.selected = score, record
            self.model.save(self.output / 'policy.zip')
            export(self.model.policy.action_net, self.output / 'policy.npz')
        self.metadata.update(actual_steps=self.num_timesteps, selected=self.selected, validation=self.records,
                             validation_rule=self.baseline)
        write_metadata(self.output, self.metadata)


def write_metadata(output, data):
    temp = output / 'training.tmp'
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(output / 'training.json')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--steps', type=int, default=1_000_000)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--every', type=int, default=32768)
    parser.add_argument('--stage', choices=('a', 'b', 'e', 'f', 'g'), default='a')
    parser.add_argument('--variant', choices=('A', 'B'), default=None)
    parser.add_argument('--clear-temp-cost', type=float, default=0.0)
    args = parser.parse_args()
    stage_b = args.stage == 'b'
    stage_e = args.stage == 'e'
    stage_f = args.stage == 'f'
    stage_g = args.stage == 'g'
    if stage_g != (args.variant is not None):
        parser.error('--variant 는 stage g 에서만, stage g 는 --variant 필수')
    contained_mix = stage_b or stage_e or stage_f or stage_g
    version = {'a': TASK3B_FEATURE_VERSION, 'b': TASK3C_FEATURE_VERSION, 'e': TASK3E_FEATURE_VERSION,
               'f': TASK3E_FEATURE_VERSION, 'g': TASK3G_FEATURE_VERSION}[args.stage]
    validation = (benchmark_3g.VALIDATION if stage_g else benchmark_3f.VALIDATION if stage_f
                  else benchmark_3e.VALIDATION if stage_e else B_VALIDATION_SEEDS if stage_b else VALIDATION_SEEDS)
    evaluation = (benchmark_3g.FINAL if stage_g else benchmark_3f.FINAL if stage_f else benchmark_3e.FINAL if stage_e
                  else B_EVAL_SEEDS if stage_b else EVAL_SEEDS)
    evaluation_ranges = tuple(evaluation.values())
    if stage_b:
        evaluation_ranges += (range(B_POKE_SEED, B_POKE_SEED + 200),)
    if stage_e:
        evaluation_ranges += (range(benchmark_3e.FINAL_POKE_SEED, benchmark_3e.FINAL_POKE_SEED + 200),
                              benchmark_3e.FINAL_DEMO_SEEDS)
    if stage_f:
        evaluation_ranges += (range(benchmark_3f.FINAL_POKE_SEED, benchmark_3f.FINAL_POKE_SEED + 200),
                              benchmark_3f.FINAL_DEMO_SEEDS, (benchmark_3f.VALIDATION_DEMO_SEED,))
    if (any(set(a) & set(b) for a in validation.values() for b in evaluation_ranges)
            or any(args.seed in span for span in (*validation.values(), *evaluation_ranges))):
        parser.error('학습·검증·평가 시드가 겹칩니다')
    if contained_mix and ((args.steps + 1023) // 1024) * 1024 > 1_500_000:
        parser.error('PPO 롤아웃 단위로 반올림한 스텝은 150만 이하여야 합니다')
    if not math.isfinite(args.clear_temp_cost) or args.clear_temp_cost < 0 or (not contained_mix and args.clear_temp_cost):
        parser.error('임시 자리 비용은 담김 장면을 쓰는 단계의 0 이상 유한값이어야 합니다')
    if (stage_e or stage_f or stage_g) and args.clear_temp_cost != 0.35:
        parser.error('작업 3e·3f·3g의 정리 중 임시 칸 비용은 0.35입니다')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    settings = dict(learning_rate=args.learning_rate, n_steps=1024, batch_size=256, n_epochs=5, gamma=0.99,
                    gae_lambda=0.95, ent_coef=0.01, clip_range=0.2)
    metadata = dict(pure_rl=True, init='scratch', imitation_episodes=0, seed=args.seed, requested_steps=args.steps,
                    stage=args.stage, feature_version=version, hyperparameters=settings, prior_strength=PRIOR,
                    variant=args.variant,
                    scene_proportions=TASK3G_PROPORTIONS if stage_g else TASK3F_PROPORTIONS if stage_f else
                    TASK3C_PROPORTIONS if contained_mix else
                    {'mixed_partial': MIXED_PARTIAL_SHARE, 'original': 1 - MIXED_PARTIAL_SHARE},
                    validation_seeds={n: [s.start, s.stop - 1] for n, s in validation.items()},
                    validation_interval=args.every,
                    reward={'action': -1.0, 'distance_m': -1.0, 'relocate': -2.0, 'burial': -1.0,
                            'blocked': -20.0, 'complete': 20.0, 'clear_temp': -args.clear_temp_cost,
                            **({'nudge_extra': -0.2, 'nudge_short': -1.0} if stage_g else {})})
    write_metadata(args.output, metadata)
    env = Monitor(TableEnv(scenario='training_3g' if stage_g else 'training_3f' if stage_f
                           else f'training_3{"c" if contained_mix else "b"}', variant=args.variant,
                           feature_version=version,
                           clear_temp_cost=args.clear_temp_cost))
    model = MaskablePPO(CandidatePolicy, env, seed=args.seed, device='cpu', verbose=0,
                        policy_kwargs=dict(net_arch=dict(pi=[], vf=[64, 64]), prior_strength=PRIOR, ortho_init=False),
                        **settings)
    callback = Validation(args.output, args.every, metadata, validation,
                          time_limit=1080 if stage_e else 5400 if stage_f else 7200 if stage_g else None)
    model.learn(total_timesteps=args.steps, callback=callback)
    print('done', args.seed, round(monotonic() - callback.started, 1), flush=True)


if __name__ == '__main__':
    main()
