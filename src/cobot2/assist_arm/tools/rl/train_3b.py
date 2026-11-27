# 모방+PPO(순수 RL 아님)
"""CPU MaskablePPO training for task 3b with validation-only checkpoints."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from torch.nn import functional as F

from assist_arm.execution.planner_features import FEATURE_VERSION, TASK3B_FEATURE_VERSION
from assist_arm.execution.planner_policy import NumpyPolicy
from tools.rl.benchmark_3b import VALIDATION_SEEDS, episode, paired, pareto, summarize, validation_sets
from tools.rl.model import CandidatePolicy, export
from tools.rl.oracle import solve
from tools.rl.table_env import MIXED_PARTIAL_SHARE, TableEnv


class KeepBest(BaseCallback):
    def __init__(self, out, every, version):
        super().__init__()
        self.out = out
        self.every = every
        self.envs = validation_sets(32, version)
        self.baselines = {name: {p: summarize(paired(env, VALIDATION_SEEDS[name], p))
                                 for p in ('rule', 'expose_rule')}
                          for name, env in self.envs.items()}
        self.records = []
        self.best = None
        self.selected = None

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.num_timesteps and self.num_timesteps % self.every == 0:
            self.checkpoint()

    def _on_training_end(self):
        self.checkpoint()

    def checkpoint(self):
        def select(obs, mask):
            return int(self.model.predict(obs, action_masks=mask, deterministic=True)[0])

        results = {name: summarize(paired(env, VALIDATION_SEEDS[name], 'rl', select))
                   for name, env in self.envs.items()}
        mixed, old = results['mixed_partial'], results['original']
        mixed_rule = self.baselines['mixed_partial']['rule']
        old_rule = self.baselines['original']['rule']
        checks = (
            mixed['completed'] >= mixed_rule['completed'] and mixed['relocates'] <= mixed_rule['relocates'] / 2,
            pareto(mixed, self.baselines['mixed_partial']['expose_rule']),
            old['completed'] >= old_rule['completed'] and old['actions'] <= old_rule['actions'] + 0.02,
        )
        record = dict(steps=self.num_timesteps, validation_checks=checks, **results)
        score = (all(checks), sum(checks), checks[2], mixed['completed'], -mixed['relocates'],
                 old['completed'], -old['actions'])
        self.records.append(record)
        print(json.dumps(record), flush=True)
        for name, summary in results.items():
            for key in ('completed', 'actions', 'relocates'):
                self.logger.record(f'validation/{name}/{key}', summary[key])
        if self.best is None or score > self.best:
            self.best = score
            self.selected = record
            self.model.save(self.out / 'policy.zip')
            export(self.model.policy.action_net, self.out / 'policy.npz')


def warm_start(model, original, episodes, epochs, seed, version, original_teacher):
    """Imitate optimal mixed paths and retain the previous policy on original scenes."""
    if not episodes:
        return 0
    rng = np.random.default_rng(seed)
    env = TableEnv(scenario='training_3b', feature_version=version)
    observations, masks, labels, weights = [], [], [], []
    mixed_count = 0
    for _ in range(episodes):
        scene_seed = int(rng.integers(1_000_000, 2_000_000_000))
        obs, _ = env.reset(seed=scene_seed)
        mixed = env.mode == 'set_table'
        mixed_count += mixed
        if mixed:
            info, incumbent = episode(env, scene_seed, 'rule')
            obs, _ = env.reset(seed=scene_seed)
            optimal = iter(solve(env, incumbent if info['completed'] else None, protected=True))
        done = False
        while not done:
            mask = env.action_masks()
            if mixed:
                selected = next(optimal)
                index = env.candidates.index(selected)
                critical = any(a.item == selected.item and a.dst == selected.dst and a.src != selected.src
                               for a in env.candidates)
            else:
                if original_teacher == 'rule':
                    index = next((i for i, a in enumerate(env.candidates[:env.K]) if a is env.rule_action), 0)
                else:
                    index = original(env.policy_obs, env.candidates)
                critical = False
            observations.append(obs)
            masks.append(mask)
            labels.append(index)
            weights.append(5.0 if critical else 1.0)
            obs, _, done, truncated, _ = env.step(index)
            done = done or truncated

    inputs = torch.from_numpy(np.asarray(observations))
    masks = torch.from_numpy(np.asarray(masks))
    labels = torch.tensor(labels)
    weights = torch.tensor(weights)
    actor = model.policy.action_net
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.001)
    for _ in range(epochs):
        for idx in torch.randperm(len(labels)).split(256):
            logits = actor(inputs[idx]).masked_fill(~masks[idx], -1e9)
            loss = (F.cross_entropy(logits, labels[idx], reduction='none') * weights[idx]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    print(f'warm start: {mixed_count}/{episodes} mixed episodes, {len(labels)} choices', flush=True)
    return mixed_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--initial', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=28)
    parser.add_argument('--steps', type=int, default=131072)
    parser.add_argument('--learning-rate', type=float, default=0.00025)
    parser.add_argument('--warm-episodes', type=int, default=1200)
    parser.add_argument('--warm-epochs', type=int, default=6)
    parser.add_argument('--validate-every', type=int, default=16384)
    parser.add_argument('--feature-version', type=int, choices=(FEATURE_VERSION, TASK3B_FEATURE_VERSION),
                        default=TASK3B_FEATURE_VERSION)
    parser.add_argument('--original-teacher', choices=('rule', 'previous'), default='rule')
    args = parser.parse_args()
    started = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    kwargs = dict(n_steps=1024, batch_size=256, n_epochs=5, learning_rate=args.learning_rate,
                  gamma=0.99, gae_lambda=0.95, ent_coef=0.01, clip_range=0.2)
    metadata = dict(seed=args.seed, requested_steps=args.steps, original=str(args.initial),
                    mixed_share=MIXED_PARTIAL_SHARE, warm_episodes=args.warm_episodes, warm_epochs=args.warm_epochs,
                    feature_version=args.feature_version, original_teacher=args.original_teacher,
                    validate_every=args.validate_every, hyperparameters=kwargs,
                    validation_seeds={k: [v.start, v.stop - 1] for k, v in VALIDATION_SEEDS.items()})
    (args.output / 'training.json').write_text(json.dumps(metadata, indent=2) + '\n')
    env = Monitor(TableEnv(scenario='training_3b', feature_version=args.feature_version))
    original = MaskablePPO.load(args.initial / 'policy.zip', device='cpu')
    model = MaskablePPO(CandidatePolicy, env, seed=args.seed, device='cpu',
                        tensorboard_log=str(args.output / 'tensorboard'),
                        policy_kwargs=dict(net_arch=dict(pi=[], vf=[64, 64]), prior_strength=0.12, ortho_init=False),
                        verbose=0, **kwargs)
    actor, old_actor = model.policy.action_net, original.policy.action_net
    if actor.width == old_actor.width:
        model.policy.load_state_dict(original.policy.state_dict())
    else:
        with torch.no_grad():
            first, old_first = actor.layers[0], old_actor.layers[0]
            first.weight.zero_()
            first.weight[:, :old_first.in_features].copy_(old_first.weight)
            first.bias.copy_(old_first.bias)
            actor.layers[1:].load_state_dict(old_actor.layers[1:].state_dict())
    old = NumpyPolicy(args.initial / 'policy.npz')
    mixed_count = warm_start(model, old, args.warm_episodes, args.warm_epochs, args.seed + 81300,
                             args.feature_version, args.original_teacher)
    validation = KeepBest(args.output, args.validate_every, args.feature_version)
    model.learn(total_timesteps=args.steps, callback=validation)
    metadata.update(actual_steps=model.num_timesteps, actual_warm_mixed=mixed_count, selected=validation.selected,
                    validation=validation.records, validation_baselines=validation.baselines,
                    elapsed_seconds=round(time.monotonic() - started, 1))
    (args.output / 'training.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps(validation.selected), flush=True)


if __name__ == '__main__':
    main()
