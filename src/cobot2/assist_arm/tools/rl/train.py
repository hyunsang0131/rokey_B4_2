"""CPU training with a fixed validation set and an untouched final evaluation set."""

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp
import time

import gymnasium
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from tools.rl.evaluate import meets_target, run_episodes, summarize
from tools.rl.model import CandidatePolicy, export
from tools.rl.table_env import TableEnv

VALIDATION_SEED = 70000
VALIDATION_COUNT = 192


class KeepBest(BaseCallback):
    def __init__(self, output, K, every):
        super().__init__()
        self.output = output
        self.every = every
        self.best = None
        self.selected_step = None
        self.validation = []
        self.env = TableEnv(K=K)
        self.seeds = range(VALIDATION_SEED, VALIDATION_SEED + VALIDATION_COUNT)
        self.rule = summarize(run_episodes(self.env, self.seeds, lambda obs, mask: 0))

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.num_timesteps and self.num_timesteps % self.every == 0:
            self.checkpoint()

    def _on_training_end(self):
        if not self.validation or self.validation[-1]['steps'] != self.num_timesteps:
            self.checkpoint()

    def checkpoint(self):
        def select(obs, mask):
            return int(self.model.predict(obs, action_masks=mask, deterministic=True)[0])

        result = summarize(run_episodes(self.env, self.seeds, select))
        qualified = meets_target(self.rule, result)
        score = (qualified, result['completed'], -result['relocates'], -result['actions'], -result['distance_mm'])
        record = dict(steps=self.num_timesteps, meets_target=qualified, **result)
        self.validation.append(record)
        for key in ('completed', 'actions', 'relocates', 'distance_mm'):
            self.logger.record(f'validation/{key}', result[key])
        print(json.dumps(record), flush=True)
        if self.best is None or score > self.best:
            self.best = score
            self.selected_step = self.num_timesteps
            self.model.save(self.output / 'policy.zip')
            export(self.model.policy.action_net, self.output / 'policy.npz')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seed', type=int, default=27)
    parser.add_argument('--steps', type=int, default=262144)
    parser.add_argument('--prior-strength', type=float, default=0.12)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    args = parser.parse_args()
    if args.output is None:
        root = Path.home() / 'data/assist_arm/rl'
        root.mkdir(parents=True, exist_ok=True)
        args.output = Path(mkdtemp(prefix='task3-', dir=root))
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    print(f'학습 결과 경로: {args.output}', flush=True)
    torch.set_num_threads(1)
    env = Monitor(TableEnv())
    kwargs = dict(n_steps=1024, batch_size=256, n_epochs=5, learning_rate=args.learning_rate,
                  gamma=0.99, gae_lambda=0.95, ent_coef=0.01, clip_range=0.2)
    model = MaskablePPO(CandidatePolicy, env, seed=args.seed, device='cpu',
                        tensorboard_log=str(args.output / 'tensorboard'),
                        policy_kwargs=dict(net_arch=dict(pi=[], vf=[64, 64]),
                                           prior_strength=args.prior_strength, ortho_init=False),
                        verbose=0, **kwargs)
    checkpoint = KeepBest(args.output, env.unwrapped.K, every=8192)
    started = time.monotonic()
    model.learn(total_timesteps=args.steps, callback=checkpoint)
    params = dict(seed=args.seed, requested_steps=args.steps, actual_steps=model.num_timesteps,
                  selected_checkpoint=checkpoint.selected_step, prior_strength=args.prior_strength,
                  candidate_slots=env.unwrapped.K, hyperparameters=kwargs,
                  validation_seed=VALIDATION_SEED, validation_count=VALIDATION_COUNT,
                  validation_rule=checkpoint.rule, validation=checkpoint.validation,
                  torch=torch.__version__, numpy=np.__version__, gymnasium=gymnasium.__version__,
                  elapsed_seconds=round(time.monotonic() - started, 1))
    (args.output / 'training.json').write_text(json.dumps(params, indent=2) + '\n')
    print(f"selected {checkpoint.selected_step} steps in {params['elapsed_seconds']} s", flush=True)


if __name__ == '__main__':
    main()
