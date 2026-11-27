"""Torch actor used by MaskablePPO and the matching NPZ exporter."""

import numpy as np
import torch
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from torch import nn

from assist_arm.execution.planner_features import (
    FEATURE_VERSION, SUPPORTED_FEATURE_VERSIONS, candidate_width, global_width,
)
from assist_arm.execution.planner_policy import HIDDEN


class CandidateActor(nn.Module):
    def __init__(self, K, prior_strength, version=FEATURE_VERSION):
        super().__init__()
        self.K = K
        self.version = version
        self.width = candidate_width(version)
        self.context_width = global_width(version)
        self.layers = nn.Sequential(
            nn.Linear(self.context_width + self.width, HIDDEN[0]),
            nn.Tanh(),
            nn.Linear(HIDDEN[0], HIDDEN[1]),
            nn.Tanh(),
            nn.Linear(HIDDEN[1], 1),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
        self.register_buffer('prior', -prior_strength * torch.log1p(torch.arange(K, dtype=torch.float32)))

    def forward(self, observations):
        candidates = observations[:, self.context_width:].reshape(-1, self.K, self.width)
        context = observations[:, None, :self.context_width].expand(-1, self.K, -1)
        scores = self.layers(torch.cat((context, candidates), dim=-1)).squeeze(-1)
        return scores + self.prior


class CandidatePolicy(MaskableActorCriticPolicy):
    def __init__(self, *args, prior_strength=1.8, **kwargs):
        self.prior_strength = prior_strength
        super().__init__(*args, **kwargs)

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        K = self.action_space.n
        size = self.observation_space.shape[0]
        version = next(v for v in SUPPORTED_FEATURE_VERSIONS if global_width(v) + K * candidate_width(v) == size)
        self.action_net = CandidateActor(K, self.prior_strength, version)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)


def export(actor, path):
    data = dict(version=np.int64(actor.version), K=np.int64(actor.K),
                prior=actor.prior.detach().cpu().numpy())
    linear_layers = [layer for layer in actor.layers if isinstance(layer, nn.Linear)]
    for i, layer in enumerate(linear_layers):
        data[f'w{i}'] = layer.weight.detach().cpu().numpy()
        data[f'b{i}'] = layer.bias.detach().cpu().numpy()
    np.savez_compressed(path, **data)
