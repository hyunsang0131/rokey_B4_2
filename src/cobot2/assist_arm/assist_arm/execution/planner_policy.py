"""Load and run the exported candidate scorer without a training runtime."""
from collections import Counter
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from assist_arm.execution.planner_features import (
    DEFAULT_K, TASK3G_K, candidate_width, global_width, encode,
)

HIDDEN = (48, 32)


class NumpyPolicy:
    rule_ordered_candidates = True

    def __init__(self, path):
        try:
            archive = np.load(Path(path).expanduser(), allow_pickle=False)
            if not isinstance(archive, np.lib.npyio.NpzFile):
                raise ValueError('NPZ 파일 필요')
            with archive as data:
                self.version = int(data['version'].item())
                self.candidate_width = candidate_width(self.version)
                self.global_width = global_width(self.version)
                self.K = int(data['K'].item())
                if not 1 <= self.K <= max(DEFAULT_K, TASK3G_K):
                    raise ValueError('지원하지 않는 후보 슬롯 수')
                self.prior = self._array(data, 'prior', (self.K,))
                widths = (self.global_width + self.candidate_width, *HIDDEN, 1)
                self.layers = [
                    (self._array(data, f'w{i}', (out_size, in_size)),
                     self._array(data, f'b{i}', (out_size,)))
                    for i, (in_size, out_size) in enumerate(zip(widths, widths[1:]))
                ]
        except (BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(f'정책 파일을 불러올 수 없습니다: {error}') from error
        self.truncated_states = 0
        self.dropped_candidates = 0

    @staticmethod
    def _array(data, name, shape):
        values = data[name]
        if values.shape != shape or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError(f'잘못된 정책 배열: {name}')
        return values

    def predict(self, vector, mask):
        if not np.any(mask):
            return -1
        candidates = vector[self.global_width:].reshape(self.K, self.candidate_width)
        context = np.broadcast_to(vector[:self.global_width], (self.K, self.global_width))
        features = np.concatenate((context, candidates), axis=1)
        for weight, bias in self.layers[:-1]:
            features = np.tanh(features @ weight.T + bias)
        weight, bias = self.layers[-1]
        logits = (features @ weight.T + bias).ravel() + self.prior
        if not np.isfinite(logits[mask]).all():
            return -1
        return int(np.argmax(np.where(mask, logits, -np.inf)))

    def __call__(self, obs, cands):
        excess = max(0, len(cands) - self.K)
        self.truncated_states += bool(excess)
        self.dropped_candidates += excess
        try:
            vector, mask = encode(obs, cands, self.K, version=self.version)
        except ValueError:
            return -1  # a layout outside the supported feature dimensions uses the rule
        return self.predict(vector, mask)


def expose_rule(obs, candidates):
    """드러내기 규칙(비교·예비용, 학습 없음): 세팅에서 바로 놓을 수 있는 후보 중 집고 나면 아직 필요한
    식기가 맨 위로 드러나는 더미를 먼저 고른다. 없으면 규칙 순서(0번). DB에는 planner='rule' 로 기록."""
    if obs['mode'] != 'set_table':
        return 0
    needed = Counter(item for _, item in obs['remaining'])
    for index, action in enumerate(candidates):
        if action.dst_site != 'table' or action.source_depth != 0:
            continue
        stack = obs['storage'][action.src]
        if len(stack) >= 2:
            uncovered = stack[-2]
            if needed[uncovered] > int(uncovered == action.item):
                return index
    return 0


expose_rule.rule_ordered_candidates = True
expose_rule.planner_kind = 'rule'
