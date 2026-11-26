"""Load and run the exported candidate scorer without a training runtime."""

from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from assist_arm.execution.planner_features import (
    CANDIDATE_WIDTH, DEFAULT_K, FEATURE_VERSION, GLOBAL_WIDTH, encode,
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
                if int(data['version'].item()) != FEATURE_VERSION:
                    raise ValueError('지원하지 않는 특징 버전')
                self.K = int(data['K'].item())
                if not 1 <= self.K <= DEFAULT_K:
                    raise ValueError('지원하지 않는 후보 슬롯 수')
                self.prior = self._array(data, 'prior', (self.K,))
                widths = (GLOBAL_WIDTH + CANDIDATE_WIDTH, *HIDDEN, 1)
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
        candidates = vector[GLOBAL_WIDTH:].reshape(self.K, CANDIDATE_WIDTH)
        context = np.broadcast_to(vector[:GLOBAL_WIDTH], (self.K, GLOBAL_WIDTH))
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
            vector, mask = encode(obs, cands, self.K)
        except ValueError:
            return -1  # a layout outside the supported feature dimensions uses the rule
        return self.predict(vector, mask)
