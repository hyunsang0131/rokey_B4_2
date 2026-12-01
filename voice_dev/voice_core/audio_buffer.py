"""Fixed-size in-memory PCM ring buffer."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np


class AudioBufferError(RuntimeError):
    """Raised when a requested audio range is unavailable or discontinuous."""


@dataclass
class _AudioFrame:
    start_sample: int
    samples: np.ndarray

    @property
    def end_sample(self) -> int:
        return self.start_sample + self.samples.size


class AudioRingBuffer:
    """Keep only the most recent audio while preserving absolute sample offsets."""

    def __init__(self, sample_rate: int = 16_000, seconds: float = 3.0) -> None:
        if sample_rate <= 0 or seconds <= 0:
            raise ValueError("sample_rate and seconds must be positive")
        self.sample_rate = sample_rate
        self.capacity_samples = int(sample_rate * seconds)
        self._frames: deque[_AudioFrame] = deque()
        self._next_sample: int | None = None

    @property
    def max_bytes(self) -> int:
        return self.capacity_samples * np.dtype(np.int16).itemsize

    @property
    def oldest_sample(self) -> int | None:
        return self._frames[0].start_sample if self._frames else None

    @property
    def newest_sample(self) -> int | None:
        return self._next_sample

    def append(self, frame: np.ndarray, start_sample: int) -> None:
        """Append one contiguous mono int16 frame, trimming to the fixed capacity."""
        samples = np.asarray(frame)
        if samples.dtype != np.int16:
            raise ValueError("Ring buffer audio must use int16 samples")
        if samples.ndim == 2 and samples.shape[1] == 1:
            samples = samples[:, 0]
        if samples.ndim != 1 or samples.size == 0:
            raise ValueError("Ring buffer requires a non-empty mono frame")
        if self._next_sample is not None and start_sample != self._next_sample:
            raise AudioBufferError(
                f"오디오 샘플이 연속되지 않습니다: expected={self._next_sample}, "
                f"received={start_sample}"
            )

        stored = samples.copy()
        if stored.size > self.capacity_samples:
            trim_count = stored.size - self.capacity_samples
            stored = stored[trim_count:]
            start_sample += trim_count
        self._frames.append(_AudioFrame(start_sample, stored))
        self._next_sample = start_sample + stored.size
        self._trim_oldest()

    def _trim_oldest(self) -> None:
        assert self._next_sample is not None
        earliest_allowed = self._next_sample - self.capacity_samples
        while self._frames and self._frames[0].end_sample <= earliest_allowed:
            self._frames.popleft()
        if self._frames and self._frames[0].start_sample < earliest_allowed:
            first = self._frames[0]
            trim_count = earliest_allowed - first.start_sample
            self._frames[0] = _AudioFrame(
                earliest_allowed,
                first.samples[trim_count:],
            )

    def get_samples(self, start_sample: int, end_sample: int) -> np.ndarray:
        """Return a contiguous copy for the half-open absolute sample range."""
        if start_sample >= end_sample:
            raise ValueError("start_sample must be less than end_sample")
        oldest = self.oldest_sample
        newest = self.newest_sample
        if oldest is None or newest is None or start_sample < oldest or end_sample > newest:
            raise AudioBufferError(
                f"요청 오디오 범위가 Ring Buffer에 없습니다: "
                f"requested=[{start_sample}, {end_sample}), available=[{oldest}, {newest})"
            )

        pieces: list[np.ndarray] = []
        cursor = start_sample
        for frame in self._frames:
            if frame.end_sample <= cursor:
                continue
            if frame.start_sample > cursor:
                break
            take_end = min(end_sample, frame.end_sample)
            pieces.append(frame.samples[cursor - frame.start_sample : take_end - frame.start_sample])
            cursor = take_end
            if cursor == end_sample:
                break
        if cursor != end_sample:
            raise AudioBufferError("Ring Buffer에 오디오 샘플 구간이 끊겨 있습니다.")
        return np.concatenate(pieces).astype(np.int16, copy=False)
