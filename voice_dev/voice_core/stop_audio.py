"""VAD-gated PCM dispatch for the independent local stop recognizer."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .stop_detector import StopDetector, StopUpdate
from .vad import SileroVAD, VADUpdate


@dataclass(frozen=True)
class StopAudioUpdate:
    stop_updates: tuple[StopUpdate, ...] = ()
    vad_updates: tuple[VADUpdate, ...] = ()
    speech_started_sample: int | None = None
    speech_ended_sample: int | None = None
    pre_roll_start_sample: int | None = None
    pre_roll_end_sample: int | None = None
    duplicate_frame: bool = False
    gap_samples: int = 0


class StopAudioPipeline:
    """Keep stop VAD independent and replay each pre-roll sample exactly once."""

    def __init__(
        self,
        detector: StopDetector,
        vad: SileroVAD | None = None,
        pre_roll_ms: int = 500,
    ) -> None:
        if pre_roll_ms < 0:
            raise ValueError("정지 감지 pre-roll은 음수일 수 없습니다.")
        self.detector = detector
        self.vad = vad
        self.pre_roll_samples = detector.sample_rate * pre_roll_ms // 1000
        self._history_capacity = self.pre_roll_samples + detector.sample_rate // 10
        self._history: deque[tuple[int, np.ndarray]] = deque()
        self._history_samples = 0
        self._expected_sample: int | None = None
        self._speech_active = False

    @property
    def sample_cursor(self) -> int:
        return 0 if self._expected_sample is None else self._expected_sample

    @property
    def speech_active(self) -> bool:
        return self._speech_active

    def _clear_history(self) -> None:
        self._history.clear()
        self._history_samples = 0

    def _append_history(self, sample_index: int, frame: np.ndarray) -> None:
        stored = frame.copy()
        self._history.append((sample_index, stored))
        self._history_samples += stored.size
        while self._history and self._history_samples > self._history_capacity:
            first_index, first_frame = self._history[0]
            excess = self._history_samples - self._history_capacity
            if first_frame.size <= excess:
                self._history.popleft()
                self._history_samples -= first_frame.size
            else:
                self._history[0] = (
                    first_index + excess,
                    first_frame[excess:].copy(),
                )
                self._history_samples -= excess

    def _extract_history(
        self,
        start_sample: int,
        end_sample: int,
    ) -> tuple[tuple[int, np.ndarray], ...]:
        chunks: list[tuple[int, np.ndarray]] = []
        for frame_start, frame in self._history:
            frame_end = frame_start + frame.size
            start = max(start_sample, frame_start)
            end = min(end_sample, frame_end)
            if start < end:
                chunks.append(
                    (start, frame[start - frame_start : end - frame_start].copy())
                )
        return tuple(chunks)

    def _reset_for_gap(self, next_sample: int) -> None:
        self._clear_history()
        self._speech_active = False
        self.detector.reset(sample_cursor=next_sample)
        if self.vad is not None:
            self.vad.reset(sample_cursor=next_sample)

    def process_frame(
        self,
        frame: np.ndarray,
        operation_context: str,
        sample_index: int,
        now: float | None = None,
    ) -> StopAudioUpdate:
        if frame.dtype != np.int16:
            raise ValueError("Stop audio frames must use int16 samples")
        if frame.ndim == 2 and frame.shape[1] == 1:
            frame = frame[:, 0]
        if frame.ndim != 1 or frame.size == 0:
            raise ValueError("Stop audio pipeline requires non-empty mono frames")
        if sample_index < 0:
            raise ValueError("Stop audio sample index cannot be negative")

        if self._expected_sample is not None and sample_index < self._expected_sample:
            return StopAudioUpdate(duplicate_frame=True)

        gap_samples = sample_index if self._expected_sample is None else sample_index - self._expected_sample
        if gap_samples:
            self._reset_for_gap(sample_index)

        frame_end = sample_index + frame.size
        self._expected_sample = frame_end
        if self.vad is None:
            update = self.detector.process_frame(
                frame,
                operation_context,
                now=now,
                sample_index=sample_index,
            )
            return StopAudioUpdate((update,), gap_samples=gap_samples)

        self._append_history(sample_index, frame)
        vad_updates = tuple(self.vad.process_frame(frame))
        speech_start = next(
            (
                update.speech_started_sample
                for update in vad_updates
                if update.speech_started_sample is not None
            ),
            None,
        )
        speech_end = next(
            (
                update.speech_ended.end_sample
                for update in reversed(vad_updates)
                if update.speech_ended is not None
            ),
            None,
        )

        stop_updates: list[StopUpdate] = []
        pre_roll_start: int | None = None
        pre_roll_end: int | None = None
        if self._speech_active:
            stop_updates.append(
                self.detector.process_frame(
                    frame,
                    operation_context,
                    now=now,
                    sample_index=sample_index,
                )
            )
        elif speech_start is not None:
            self._speech_active = True
            oldest_sample = (
                self._history[0][0]
                if self._history
                else frame_end
            )
            pre_roll_start = max(
                oldest_sample,
                speech_start - self.pre_roll_samples,
            )
            pre_roll_end = frame_end
            self.detector.reset(sample_cursor=pre_roll_start)
            for chunk_start, chunk in self._extract_history(
                pre_roll_start,
                pre_roll_end,
            ):
                stop_updates.append(
                    self.detector.process_frame(
                        chunk,
                        operation_context,
                        now=now,
                        sample_index=chunk_start,
                    )
                )
        if self._speech_active and speech_end is not None:
            stop_updates.append(
                self.detector.finalize(operation_context, now=now, vad_end=True)
            )
            self.detector.reset()
            self._speech_active = False

        return StopAudioUpdate(
            stop_updates=tuple(stop_updates),
            vad_updates=vad_updates,
            speech_started_sample=speech_start,
            speech_ended_sample=speech_end,
            pre_roll_start_sample=pre_roll_start,
            pre_roll_end_sample=pre_roll_end,
            gap_samples=gap_samples,
        )

    def reset(self, sample_cursor: int | None = None) -> None:
        self._clear_history()
        self._speech_active = False
        self.detector.reset(sample_cursor=sample_cursor)
        if self.vad is not None:
            cursor = self.vad.sample_cursor if sample_cursor is None else sample_cursor
            self.vad.reset(sample_cursor=cursor)
        if sample_cursor is not None:
            self._expected_sample = sample_cursor
