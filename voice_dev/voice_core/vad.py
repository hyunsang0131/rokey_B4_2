"""CPU ONNX Silero VAD with 512-sample windows and 64-sample context at 16 kHz."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

_CONTEXT_SAMPLES_16KHZ = 64


class VADModelError(RuntimeError):
    """Raised when the configured Silero ONNX model is incompatible."""


@dataclass(frozen=True)
class SpeechSegment:
    start_sample: int
    end_sample: int
    valid: bool
    too_long: bool


@dataclass(frozen=True)
class VADUpdate:
    probability: float | None
    speech_started_sample: int | None
    speech_ended: SpeechSegment | None
    active_start_sample: int | None
    inference_seconds: float | None = None
    model_input_dtype: str | None = None
    model_input_shape: tuple[int, ...] = ()
    normalized_min: float | None = None
    normalized_max: float | None = None
    state: str = "idle"
    speech_duration_seconds: float = 0.0
    silence_duration_seconds: float = 0.0
    decision_reason: str = ""


class SileroVAD:
    """Reassemble 20 ms frames into Silero's required 512-sample windows."""

    def __init__(
        self,
        model_path: str | Path,
        sample_rate: int = 16_000,
        threshold: float = 0.5,
        silence_duration_ms: int = 800,
        minimum_speech_ms: int = 300,
        padding_ms: int = 200,
        maximum_speech_seconds: float = 15.0,
        session: Any | None = None,
    ) -> None:
        if sample_rate != 16_000:
            raise ValueError("This Silero VAD implementation supports 16 kHz only")
        if not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        if min(silence_duration_ms, minimum_speech_ms, padding_ms) < 0:
            raise ValueError("VAD durations cannot be negative")
        if maximum_speech_seconds <= 0:
            raise ValueError("maximum_speech_seconds must be positive")

        self.sample_rate = sample_rate
        self.threshold = threshold
        self.silence_samples = sample_rate * silence_duration_ms // 1000
        self.minimum_speech_samples = sample_rate * minimum_speech_ms // 1000
        self.padding_samples = sample_rate * padding_ms // 1000
        self.maximum_speech_samples = int(sample_rate * maximum_speech_seconds)
        self.window_samples = 512
        self._context_samples = _CONTEXT_SAMPLES_16KHZ
        self._session = session
        if self._session is None:
            path = Path(model_path)
            if not path.is_file():
                raise VADModelError(f"Silero ONNX 모델 파일이 없습니다: {path}")
            try:
                # Small, frequent VAD windows do not need a per-session CPU pool.
                options = ort.SessionOptions()
                options.intra_op_num_threads = 1
                self._session = ort.InferenceSession(
                    str(path),
                    providers=["CPUExecutionProvider"],
                    sess_options=options,
                )
            except (OSError, RuntimeError, ValueError) as exc:
                raise VADModelError(f"Silero ONNX 모델을 열 수 없습니다: {path}: {exc}") from exc
        input_names = {item.name for item in self._session.get_inputs()}
        output_names = {item.name for item in self._session.get_outputs()}
        if not {"input", "state", "sr"} <= input_names or not {
            "output",
            "stateN",
        } <= output_names:
            raise VADModelError(
                "지원하지 않는 Silero ONNX 입력/출력 형식입니다. "
                f"inputs={sorted(input_names)}, outputs={sorted(output_names)}"
            )
        if "CPUExecutionProvider" not in self._session.get_providers():
            raise VADModelError("Silero VAD가 CPUExecutionProvider로 실행되지 않습니다.")

        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._context_samples), dtype=np.float32)
        self._pending = np.empty(0, dtype=np.int16)
        self._pending_start_sample = 0
        self._sample_cursor = 0
        self._in_speech = False
        self._speech_start_sample: int | None = None
        self._last_speech_end_sample: int | None = None
        self._last_voice_sample = 0

    @property
    def sample_cursor(self) -> int:
        return self._sample_cursor

    @property
    def active_start_sample(self) -> int | None:
        return self._speech_start_sample if self._in_speech else None

    @property
    def pending_samples(self) -> int:
        return int(self._pending.size)

    def process_frame(self, frame: np.ndarray) -> list[VADUpdate]:
        """Process one int16 mono frame and return updates for completed windows."""
        if frame.dtype != np.int16:
            raise ValueError("VAD frames must use int16 samples")
        if frame.ndim == 2 and frame.shape[1] == 1:
            frame = frame[:, 0]
        if frame.ndim != 1 or frame.size == 0:
            raise ValueError("VAD requires a non-empty mono frame")

        frame_start = self._sample_cursor
        self._sample_cursor += frame.size
        if self._pending.size == 0:
            self._pending_start_sample = frame_start
        self._pending = np.concatenate((self._pending, frame))

        updates: list[VADUpdate] = []
        while self._pending.size >= self.window_samples:
            chunk = self._pending[: self.window_samples]
            chunk_start = self._pending_start_sample
            chunk_end = chunk_start + self.window_samples
            self._pending = self._pending[self.window_samples :]
            self._pending_start_sample = chunk_end
            (
                probability,
                inference_seconds,
                normalized_min,
                normalized_max,
                model_input_dtype,
                model_input_shape,
            ) = self._infer_probability(chunk)
            updates.append(
                self._update_speech(
                    probability,
                    chunk_start,
                    chunk_end,
                    inference_seconds,
                    normalized_min,
                    normalized_max,
                    model_input_dtype,
                    model_input_shape,
                )
            )
        return updates

    def _infer_probability(
        self,
        chunk: np.ndarray,
    ) -> tuple[float, float, float, float, str, tuple[int, ...]]:
        audio = (chunk.astype(np.float32) / 32768.0)[None, :]
        model_input = np.concatenate((self._context, audio), axis=1)
        started_at = time.perf_counter()
        probability, next_state = self._session.run(
            ["output", "stateN"],
            {
                "input": model_input,
                "state": self._state,
                "sr": np.asarray(self.sample_rate, dtype=np.int64),
            },
        )
        inference_seconds = time.perf_counter() - started_at
        self._state = np.asarray(next_state, dtype=np.float32)
        self._context = model_input[:, -self._context_samples :].copy()
        probability_value = float(np.asarray(probability).reshape(-1)[0])
        return (
            probability_value,
            inference_seconds,
            float(np.min(audio)),
            float(np.max(audio)),
            str(model_input.dtype),
            tuple(model_input.shape),
        )

    def _update_speech(
        self,
        probability: float,
        chunk_start: int,
        chunk_end: int,
        inference_seconds: float,
        normalized_min: float,
        normalized_max: float,
        model_input_dtype: str,
        model_input_shape: tuple[int, ...],
    ) -> VADUpdate:
        started_sample: int | None = None
        ended: SpeechSegment | None = None
        speech_duration_seconds = 0.0
        silence_duration_samples = max(0, chunk_end - self._last_voice_sample)
        decision_reason: str

        if probability >= self.threshold:
            if not self._in_speech:
                self._in_speech = True
                self._speech_start_sample = chunk_start
                started_sample = chunk_start
            self._last_speech_end_sample = chunk_end
            self._last_voice_sample = chunk_end
            silence_duration_samples = 0
            speech_start = self._speech_start_sample
            if speech_start is not None:
                speech_duration_seconds = (chunk_end - speech_start) / self.sample_rate
            decision_reason = (
                f"음성 확률 {probability:.3f} >= 임계값 {self.threshold:.3f}"
            )
        elif (
            self._in_speech
            and self._last_speech_end_sample is not None
            and chunk_end - self._last_speech_end_sample >= self.silence_samples
        ):
            speech_start = self._speech_start_sample
            speech_end = self._last_speech_end_sample
            if speech_start is not None:
                duration = speech_end - speech_start
                ended = SpeechSegment(
                    start_sample=max(0, speech_start - self.padding_samples),
                    end_sample=speech_end + self.padding_samples,
                    valid=duration >= self.minimum_speech_samples,
                    too_long=duration > self.maximum_speech_samples,
                )
                speech_duration_seconds = duration / self.sample_rate
            self._in_speech = False
            self._speech_start_sample = None
            self._last_speech_end_sample = None
            decision_reason = (
                f"연속 침묵이 {self.silence_samples / self.sample_rate:.3f}s에 도달"
            )
        elif self._in_speech:
            speech_start = self._speech_start_sample
            if speech_start is not None:
                speech_duration_seconds = (chunk_end - speech_start) / self.sample_rate
            silence_duration_samples = max(0, chunk_end - self._last_voice_sample)
            decision_reason = (
                f"음성 확률 {probability:.3f} < 임계값 {self.threshold:.3f}; "
                f"침묵 {silence_duration_samples / self.sample_rate:.3f}/"
                f"{self.silence_samples / self.sample_rate:.3f}s, 종료 대기"
            )
        else:
            decision_reason = (
                f"음성 미시작: 확률 {probability:.3f} < "
                f"임계값 {self.threshold:.3f}"
            )

        return VADUpdate(
            probability=probability,
            speech_started_sample=started_sample,
            speech_ended=ended,
            active_start_sample=self._speech_start_sample if self._in_speech else None,
            inference_seconds=inference_seconds,
            model_input_dtype=model_input_dtype,
            model_input_shape=model_input_shape,
            normalized_min=normalized_min,
            normalized_max=normalized_max,
            state="speech" if self._in_speech else "idle",
            speech_duration_seconds=speech_duration_seconds,
            silence_duration_seconds=silence_duration_samples / self.sample_rate,
            decision_reason=decision_reason,
        )

    def reset(self, sample_cursor: int | None = None) -> None:
        """Reset model state and optionally advance past frames handled elsewhere."""
        if sample_cursor is not None:
            if sample_cursor < self._sample_cursor:
                raise ValueError("sample_cursor cannot move backwards")
            self._sample_cursor = sample_cursor
        self._state.fill(0)
        self._context.fill(0)
        self._pending = np.empty(0, dtype=np.int16)
        self._pending_start_sample = self._sample_cursor
        self._in_speech = False
        self._speech_start_sample = None
        self._last_speech_end_sample = None
        self._last_voice_sample = self._sample_cursor
