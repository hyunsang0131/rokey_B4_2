"""Microphone discovery and non-blocking audio frame delivery."""

from __future__ import annotations

import math
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import sounddevice as sd


class AudioDeviceError(RuntimeError):
    """Raised when the requested microphone cannot be used."""


@dataclass(frozen=True)
class AudioFrame:
    samples: np.ndarray
    sample_index: int


def find_input_device(
    device_index: int | None = None,
    name_contains: str = "C270",
    sample_rate: int = 16_000,
) -> tuple[int, str]:
    """Select the requested input device and verify its PCM format."""
    if device_index is None and not name_contains.strip():
        raise AudioDeviceError("자동 장치 탐색에는 비어 있지 않은 마이크 이름이 필요합니다.")
    try:
        devices = sd.query_devices()
    except sd.PortAudioError as exc:
        raise AudioDeviceError(f"오디오 장치 목록을 가져올 수 없습니다: {exc}") from exc

    if device_index is not None:
        if not 0 <= device_index < len(devices):
            raise AudioDeviceError(f"입력 장치 인덱스가 범위를 벗어났습니다: {device_index}")
        candidate_indices = [device_index]
    else:
        needle = name_contains.casefold()
        candidate_indices = [
            index
            for index, info in enumerate(devices)
            if needle in str(info["name"]).casefold()
            and int(info["max_input_channels"]) > 0
        ]

    if not candidate_indices:
        raise AudioDeviceError(
            f"'{name_contains}' 이름이 포함된 입력 마이크를 찾지 못했습니다. "
            "다른 장치로 자동 대체하지 않습니다."
        )

    index = candidate_indices[0]
    info = devices[index]
    if int(info["max_input_channels"]) < 1:
        raise AudioDeviceError(f"장치에 입력 채널이 없습니다: {info['name']}")

    try:
        sd.check_input_settings(
            device=index,
            channels=1,
            dtype="int16",
            samplerate=sample_rate,
        )
    except (sd.PortAudioError, ValueError) as exc:
        raise AudioDeviceError(
            f"장치 '{info['name']}'에서 {sample_rate} Hz, mono, int16 입력을 "
            f"지원하지 않습니다: {exc}"
        ) from exc

    return index, str(info["name"])


class AudioInput:
    """Capture fixed-size PCM frames; the callback only copies and queues data."""

    def __init__(
        self,
        device_index: int,
        sample_rate: int = 16_000,
        channels: int = 1,
        frame_samples: int = 320,
        queue_max_frames: int = 50,
        input_latency_seconds: float | None = None,
    ) -> None:
        if queue_max_frames < 1:
            raise ValueError("queue_max_frames must be positive")
        if input_latency_seconds is not None and (
            not math.isfinite(input_latency_seconds) or input_latency_seconds <= 0
        ):
            raise ValueError("input_latency_seconds must be finite and positive")
        self.input_latency_seconds = input_latency_seconds
        self.device_index = device_index
        self.sample_rate = sample_rate
        self.channels = channels
        self.frame_samples = frame_samples
        self.frames: queue.Queue[AudioFrame] = queue.Queue(maxsize=queue_max_frames)
        self.overflowed = threading.Event()
        self._delivery_enabled = threading.Event()
        self._delivery_enabled.set()
        self._delivery_lock = threading.Lock()
        self._queue_overflow_count = 0
        self._input_overflow_count = 0
        self._last_input_overflow: tuple[int, float] | None = None
        self._callback_sample_cursor = 0
        self._stream: sd.InputStream | None = None
        self.pcm_observer: Callable[[np.ndarray], None] | None = None

    @property
    def stream_sample_rate(self) -> float | None:
        return None if self._stream is None else self._stream.samplerate

    @property
    def stream_latency(self) -> float | None:
        return None if self._stream is None else self._stream.latency

    @property
    def queue_overflow_count(self) -> int:
        with self._delivery_lock:
            return self._queue_overflow_count

    @property
    def input_overflow_count(self) -> int:
        with self._delivery_lock:
            return self._input_overflow_count

    @property
    def last_input_overflow(self) -> tuple[int, float] | None:
        """Callback sample and monotonic time when PortAudio last reported loss."""
        with self._delivery_lock:
            return self._last_input_overflow

    @property
    def input_sample_cursor(self) -> int:
        """Return the next capture sample without dropping any input frames."""
        with self._delivery_lock:
            return self._callback_sample_cursor

    def _callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        del frames, time_info
        with self._delivery_lock:
            sample_index = self._callback_sample_cursor
            self._callback_sample_cursor += int(indata.shape[0])
            if not self._delivery_enabled.is_set():
                return
            if status.input_overflow:
                self._input_overflow_count += 1
                self._last_input_overflow = (sample_index, time.monotonic())
                self.overflowed.set()
            copied_frame = indata.copy()
            try:
                self.frames.put_nowait(AudioFrame(copied_frame, sample_index))
            except queue.Full:
                self._queue_overflow_count += 1
                self.overflowed.set()
        if self.pcm_observer is not None:
            self.pcm_observer(copied_frame)

    def start(self) -> None:
        """Open the stream at the configured format."""
        if self._stream is not None:
            raise AudioDeviceError("오디오 스트림이 이미 시작되었습니다.")
        try:
            self._stream = sd.InputStream(
                device=self.device_index,
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="int16",
                blocksize=self.frame_samples,
                latency=self.input_latency_seconds,
                callback=self._callback,
            )
            self._stream.start()
        except (sd.PortAudioError, ValueError) as exc:
            self._stream = None
            raise AudioDeviceError(f"마이크 스트림을 시작할 수 없습니다: {exc}") from exc

    def read_frame(self, timeout: float | None = None) -> np.ndarray:
        """Return the next captured frame or raise TimeoutError."""
        frame, _ = self.read_frame_with_index(timeout)
        return frame

    def read_frame_with_index(
        self,
        timeout: float | None = None,
    ) -> tuple[np.ndarray, int]:
        """Return the next captured frame and its absolute stream sample index."""
        try:
            queued = self.frames.get(timeout=timeout)
        except queue.Empty as exc:
            raise TimeoutError("마이크 오디오 프레임 입력이 시간 초과되었습니다.") from exc
        return queued.samples, queued.sample_index

    def read_queued_frame_with_index(self) -> tuple[np.ndarray, int]:
        """Return an already queued frame without waiting."""
        queued = self.frames.get_nowait()
        return queued.samples, queued.sample_index

    def clear_frames(self) -> None:
        """Discard queued frames after a known input discontinuity."""
        with self._delivery_lock:
            self._clear_frames_locked()

    def discard_queued_frames(self) -> int:
        """Discard queued audio and return the next absolute input sample index."""
        with self._delivery_lock:
            self._clear_frames_locked()
            return self._callback_sample_cursor

    def recover_overflow(self) -> int:
        """Clear the discontinuity and snapshot the first fresh sample atomically."""
        with self._delivery_lock:
            self._clear_frames_locked()
            self.overflowed.clear()
            self._delivery_enabled.set()
            return self._callback_sample_cursor

    def _clear_frames_locked(self) -> None:
        while True:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                return

    def clear_overflow(self) -> None:
        self.overflowed.clear()

    def pause_delivery(self) -> None:
        """Stop queueing microphone data while a blocking STT request runs."""
        with self._delivery_lock:
            self._delivery_enabled.clear()
        self.clear_frames()

    def resume_delivery(self) -> None:
        self.clear_frames()
        self.clear_overflow()
        with self._delivery_lock:
            self._delivery_enabled.set()

    def close(self) -> None:
        """Stop and release the stream when it has been started."""
        if self._stream is None:
            return
        stream, self._stream = self._stream, None
        try:
            if stream.active:
                stream.stop()
        finally:
            stream.close()
