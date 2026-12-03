"""Bounded, asynchronous playback of local PCM announcement files."""

from __future__ import annotations

import logging
import re
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np

ASSET_DIR = Path(__file__).resolve().parents[1] / "assets" / "tts"
STOP_NAMES = frozenset({"stop", "stop_pour"})
LOGGER = logging.getLogger(__name__)
_CALLBACK_GRACE_SECONDS = 1.0


_REPLY_ASSETS = frozenset({
    "wake", "retry", "release", "stopped", "ask_people_or_seats", "ask_seat",
    "ask_level", "confirm_meal_complete",
})


def reply_pcm_frames(name: str, pcm: bytes, rate: int) -> int:
    """Shorten only digitally silent trailing frames on fixed reply cues."""
    frames = len(pcm) // 2
    if name not in _REPLY_ASSETS:
        return frames
    non_silent_bytes = len(pcm.rstrip(b"\0"))
    if not non_silent_bytes:
        return frames
    return min(frames, (non_silent_bytes + 1) // 2 + rate // 10)


def _audio_backend():
    import sounddevice

    return sounddevice


class _SilentStartupStall(RuntimeError):
    """An output stall before any nonzero PCM could have reached the speaker."""


class PlaybackPriority(IntEnum):
    NORMAL = 0
    STOP = 100


@dataclass(frozen=True)
class PlaybackRequest:
    name: str
    priority: int
    generation_id: int
    request_id: str | None = None
    path: Path | None = None


@dataclass(frozen=True)
class PlaybackEvent:
    sequence: int
    kind: str
    request: PlaybackRequest
    monotonic_time: float
    detail: str | None = None


@dataclass(frozen=True)
class PlaybackStatus:
    generation_id: int
    current: PlaybackRequest | None
    playing: bool
    pending: int
    awaiting_stop_confirmation: bool
    closed: bool


class TTSPlayer:
    """Own one output stream at a time on a dedicated worker.

    Call begin_stop with a fresh generation after issuing the stop request.
    Call confirm_stop only when the external controller has confirmed it.
    Playback methods report admission, and events report output outcomes.
    """

    def __init__(self, asset_dir: Path = ASSET_DIR, *, device: int | str | None = None,
                 queue_size: int = 8, clock=None, gain_db: float = 0.0) -> None:
        if queue_size < 1:
            raise ValueError("queue_size must be positive")
        if not -30 <= gain_db <= 0:
            raise ValueError("gain_db must be between -30 and 0")
        self.asset_dir = Path(asset_dir)
        self.device = device
        self._gain = 10 ** (gain_db / 20)
        self.reference_dir: Path | None = None
        self._clock = time.monotonic if clock is None else clock
        self._queue_size = queue_size
        self._condition = threading.Condition()
        self._pending: list[PlaybackRequest] = []
        self._generation = 0
        self._awaiting_stop = False
        self._closed = False
        self._current: PlaybackRequest | None = None
        self._playing = False
        self._cancel = threading.Event()
        self._events: deque[PlaybackEvent] = deque(maxlen=256)
        self._sequence = 0
        self._worker = threading.Thread(target=self._run, name="voice-tts-worker")
        self._worker.start()

    def _event(self, kind: str, request: PlaybackRequest, detail: str | None = None) -> None:
        self._sequence += 1
        self._events.append(PlaybackEvent(self._sequence, kind, request, time.monotonic(), detail))

    def events(self, after: int = 0) -> tuple[PlaybackEvent, ...]:
        """Return recent playback events following a caller's last seen sequence."""
        with self._condition:
            return tuple(event for event in self._events if event.sequence > after)

    def status(self) -> PlaybackStatus:
        with self._condition:
            return PlaybackStatus(self._generation, self._current, self._playing, len(self._pending),
                                  self._awaiting_stop, self._closed)

    def is_playing(self) -> bool:
        return self.status().playing

    def _clear(self, reason: str) -> int:
        count = len(self._pending)
        for request in self._pending:
            self._event("discarded", request, reason)
        self._pending.clear()
        return count

    def _advance(self, generation_id: int) -> None:
        self._generation = generation_id
        self._clear("generation changed")
        self._cancel.set()

    def _enqueue(self, request: PlaybackRequest) -> bool:
        if len(self._pending) == self._queue_size:
            # Evict the newest request among the lowest-priority entries.
            victim = min(range(len(self._pending)), key=lambda i: (self._pending[i].priority, -i))
            if self._pending[victim].priority >= request.priority:
                self._event("discarded", request, "queue full")
                return False
            self._event("discarded", self._pending.pop(victim), "displaced by higher priority")
        self._pending.append(request)
        self._condition.notify()
        return True

    def play(self, name: str, priority: int = PlaybackPriority.NORMAL,
             generation_id: int = 0, *, request_id: str | None = None,
             path: Path | None = None) -> bool:
        """Queue a normal asset without waiting for file access or playback."""
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise ValueError("name must be a WAV filename stem")
        request = PlaybackRequest(name, priority, generation_id, request_id, path)
        with self._condition:
            if self._closed or generation_id < self._generation:
                self._event("discarded", request, "closed or stale generation")
                return False
            if name in STOP_NAMES or self._awaiting_stop:
                self._event("discarded", request, "stop confirmation required")
                return False
            if generation_id > self._generation:
                self._advance(generation_id)
            active = None if self._cancel.is_set() else self._current
            if any(
                item is not None and item.name == name and item.generation_id == generation_id
                for item in (active, *self._pending)
            ):
                self._event("discarded", request, "duplicate request")
                return False
            return self._enqueue(request)

    def invalidate(self, generation_id: int) -> bool:
        """Cancel active and queued audio and reject older generations."""
        with self._condition:
            if self._closed or generation_id <= self._generation:
                return False
            self._advance(generation_id)
            self._awaiting_stop = False
            return True

    def begin_stop(self, generation_id: int) -> bool:
        """Invalidate old work and cancel output without waiting on the device."""
        with self._condition:
            if self._closed or generation_id <= self._generation:
                return False
            self._advance(generation_id)
            self._awaiting_stop = True
            return True

    def confirm_stop(self, name: str, generation_id: int) -> bool:
        """Admit a stop-completion asset after external confirmation of this generation."""
        if name not in STOP_NAMES:
            raise ValueError("name must be stop or stop_pour")
        request = PlaybackRequest(name, PlaybackPriority.STOP, generation_id)
        with self._condition:
            if self._closed or generation_id != self._generation or not self._awaiting_stop:
                self._event("discarded", request, "no matching stop awaiting confirmation")
                return False
            if not self._enqueue(request):
                return False
            self._awaiting_stop = False
            return True

    def interrupt(self) -> bool:
        """Signal the worker to abort the active output stream promptly."""
        with self._condition:
            if self._current is None:
                return False
            self._cancel.set()
            return True

    def clear_queue(self) -> int:
        with self._condition:
            return self._clear("queue cleared")

    def shutdown(self) -> None:
        """Cancel output, discard pending work, and wait for device teardown."""
        with self._condition:
            self._closed = True
            self._clear("shutdown")
            self._cancel.set()
            self._condition.notify_all()
        self._worker.join()

    def _run(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending)
                if self._closed:
                    return
                index = max(range(len(self._pending)), key=lambda i: self._pending[i].priority)
                request = self._pending.pop(index)
                self._current = request
                self._cancel.clear()

            error = None
            try:
                self._output(request)
            except Exception as exc:
                error = str(exc) or type(exc).__name__
                LOGGER.warning("TTS playback failed for %s: %s", request.name, error)

            with self._condition:
                if error is not None:
                    self._event("failed", request, error)
                elif self._cancel.is_set():
                    self._event("cancelled", request)
                else:
                    self._event("finished", request)
                self._playing = False
                self._current = None

    def _output(self, request: PlaybackRequest) -> None:
        path = request.path or self.asset_dir / f"{request.name}.wav"
        with wave.open(str(path), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (1, 2, "NONE"):
                raise ValueError("Expected mono signed PCM16 WAV")
            rate = wav.getframerate()
            frames = wav.getnframes()
            data = wav.readframes(frames)
            pcm = memoryview(data)
            if not frames or len(pcm) != 2 * frames:
                raise ValueError("WAV data is empty or truncated")
            if request.path is None:
                frames = reply_pcm_frames(request.name, data, rate)
                pcm = pcm[:frames * 2]

        leading_silence = (len(data) - len(data.lstrip(b"\0"))) // 2
        if self._gain != 1:
            samples = np.frombuffer(pcm, dtype="<i2")
            pcm = memoryview(np.rint(samples * self._gain).astype("<i2").tobytes())
        try:
            try:
                self._play_pcm(request, path, rate, pcm, leading_silence, allow_silent_retry=True)
            except _SilentStartupStall as exc:
                if not self._cancel.is_set():
                    with self._condition:
                        self._event("retrying", request, str(exc))
                    self._play_pcm(request, path, rate, pcm, leading_silence, allow_silent_retry=False)
        finally:
            if (self.reference_dir is not None and request.request_id is not None
                    and re.fullmatch(r"[A-Za-z0-9_-]+", request.request_id)):
                reference = self.reference_dir / f"{request.request_id}.wav"
                try:
                    with reference.open("xb") as output, wave.open(output, "wb") as writer:
                        writer.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                        writer.writeframes(pcm)
                except (OSError, wave.Error) as exc:
                    LOGGER.warning("TTS reference capture failed: %s", exc)

    def _play_pcm(self, request: PlaybackRequest, path: Path, rate: int, pcm: memoryview,
                  leading_silence: int, *, allow_silent_retry: bool) -> None:
        frames = len(pcm) // 2
        retrying = False
        if self._cancel.is_set():
            return
        sd = _audio_backend()
        if self._cancel.is_set():
            return
        with self._condition:
            self._event("opening", request, f"path={path} device={self.device!r} rate_hz={rate}")
        done = threading.Event()
        underflow = False
        offset = callbacks = 0
        last_callback = completion_at = first_callback = first_dac = None
        max_callback_seconds = max_callback_gap = 0.0
        timings: dict[str, float] = {}
        duration = frames / rate

        def measure(label, operation):
            started = self._clock()
            try:
                return operation()
            finally:
                timings[label] = (self._clock() - started) * 1000

        def finished():
            nonlocal completion_at
            completion_at = self._clock()
            done.set()

        def callback(outdata, frame_count, timing, status):
            nonlocal offset, underflow, callbacks, last_callback, first_callback, first_dac
            nonlocal max_callback_seconds, max_callback_gap
            started = self._clock()
            if last_callback is not None:
                max_callback_gap = max(max_callback_gap, started - last_callback)
            callbacks += 1
            last_callback = started
            try:
                if self._cancel.is_set():
                    raise sd.CallbackAbort
                underflow |= bool(status.output_underflow)
                output = memoryview(outdata).cast("B")
                size = min(len(output), len(pcm) - offset)
                if size and first_callback is None:
                    first_callback = started
                    if timing is not None:
                        first_dac = started + float(timing.outputBufferDacTime - timing.currentTime)
                output[:size] = pcm[offset:offset + size]
                if size < len(output):
                    output[size:] = bytes(len(output) - size)
                offset += size
                if offset == len(pcm):
                    raise sd.CallbackStop
            finally:
                max_callback_seconds = max(max_callback_seconds, self._clock() - started)

        stream = None
        before_start = None
        try:
            # Opening the requested format validates it for this stream. A
            # separate PortAudio probe would negotiate with the device twice.
            stream = measure("open_ms", lambda: sd.RawOutputStream(
                device=self.device, samplerate=rate, channels=1, dtype="int16", latency="low",
                callback=callback, finished_callback=finished,
            ))
            if self._cancel.is_set():
                return
            latency = float(getattr(stream, "latency", 0))
            grace = _CALLBACK_GRACE_SECONDS + max(0.0, latency)
            before_start = self._clock()
            measure("start_ms", stream.start)
            started_at = self._clock()
            with self._condition:
                self._playing = True
                self._event(
                    "started", request,
                    f"device={getattr(stream, 'device', self.device)!r} "
                    f"rate_hz={getattr(stream, 'samplerate', rate)} "
                    f"frames={frames} duration_s={duration:.3f} latency_s={latency:.3f}",
                )
            while not done.wait(0.01):
                if self._cancel.is_set():
                    return
                now = self._clock()
                if now - max(started_at, last_callback if last_callback is not None else started_at) >= grace:
                    if offset != len(pcm):
                        message = f"TTS output callback stalled ({offset // 2}/{frames} frames)"
                        retrying = (allow_silent_retry and request.priority < PlaybackPriority.STOP
                                    and offset <= 2 * leading_silence)
                        if retrying:
                            raise _SilentStartupStall(message)
                        raise RuntimeError(message)
                    raise RuntimeError("TTS output did not signal completion after the final buffer")
                if now - started_at >= duration + grace:
                    raise RuntimeError(f"TTS output exceeded playback deadline ({offset // 2}/{frames} frames)")
        finally:
            try:
                if stream is not None:
                    try:
                        if not done.is_set():
                            measure("abort_ms", stream.abort)
                    finally:
                        measure("close_ms", stream.close)
            finally:
                if completion_at is not None and before_start is not None:
                    timings["start_to_completion_signal_ms"] = (completion_at - before_start) * 1000
                if first_callback is not None:
                    timings["first_callback_monotonic_ms"] = 1000 * first_callback
                if first_dac is not None:
                    timings["first_dac_estimate_monotonic_ms"] = 1000 * first_dac
                if first_callback is not None and leading_silence < frames and offset // 2 > leading_silence:
                    timings["first_voice_estimate_monotonic_ms"] = 1000 * (
                        (first_callback if first_dac is None else first_dac) + leading_silence / rate
                    )
                if last_callback is not None:
                    timings["last_callback_to_cleanup_ms"] = (self._clock() - last_callback) * 1000
                details = " ".join(f"{phase}={value:.3f}" for phase, value in timings.items())
                with self._condition:
                    self._event(
                        "retry_timing" if retrying else "timing", request,
                        f"frames_sent={offset // 2}/{frames} callback_calls={callbacks} "
                        f"output_underflow={underflow} "
                        f"max_callback_ms={max_callback_seconds * 1000:.3f} "
                        f"max_callback_gap_ms={max_callback_gap * 1000:.3f} {details}",
                    )
        if not self._cancel.is_set():
            if offset != len(pcm):
                raise RuntimeError(f"Incomplete TTS output: stream ended at {offset // 2}/{frames} frames")
            if underflow:
                raise RuntimeError("TTS output underflow reported after all frames were submitted")
