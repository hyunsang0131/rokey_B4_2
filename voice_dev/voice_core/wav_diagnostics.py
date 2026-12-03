"""Opt-in WAV recording and signal measurements for local audio diagnostics."""

from __future__ import annotations

import math
import queue
import sys
import threading
import wave
from contextlib import ExitStack
from pathlib import Path

import numpy as np


SAMPLE_RATE = 16_000


def validate_wav(reader: wave.Wave_read) -> None:
    if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) != (
        SAMPLE_RATE, 1, 2
    ) or reader.getcomptype() != "NONE":
        raise ValueError("WAV must be uncompressed 16000 Hz mono PCM16")


def wav_summary(path: Path) -> str:
    samples = clipped = peak = 0
    square_sum = 0.0
    with wave.open(str(path), "rb") as reader:
        validate_wav(reader)
        while pcm := reader.readframes(SAMPLE_RATE):
            signal = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
            samples += signal.size
            square_sum += float(np.dot(signal, signal))
            peak = max(peak, int(np.max(np.abs(signal))))
            clipped += int(np.count_nonzero((signal == -32768) | (signal == 32767)))
        if samples != reader.getnframes():
            raise ValueError(f"Truncated WAV data: {path}")
    rms = math.sqrt(square_sum / samples) if samples else 0.0
    clipping = 100 * clipped / samples if samples else 0.0
    return (
        f"{path} duration={samples / SAMPLE_RATE:.3f}s samples={samples} "
        f"rms_pcm={rms:.2f} peak_pcm={peak} clipping={clipping:.4f}%"
    )


class StopWavCapture:
    """Write both taps on a worker with bounded, best-effort buffering."""

    def __init__(self, directory: Path, *, include_vosk: bool = True, stop_name: str = "vosk") -> None:
        if sys.byteorder != "little":
            raise ValueError("Exact Vosk PCM capture requires a little-endian host")
        directory.mkdir(mode=0o700)
        self._stop_name = stop_name
        names = ("mic", stop_name) if include_vosk else ("mic",)
        self.paths = {name: directory / f"{name}.wav" for name in names}
        self.dropped_samples = dict.fromkeys(self.paths, 0)
        self._queue: queue.Queue[tuple[str, np.ndarray | bytes]] = queue.Queue(
            maxsize=500
        )
        self._finished = threading.Event()
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._write, name="stop-wav-writer")
        self._thread.start()

    def record_mic(self, pcm: np.ndarray) -> None:
        self._enqueue("mic", pcm, pcm.size)

    def record_vosk(self, pcm: bytes) -> None:
        self._enqueue(self._stop_name, pcm, len(pcm) // 2)

    def _enqueue(self, name: str, pcm: np.ndarray | bytes, samples: int) -> None:
        try:
            self._queue.put_nowait((name, pcm))
        except queue.Full:
            self.dropped_samples[name] += samples

    def _write(self) -> None:
        try:
            with ExitStack() as stack:
                writers = {}
                for name, path in self.paths.items():
                    file = stack.enter_context(path.open("xb"))
                    writer = stack.enter_context(wave.open(file, "wb"))
                    writer.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
                    writers[name] = writer
                while True:
                    try:
                        name, pcm = self._queue.get(timeout=0.1)
                    except queue.Empty:
                        if self._finished.is_set():
                            # Recheck after seeing the producer shutdown signal.
                            try:
                                name, pcm = self._queue.get_nowait()
                            except queue.Empty:
                                return
                        else:
                            continue
                    if isinstance(pcm, np.ndarray):
                        pcm = pcm.astype("<i2", copy=False).tobytes()
                    writers[name].writeframesraw(pcm)
        except (OSError, wave.Error, ValueError) as exc:
            self._error = exc

    def close(self) -> None:
        self._finished.set()
        self._thread.join()
        if self._error is not None:
            raise OSError(f"STOP WAV recording failed: {self._error}") from self._error
