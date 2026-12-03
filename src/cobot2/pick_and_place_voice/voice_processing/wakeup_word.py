"""로컬 Vosk 모델로 한국어 호출어를 감지한다."""

import json
import os
from collections import deque
from math import ceil

import numpy as np
import sounddevice as sd

from voice_processing.audio_device import resolve_input_device

DEFAULT_RECOVERY_MODEL_PATH = "/data/models/vosk/vosk-model-small-en-us-0.15"
DEFAULT_MODEL_PATH = "/data/models/vosk/vosk-model-small-ko-0.22"
SAMPLE_RATE = 16000
FRAME = 1280
END_SILENCE_FRAMES = 4


class WakeupWord:
    def __init__(self):
        from vosk import KaldiRecognizer, Model

        from voice_processing.jarvis_recovery import JarvisRecovery, MAX_AUDIO_SECONDS, is_jarvis_pronunciation

        path = os.path.expanduser(os.environ.get("VOICE_WAKE_MODEL_PATH") or DEFAULT_MODEL_PATH)
        self.model = Model(path)
        self.recognizer = KaldiRecognizer(self.model, SAMPLE_RATE)
        recovery_path = os.path.expanduser(os.environ.get("VOICE_WAKE_RECOVERY_MODEL_PATH") or DEFAULT_RECOVERY_MODEL_PATH)
        self.is_jarvis_pronunciation = is_jarvis_pronunciation
        self.recovery = JarvisRecovery(self.model, recovery_path, SAMPLE_RATE)
        self.audio = deque(maxlen=ceil(MAX_AUDIO_SECONDS * SAMPLE_RATE / FRAME))
        self.stream = None
        self.peak_rms = 0.0
        self.quiet_frames = 0

    def _reset_audio(self):
        self.recognizer.Reset()
        self.audio.clear()
        self.peak_rms = 0.0
        self.quiet_frames = 0

    def is_wakeup(self):
        audio_chunk, overflowed = self.stream.read(FRAME)
        if overflowed:
            self._reset_audio()
            return False
        pcm = bytes(audio_chunk)
        self.audio.append(pcm)
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        rms = float(np.sqrt(np.mean(samples ** 2)))
        if rms > max(48.0, self.peak_rms * 0.1):
            self.peak_rms = max(self.peak_rms, rms)
            self.quiet_frames = 0
        elif self.peak_rms:
            self.quiet_frames += 1
        complete = self.recognizer.AcceptWaveform(pcm)
        if not complete and self.quiet_frames < END_SILENCE_FRAMES:
            return False
        result = self.recognizer.Result() if complete else self.recognizer.FinalResult()
        text = json.loads(result).get("text", "")
        matched = self.is_jarvis_pronunciation(text) or self.recovery.matches(b"".join(self.audio))
        self._reset_audio()
        return matched

    def open(self):
        self._reset_audio()
        stream = sd.RawInputStream(
            samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=FRAME,
            device=resolve_input_device(),
        )
        try:
            stream.start()
        except Exception:
            stream.close()
            raise
        self.stream = stream

    def close(self):
        if self.stream is not None:
            stream, self.stream = self.stream, None
            stream.close()
