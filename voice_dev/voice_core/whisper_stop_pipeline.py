"""Opt-in local Whisper STOP for the mock voice application."""
from collections import deque
import queue
import threading
import time
from uuid import uuid4

from whisper_stop_test import (
    MODEL, SAMPLE_RATE, Job, Segmenter, drain, evaluate, event_for, transcribe,
)

from .whisper_stop_process import LocalWhisperProcess
from .stop_audio import StopAudioUpdate
from .stop_detector import (
    StopDetectorError, StopEvent, StopEventType, korean_stop_repeat_count, normalize_stop_text,
)


_INFERENCE_DEADLINE_SECONDS = 5.0
STOP_ENDPOINT_MS = 350
SHORT_STOP_PHRASES = ("정지", "멈춰", "지금 멈춰", "잠깐 멈춰", "일시 정지")
_SHORT_STOP_KEYS = frozenset(phrase.replace(" ", "") for phrase in SHORT_STOP_PHRASES)


def is_exact_korean_stop(text: str) -> bool:
    compact = normalize_stop_text(text).replace(" ", "")
    return compact in _SHORT_STOP_KEYS or korean_stop_repeat_count(compact) >= 2


class WhisperStopPipeline:
    grammar_status = "local ASR, strict completed phrase and word timing"
    supported_phrases = ("정지 2회 이상 연속", "그만 따라", *SHORT_STOP_PHRASES)
    unsupported_phrases = ()
    word_timing_supported = True

    def __init__(self, config, *, model_path=MODEL, model=None):
        # Segmenter tail is measured from the padded endpoint. Keep the
        # configured padding inside the total STOP silence interval.
        padding_ms = config["vad"]["padding_ms"]
        if not 0 <= padding_ms < STOP_ENDPOINT_MS:
            raise ValueError(f"experimental Korean STOP requires VAD padding below {STOP_ENDPOINT_MS} ms")
        self._segmenter = Segmenter(config, STOP_ENDPOINT_MS - padding_ms)
        self.pre_roll_samples = self._segmenter.pipeline.pre_roll_samples
        self._model_path = model_path
        self._model = model
        self._process = None
        self._pending = deque()
        self._padding_seconds = padding_ms / 1000
        self._jobs = queue.Queue(maxsize=2)
        self._results = queue.Queue(maxsize=2)
        self._closed = threading.Event()
        self._worker = None
        self._generation = 0
        self.pcm_observer = None
        self._diagnostic_sample = 0
        self._accepted = False
        self._expected_sample = 0

    @property
    def sample_cursor(self):
        return self._segmenter.pipeline.sample_cursor

    def reset(self, sample_cursor=None):
        self._generation += 1
        self._accepted = False
        self._pending.clear()
        for items in (self._jobs, self._results):
            for _ in drain(items):
                pass
        cursor = self.sample_cursor if sample_cursor is None else sample_cursor
        self._segmenter.reset(cursor)
        self._expected_sample = cursor

    def start(self):
        if self._worker is not None:
            return
        if self._model is None:
            self._process = LocalWhisperProcess(self._model_path)
        self._worker = threading.Thread(target=self._run, name="whisper-stop")
        self._worker.start()

    def _run(self):
        while not self._closed.is_set():
            try:
                job = self._jobs.get(timeout=.1)
            except queue.Empty:
                continue
            started = time.monotonic()
            try:
                result = (self._process.decode(job.utterance) if self._process is not None
                          else transcribe(self._model, job.utterance))
            except Exception as exc:
                result = exc
            while not self._closed.is_set():
                try:
                    self._results.put((job, result, started), timeout=.1)
                    break
                except queue.Full:
                    continue

    def process_frame(self, frame, operation_context, sample_index):
        expected = self._expected_sample
        if sample_index < expected:
            return StopAudioUpdate(duplicate_frame=True)
        gap = sample_index - expected
        if gap:
            self.reset(sample_index)
        self._expected_sample = sample_index + len(frame)
        utterance = self._segmenter.feed(frame, sample_index)
        if not utterance or not utterance.vad_valid or self._accepted or operation_context == "STOPPED":
            return StopAudioUpdate(gap_samples=gap)
        if self._worker is None:
            raise StopDetectorError("experimental Korean STOP worker not started")
        queued = time.monotonic()
        try:
            self._jobs.put_nowait(Job(self._generation, utterance, queued))
        except queue.Full as exc:
            raise StopDetectorError("experimental Korean STOP inference queue full") from exc
        self._pending.append(queued)
        if self.pcm_observer is not None:
            first = self._diagnostic_sample
            self._diagnostic_sample += len(utterance.pcm) // 2
            self.pcm_observer(utterance.pcm)
            print(f"[STOP PCM] concatenated_range={first}:{self._diagnostic_sample} "
                  f"mic_range={utterance.feed_start}:{utterance.feed_end}")
        return StopAudioUpdate(gap_samples=gap, speech_ended_sample=utterance.speech_end)

    @property
    def pending(self):
        return bool(self._pending)

    def poll(self, operation_context, *, playback_active=False):
        selected = None
        for job, result, started in drain(self._results):
            if job.generation != self._generation or self._accepted:
                continue
            self._pending.popleft()
            if time.monotonic() - job.queued_at > _INFERENCE_DEADLINE_SECONDS:
                raise StopDetectorError("experimental Korean STOP decoder missed its inference deadline")
            if isinstance(result, Exception):
                raise StopDetectorError("experimental Korean STOP inference failed") from result
            text, words, inference, _ = result
            decision_started = time.monotonic()
            verdict = evaluate(text, words, 1.5, compact=True, short_stop_phrases=SHORT_STOP_PHRASES,
                               allow_stop_repeats=True,
                               allow_near_stop=playback_active or operation_context in {"MOVING", "POURING"})
            event = event_for(verdict, operation_context)
            now = time.monotonic()
            wait = started - job.queued_at
            u = job.utterance
            vad_end = (u.feed_end - u.speech_end) / SAMPLE_RATE + self._padding_seconds
            delay = vad_end + now - job.queued_at
            print(f"[KO STOP] samples={u.speech_start}:{u.speech_end} text={text!r} "
                  f"reason={verdict['reason']!r} state={operation_context} event={event} queue_wait={wait:.3f}s "
                  f"vad_end_wait={vad_end:.3f}s inference={inference:.3f}s "
                  f"verdict_ms={(now-decision_started)*1000:.3f} speech_end_to_result_estimate={delay:.3f}s "
                  f"backlog={self._jobs.qsize()}")
            if event is not None:
                selected = StopEvent(
                    str(uuid4()), StopEventType(event), "local_whisper_experimental",
                    text, verdict["phrase"], "strict-final", u.feed_end,
                    now, 0, operation_context, None, delay, inference,
                    repeat_count=korean_stop_repeat_count(verdict["phrase"]) or 1,
                    repeat_window_seconds=verdict["duration"],
                    repeat_timing_source="word_timestamps" if event == "STOP" else None,
                )
                if selected.event_type == StopEventType.STOP:
                    break
        if selected is not None:
            self.reset()
            self._accepted = True
            return selected
        if self._pending and time.monotonic() - self._pending[0] > _INFERENCE_DEADLINE_SECONDS:
            raise StopDetectorError("experimental Korean STOP decoder missed its inference deadline")
        return None

    def close(self):
        self._closed.set()
        if self._process is not None:
            self._process.close()
        if self._worker is not None:
            self._worker.join()
        if self._process is not None:
            self._process.process.stdin.close()
            self._process.process.stdout.close()
