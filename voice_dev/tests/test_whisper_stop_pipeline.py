from threading import Event
from types import SimpleNamespace
import time

import numpy as np
import pytest

from voice_core import whisper_stop_pipeline as module
from voice_core.stop_detector import StopDetectorError, StopEventType
from whisper_stop_test import Utterance, Word


@pytest.fixture
def pipeline(monkeypatch):
    class Segmenter:
        def __init__(self, config, tail):
            assert tail == 150
            self.pipeline = SimpleNamespace(sample_cursor=0, pre_roll_samples=8000)

        def reset(self, sample):
            self.pipeline.sample_cursor = sample

        def feed(self, frame, sample):
            end = sample + len(frame)
            self.pipeline.sample_cursor = end
            return Utterance(bytes(frame), sample, end, sample, end, True)

    monkeypatch.setattr(module, "Segmenter", Segmenter)
    return module.WhisperStopPipeline({"vad": {"padding_ms": 200}}, model=object())


def wait_for_result(pipeline, state):
    deadline = time.monotonic() + 2
    while pipeline.pending and time.monotonic() < deadline:
        if event := pipeline.poll(state):
            return event
        time.sleep(.001)
    assert not pipeline.pending


@pytest.mark.parametrize(("text", "state", "expected"), [
    ("정지 정지 정지", "IDLE", StopEventType.STOP),
    ("정지 정지 정지", "POURING", StopEventType.STOP),
    ("정지", "MOVING", StopEventType.STOP),
    ("지금 멈춰", "POURING", StopEventType.STOP),
    ("멈춰", "MOVING", StopEventType.STOP),
    ("지금 멈추지 마", "MOVING", None),
    ("일시정지", "IDLE", StopEventType.STOP),
    ("정지하지 마", "MOVING", None),
    ("정지 상태입니다", "MOVING", None),
    ("정지정지 정지", "MOVING", StopEventType.STOP),
    ("정지 정지", "MOVING", StopEventType.STOP),
    ("정지정지 정지 정지", "MOVING", StopEventType.STOP),
    ("정지정지정지정지", "POURING", StopEventType.STOP),
    ("정지 정지 하지 마", "MOVING", None),
    ("전지정지", "MOVING", StopEventType.STOP),
    ("정지 통지", "POURING", StopEventType.STOP),
    ("전지정지", "IDLE", None),
    ("경지 전문지", "MOVING", None),
    ("전지 정지하지 마", "MOVING", None),
    ("그만 따라", "IDLE", None),
    ("그만 따라", "POURING", StopEventType.STOP_POUR),
    ("정지 정지 정지", "STOPPED", None),
])
def test_worker_uses_exact_timing_and_operation_policy(monkeypatch, pipeline, text, state, expected):
    def fake_transcribe(model, utterance):
        words = [Word(word, .2 * i, .2 * i + .15, .9) for i, word in enumerate(text.split())]
        return text, words, .01, []

    monkeypatch.setattr(module, "transcribe", fake_transcribe)
    pipeline.start()
    frame = np.zeros(320, np.int16)
    try:
        pipeline.process_frame(frame, state, 0)
        event = wait_for_result(pipeline, state)
        assert (event.event_type if event else None) == expected
        if event:
            assert event.audio_sample_index == 320
            pipeline.process_frame(frame, state, 320)
            assert not pipeline.pending
            assert pipeline.poll(state) is None
            pipeline.reset(960)
            assert pipeline.sample_cursor == 960
            pipeline.process_frame(frame, state, 960)
            assert wait_for_result(pipeline, state).audio_sample_index == 1280
    finally:
        pipeline.close()


def test_reset_discards_inflight_result_and_bounds_backlog(monkeypatch, pipeline):
    started, resume = Event(), Event()

    def blocked_transcribe(model, utterance):
        started.set()
        assert resume.wait(2)
        return "정지 정지 정지", [Word("정지", i * .2, i * .2 + .15, .9) for i in range(3)], .01, []

    monkeypatch.setattr(module, "transcribe", blocked_transcribe)
    pipeline.start()
    frame = np.zeros(320, np.int16)
    try:
        pipeline.process_frame(frame, "IDLE", 0)
        assert started.wait(2)
        pipeline.process_frame(frame, "IDLE", 320)
        pipeline.process_frame(frame, "IDLE", 640)
        with pytest.raises(StopDetectorError, match="queue full"):
            pipeline.process_frame(frame, "IDLE", 960)
        pipeline.reset(1600)
        resume.set()
        pipeline.process_frame(frame, "IDLE", 1600)
        assert wait_for_result(pipeline, "IDLE").audio_sample_index == 1920
    finally:
        resume.set()
        pipeline.close()


def test_full_stop_precedes_pour_stop_when_both_results_are_ready(pipeline):
    from whisper_stop_test import Job

    now = time.monotonic()
    for offset, text in ((0, "그만 따라"), (320, "정지 정지 정지")):
        u = Utterance(bytes(640), offset, offset + 320, offset, offset + 320, True)
        words = [Word(word, .2 * i, .2 * i + .15, .9) for i, word in enumerate(text.split())]
        pipeline._pending.append(now)
        pipeline._results.put_nowait((Job(0, u, now), (text, words, .01, []), now))
    assert pipeline.poll("POURING").event_type == StopEventType.STOP
    assert not pipeline.pending


def test_near_stop_interrupts_playback_while_idle(pipeline):
    from whisper_stop_test import Job

    now = time.monotonic()
    utterance = Utterance(bytes(640), 0, 320, 0, 320, True)
    transcription = ("전지정지", [Word("전지정지", 0.1, 0.6, 0.9)], 0.01, [])
    pipeline._pending.append(now)
    pipeline._results.put_nowait((Job(0, utterance, now), transcription, now))

    event = pipeline.poll("IDLE", playback_active=True)

    assert event.event_type == StopEventType.STOP
    assert event.repeat_count == 2


def test_exact_short_stop_has_no_repetition_window_during_playback(pipeline):
    from whisper_stop_test import Job

    now = time.monotonic()
    utterance = Utterance(bytes(640), 0, 320, 0, 320, True)
    words = [Word("지금", 0.1, 0.8, 0.9), Word("멈춰", 0.9, 1.8, 0.9)]
    pipeline._pending.append(now)
    pipeline._results.put_nowait((Job(0, utterance, now), ("지금 멈춰", words, 0.01, []), now))

    assert pipeline.poll("IDLE", playback_active=True).event_type == StopEventType.STOP


def test_pending_inference_deadline_fails_closed(pipeline, monkeypatch):
    monkeypatch.setattr(module.time, "monotonic", lambda: 7)
    pipeline._pending.append(1)
    with pytest.raises(StopDetectorError, match="inference deadline"):
        pipeline.poll("IDLE")
