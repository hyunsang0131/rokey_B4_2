import io
import wave

import numpy as np
import pytest

from whisper_stop_test import (
    POUR,
    STOP,
    IndexedWav,
    MockState,
    Segmenter,
    Word,
    evaluate,
)
from voice_core.vad import SpeechSegment, VADUpdate


def timed_words(last=1.2, middle=0.5):
    return [Word("정지", 0.1, 0.4, 0.9), Word("정지", middle, middle + 0.1, 0.8),
            Word("정지", max(0.7, middle + 0.1), last, 0.7)]


@pytest.mark.parametrize("text", ["정지 정지 정지", "정지정지 정지", "정지정지정지", "정지, 정지, 정지."])
def test_normalized_stop_matches(text):
    verdict = evaluate(text, timed_words(), 1.5, True)
    assert verdict["phrase"] == STOP
    assert verdict["timing_ok"]


@pytest.mark.parametrize("text", ["그만 따라", "그만따라", "그만 따라."])
def test_pour_only_when_pouring(text):
    verdict = evaluate(text, [], 1.5, True)
    assert verdict["phrase"] == POUR
    for state in ("IDLE", "MOVING", "STOPPED"):
        assert MockState(state).apply(0, verdict) is None
    mock = MockState("POURING")
    assert mock.apply(0, verdict) == "STOP_POUR"
    assert mock.state == "IDLE"


@pytest.mark.parametrize("text", [
    "정지", "정지 정지", "정지 정지 정지 정지", "정지 정지 정지라고 말해",
    "정지하지 마", "그만 따라 줘", "지금 그만 따라", "STOP",
])
def test_unrelated_full_utterance_is_rejected(text):
    assert evaluate(text, timed_words(), 2.5, True)["phrase"] is None


def test_compound_transcript_does_not_supply_missing_word_timings():
    words = [Word("정지정지", 0, 0.7, 0.9), Word("정지", 0.7, 1.1, 0.9)]
    assert evaluate("정지정지 정지", words, 2.5, False)["phrase"] is None
    verdict = evaluate("정지정지 정지", words, 2.5, True)
    assert verdict["phrase"] == STOP
    assert verdict["timing_ok"] is False
    assert "separately timed" in verdict["reason"]


def test_time_window_and_adjacency_are_independent():
    words = timed_words(last=2.1)
    assert evaluate(STOP, words, 1.5, True)["reason"] == "total window exceeded"
    assert evaluate(STOP, words, 2, True)["timing_ok"]
    assert evaluate(STOP, timed_words(middle=0.91), 2.5, True)["reason"] == "adjacent gap exceeded"
    assert evaluate(STOP, timed_words(middle=0.3), 2.5, True)["reason"].startswith("overlapping")


def test_release_fences_old_results_and_stop_latches():
    mock = MockState("MOVING")
    verdict = evaluate(STOP, timed_words(), 1.5, True)
    assert mock.apply(0, verdict) == "STOP"
    assert mock.state == "STOPPED"
    assert mock.apply(mock.generation, verdict) is None
    pre_release = mock.generation
    mock.invalidate("IDLE")
    assert mock.apply(pre_release, verdict) is None
    assert mock.apply(mock.generation, verdict) == "STOP"


def test_indexed_wav_keeps_sample_offsets_when_audio_is_missing():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        wav = IndexedWav(writer)
        wav.write(np.array([2, 3], dtype=np.int16), 2)
        wav.fill_to(6)
        assert wav.missing == 4
    buffer.seek(0)
    with wave.open(buffer, "rb") as reader:
        assert np.frombuffer(reader.readframes(6), "<i2").tolist() == [0, 0, 2, 3, 0, 0]


def test_segmenter_keeps_original_indices_and_resets_after_gap(monkeypatch):
    class FakeVad:
        def __init__(self, *args, **kwargs):
            self.sample_cursor = 0

        def reset(self, sample_cursor):
            self.sample_cursor = sample_cursor

        def process_frame(self, frame):
            start = self.sample_cursor
            self.sample_cursor += frame.size
            if start in (320, 1600):
                return [VADUpdate(0.9, start, None, start)]
            if start == 1920:
                return [VADUpdate(0.1, None, SpeechSegment(1600, 1920, True, False), None)]
            return []

    monkeypatch.setattr("whisper_stop_test.SileroVAD", FakeVad)
    config = {"vad": dict(model_path="", threshold=.5, padding_ms=200,
                          minimum_speech_ms=300, maximum_command_seconds=15),
              "stop": {"pre_roll_ms": 500}}
    segmenter = Segmenter(config, 600)
    for index in (0, 320, 1600):
        frame = np.full(320, index, dtype=np.int16)
        assert segmenter.feed(frame, index) is None
    utterance = segmenter.feed(np.full(320, 1920, dtype=np.int16), 1920)
    assert (utterance.feed_start, utterance.feed_end, utterance.speech_start, utterance.speech_end) == (
        1600, 2240, 1600, 1920,
    )
    assert np.frombuffer(utterance.pcm, "<i2").tolist() == [1600] * 320 + [1920] * 320


def test_inflight_transcription_from_before_release_is_discarded(monkeypatch):
    import queue
    import threading
    import time

    from whisper_stop_test import Job, Utterance, inference_worker

    ready, proceed, closed = (threading.Event() for _ in range(3))
    jobs, results = queue.Queue(1), queue.Queue(1)

    def fake_transcribe(model, utterance):
        ready.set()
        assert proceed.wait(2)
        return STOP, timed_words(), 0.1, []

    monkeypatch.setattr("whisper_stop_test.transcribe", fake_transcribe)
    mock = MockState("IDLE")
    utterance = Utterance(b"", 0, 0, 0, 0, True)
    jobs.put(Job(mock.generation, utterance, time.monotonic()))
    worker = threading.Thread(target=inference_worker, args=(None, jobs, results, closed))
    worker.start()
    try:
        assert ready.wait(2)
        mock.invalidate("STOPPED")
        mock.invalidate("IDLE")
        proceed.set()
        job, transcript, _ = results.get(timeout=2)
        assert mock.apply(job.generation, evaluate(*transcript[:2], 1.5, True)) is None
        assert mock.state == "IDLE"
    finally:
        proceed.set()
        closed.set()
        worker.join(timeout=2)
    assert not worker.is_alive()


def test_strict_repetition_does_not_accept_negated_text():
    from whisper_stop_test import Word, evaluate, event_for

    words = [Word("정지", i * .25, i * .25 + .18, .9) for i in range(3)]
    verdict = evaluate("정지 정지 정지 하지 마", words, 1.5, compact=True)
    assert event_for(verdict, "IDLE") is None
