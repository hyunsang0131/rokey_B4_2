import json
from unittest.mock import Mock

import numpy as np
import pytest

import main
import voice_core.stop_detector as stop_module
from voice_core.stop_audio import StopAudioPipeline, StopAudioUpdate
from voice_core.stop_detector import KO_FINAL_PROFILE, StopDetector, StopEventType
from voice_core.vad import SpeechSegment, VADUpdate


FRAME = np.zeros(320, dtype=np.int16)
STOP = "정지 정지 정지"


def timed(intervals=((0, 0.2), (0.3, 0.5), (0.6, 0.8))):
    return [
        {"word": "정지", "start": start, "end": end, "conf": 0.85}
        for start, end in intervals
    ]


def detector_for(text=STOP, words=None):
    mock = Mock()
    mock.AcceptWaveform.return_value = True
    mock.Result.return_value = json.dumps({"text": text, "result": words})
    mock.FinalResult.return_value = mock.Result.return_value
    mock.PartialResult.return_value = json.dumps({"partial": text, "partial_result": words})
    return StopDetector("/unused", recognizer=mock, profile=KO_FINAL_PROFILE), mock


def test_profile_uses_unrestricted_model_even_if_unk_exists(monkeypatch):
    model = Mock()
    model.vosk_model_find_word.return_value = 11
    recognizer = Mock()
    constructor = Mock(return_value=recognizer)
    monkeypatch.setattr(stop_module, "KaldiRecognizer", constructor)
    detector = StopDetector("/unused", model=model, profile=KO_FINAL_PROFILE)

    constructor.assert_called_once_with(model, 16000)
    assert "unrestricted" in detector.grammar_status
    assert detector.supported_phrases == (STOP, "그만 따라")
    recognizer.SetWords.assert_called_once_with(True)


def test_exact_timed_result_emits_stop_once_and_diagnostics(capsys):
    detector, _ = detector_for(words=timed())
    update = detector.process_frame(FRAME, "MOVING")
    assert update.event.event_type == StopEventType.STOP
    assert update.event.repeat_count == 3
    assert update.event.repeat_window_seconds == pytest.approx(0.8)
    assert update.adjacent_gaps_seconds == pytest.approx((0.1, 0.1))
    duplicate = detector.finalize("MOVING", vad_end=True)
    assert duplicate.event is None and duplicate.duplicate_blocked
    main._print_stop_update(update, True, "")
    log = capsys.readouterr().out
    assert "[STOP PROFILE]" in log and "'conf': 0.85" in log
    assert "tokens=['정지', '정지', '정지']" in log


@pytest.mark.parametrize("text", [
    "정지", "정지 정지", "정지 정지 정지 정지", "정지 정지 정지 라고 말해",
    "지금 정지 정지 정지", "정지 하지 마", "정지정지정지", "stop", "enough",
    "그만 따라 줘",
])
def test_profile_rejects_nonexact_text(text):
    detector, _ = detector_for(text, words=timed())
    update = detector.process_frame(FRAME, "POURING")
    assert update.event is None and not update.phrase_matched


@pytest.mark.parametrize(("words", "reason"), [
    (None, "separately timed"),
    (timed()[:2], "separately timed"),
    ([*timed()[:2], {"word": "정지", "start": 0.6}], "invalid"),
    ([*timed()[:2], {"word": "다른", "start": 0.6, "end": 0.8}], "in order"),
    (timed(((0, 0.2), (0.1, 0.3), (0.4, 0.6))), "overlap"),
    (timed(((0, 0.4), (0.6, 1), (1.2, 1.6))), "total time window"),
    (timed(((0, 0.1), (0.7, 0.8), (0.9, 1))), "adjacent gap"),
])
def test_profile_rejects_unverified_repeat_timing(words, reason):
    detector, _ = detector_for(words=words)
    update = detector.process_frame(FRAME, "IDLE")
    assert update.event is None and update.phrase_matched
    assert reason in update.reason


def test_exact_time_window_and_gap_boundaries_are_allowed():
    detector, _ = detector_for(words=timed(((0, 0.2), (0.7, 0.9), (1.1, 1.5))))

    assert detector.process_frame(FRAME, "IDLE").event.event_type == StopEventType.STOP


@pytest.mark.parametrize("operation", ["IDLE", "MOVING", "STOPPED", "POURING"])
@pytest.mark.parametrize("source", ["result", "vad_final"])
def test_stop_pour_state_gate_is_independent_of_repeat_timing(operation, source):
    detector, _ = detector_for("그만 따라")
    update = (
        detector.process_frame(FRAME, operation)
        if source == "result" else detector.finalize(operation, vad_end=True)
    )
    if operation == "POURING":
        assert update.event.event_type == StopEventType.STOP_POUR
    else:
        assert update.event is None and "not POURING" in update.reason


def test_only_normal_vad_end_can_finalize_pending_stop():
    detector, recognizer = detector_for(words=timed())
    recognizer.AcceptWaveform.return_value = False
    assert detector.process_frame(FRAME, "IDLE").event is None
    assert detector.finalize("IDLE").event is None

    detector.reset()
    vad = Mock()
    vad.process_frame.side_effect = [
        [VADUpdate(0.9, 0, None, 0)],
        [VADUpdate(0.1, None, SpeechSegment(0, 640, True, False), None)],
    ]
    pipeline = StopAudioPipeline(detector, vad=vad)
    first = pipeline.process_frame(FRAME, "IDLE", sample_index=0)
    assert all(update.event is None for update in first.stop_updates)
    ended = pipeline.process_frame(FRAME, "IDLE", sample_index=320)
    assert ended.stop_updates[-1].result_type == "final"
    assert ended.stop_updates[-1].event.event_type == StopEventType.STOP


def test_partial_words_and_results_do_not_accumulate_across_reset():
    detector, recognizer = detector_for("정지 정지")
    recognizer.AcceptWaveform.return_value = False
    assert detector.process_frame(FRAME, "IDLE").event is None
    detector.reset(sample_cursor=1000)
    recognizer.AcceptWaveform.return_value = True
    recognizer.Result.return_value = '{"text":"정지"}'
    assert detector.process_frame(FRAME, "IDLE", sample_index=1000).event is None
    recognizer.Result.return_value = json.dumps({"text": STOP, "result": timed()})
    assert detector.process_frame(FRAME, "IDLE").event.event_type == StopEventType.STOP


def test_stop_test_routes_profile_to_standalone_entry_point(monkeypatch):
    handler = Mock()
    monkeypatch.setattr(main, "test_stop_detector", handler)
    assert main.main(["stop-test", "--profile", "ko-final", "--vad", "--debug"]) == 0
    assert handler.call_args.kwargs["profile"] == KO_FINAL_PROFILE
    assert handler.call_args.kwargs["vad_enabled"] is True


def test_stop_test_prefers_stop_to_earlier_stop_pour_in_batch(monkeypatch, capsys):
    stop, _ = detector_for(words=timed())
    pour, _ = detector_for("그만 따라")
    updates = (pour.process_frame(FRAME, "POURING"), stop.process_frame(FRAME, "POURING"))
    pipeline = Mock()
    pipeline.process_frame.return_value = StopAudioUpdate(stop_updates=updates)
    audio = Mock()
    audio.overflowed.is_set.return_value = False
    audio.read_frame_with_index.side_effect = [(FRAME, 0), KeyboardInterrupt]
    monkeypatch.setattr(main, "StopDetector", lambda *args, **kwargs: stop)
    monkeypatch.setattr(main, "StopAudioPipeline", lambda *args, **kwargs: pipeline)
    monkeypatch.setattr(main, "_audio_settings", lambda *args: (audio, 16000, 320, "C270"))
    monkeypatch.setattr(main, "_start_stop_control_listener", lambda: None)

    assert main.main(["stop-test", "--profile", "ko-final", "--operation", "pouring"]) == 0

    output = capsys.readouterr().out
    assert "[STOP EVENT] type=STOP matched=" in output
    assert "[STOP EVENT] type=STOP_POUR" not in output
