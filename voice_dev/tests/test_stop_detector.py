import json
from pathlib import Path

import numpy as np
import pytest

from voice_core.stop_detector import (
    OperationState,
    StopDetector,
    StopEventType,
    normalize_stop_text,
)
import voice_core.stop_detector as stop_detector_module

MODEL_PATH = Path("/data/models/vosk/vosk-model-small-ko-0.22")


class ScriptedRecognizer:
    def __init__(self, results):
        self.results = iter(results)
        self.current = ("partial", "")
        self.reset_count = 0
        self.partial_words_enabled = False
        self.words_enabled = False

    def AcceptWaveform(self, audio):
        assert isinstance(audio, bytes)
        self.current = next(self.results)
        return self.current[0] == "result"

    def PartialResult(self):
        return json.dumps({"partial": self.current[1]}, ensure_ascii=False)

    def Result(self):
        return json.dumps({"text": self.current[1]}, ensure_ascii=False)

    def FinalResult(self):
        return json.dumps({"text": ""}, ensure_ascii=False)

    def Reset(self):
        self.reset_count += 1

    def SetPartialWords(self, enabled):
        self.partial_words_enabled = enabled

    def SetWords(self, enabled):
        self.words_enabled = enabled


def _detector(results, mode="partial", stability_ms=200, **kwargs):
    return StopDetector(
        "/unused/model",
        detection_mode=mode,
        stability_ms=stability_ms,
        recognizer=ScriptedRecognizer(results),
        **kwargs,
    )


def _frame():
    return np.zeros(320, dtype=np.int16)


@pytest.mark.parametrize(
    ("text", "expected_type", "operation"),
    [
        ("멈춰", StopEventType.STOP, OperationState.IDLE.value),
        ("멈춰줘", StopEventType.STOP, OperationState.MOVING.value),
        ("멈춰 줘.", StopEventType.STOP, OperationState.STOPPED.value),
        ("스톱!", StopEventType.STOP, OperationState.POURING.value),
        ("정지", StopEventType.STOP, OperationState.IDLE.value),
        ("정지해.", StopEventType.STOP, OperationState.MOVING.value),
        ("그만 따라줘", StopEventType.STOP_POUR, OperationState.POURING.value),
        ("그만 따라 줘.", StopEventType.STOP_POUR, OperationState.POURING.value),
        ("그만 따라", StopEventType.STOP_POUR, OperationState.POURING.value),
        ("거기까지!", StopEventType.STOP_POUR, OperationState.POURING.value),
    ],
)
def test_exact_supported_stop_phrases_emit_expected_event(
    text,
    expected_type,
    operation,
):
    detector = _detector([("partial", text)])

    update = detector.process_frame(_frame(), operation, now=10.0)

    assert update.event is not None
    assert update.event.event_type == expected_type
    assert update.event.matched_phrase
    assert update.event.source == "local_voice"
    assert update.event.detection_latency_ms == 0.0
    assert update.event.speech_end_to_event_seconds is None
    assert update.event.frame_processing_seconds >= 0


@pytest.mark.parametrize(
    "operation",
    [OperationState.IDLE.value, OperationState.MOVING.value, OperationState.STOPPED.value],
)
def test_stop_pour_is_ignored_outside_pouring(operation):
    detector = _detector([("partial", "그만 따라줘")])

    update = detector.process_frame(_frame(), operation, now=10.0)

    assert update.event is None
    assert "not POURING" in update.reason


@pytest.mark.parametrize(
    "text",
    [
        "멈추지 마",
        "정지하면 안 돼",
        "스톱이라는 단어가 있어",
        "그만 따라주면 안 돼",
        "물이 충분해 보인다",
        "아직 그만하면 안 돼",
        "손을 멈춰",
        "더 안 따라도 돼요",
    ],
)
def test_non_exact_mentions_and_negative_sentences_do_not_match(text):
    detector = _detector([("partial", text)])

    update = detector.process_frame(_frame(), OperationState.POURING.value)

    assert update.event is None
    assert update.candidate_phrase is None


def test_unknown_token_is_not_treated_as_a_stop_command():
    detector = _detector([("partial", "[unk]")])

    update = detector.process_frame(_frame(), OperationState.MOVING.value)

    assert update.event is None
    assert update.candidate_phrase is None


def test_stable_mode_requires_candidate_duration():
    detector = _detector(
        [("partial", "멈춰"), ("partial", "멈춰")],
        mode="stable",
        stability_ms=100,
    )

    first = detector.process_frame(_frame(), OperationState.IDLE.value, now=1.0)
    second = detector.process_frame(_frame(), OperationState.IDLE.value, now=1.1)

    assert first.event is None
    assert first.candidate_started
    assert second.event is not None
    assert second.event.detection_latency_ms == pytest.approx(100)


def test_partial_mode_emits_immediately_for_exact_partial_result():
    detector = _detector(
        [("partial", "stop")],
        mode="partial",
        model_language="en",
    )

    update = detector.process_frame(_frame(), OperationState.MOVING.value, now=1.0)

    assert update.result_type == "partial"
    assert update.event is not None
    assert update.event.event_type == StopEventType.STOP
    assert update.event.detection_latency_ms == 0.0


@pytest.mark.parametrize("mode", ["partial", "stable"])
def test_non_final_modes_accept_exact_completed_result_as_fallback(mode):
    detector = _detector(
        [("result", "stop")],
        mode=mode,
        stability_ms=300,
        model_language="en",
    )

    update = detector.process_frame(_frame(), OperationState.MOVING.value, now=2.0)

    assert update.result_type == "result"
    assert update.event is not None
    assert update.event.event_type == StopEventType.STOP
    assert update.event.recognition_mode == mode
    assert update.event.detection_latency_ms == 0.0
    assert update.reason == "exact phrase accepted from Result fallback"


def test_stable_mode_emits_when_exact_partial_survives_configured_duration():
    detector = _detector(
        [("partial", "stop"), ("partial", "stop")],
        mode="stable",
        stability_ms=200,
        model_language="en",
    )

    first = detector.process_frame(_frame(), OperationState.MOVING.value, now=1.0)
    confirmed = detector.process_frame(
        _frame(),
        OperationState.MOVING.value,
        now=1.2,
    )

    assert first.event is None
    assert confirmed.event is not None
    assert confirmed.event.detection_latency_ms == pytest.approx(200)
    assert confirmed.result_type == "partial"


@pytest.mark.parametrize("mode", ["partial", "stable"])
@pytest.mark.parametrize("text", ["[unk] stop", "enough stop"])
def test_non_final_result_fallback_rejects_incomplete_or_nonexact_text(mode, text):
    detector = _detector(
        [("result", text)],
        mode=mode,
        model_language="en",
    )

    update = detector.process_frame(_frame(), OperationState.MOVING.value)

    assert update.event is None
    assert update.candidate_phrase is None


@pytest.mark.parametrize("mode", ["partial", "stable"])
def test_result_fallback_keeps_stop_pour_gated_to_pouring(mode):
    detector = _detector(
        [("result", "enough")],
        mode=mode,
        model_language="en",
    )

    ignored = detector.process_frame(_frame(), OperationState.MOVING.value)

    assert ignored.event is None
    assert "not POURING" in ignored.reason


@pytest.mark.parametrize("mode", ["partial", "stable"])
def test_result_fallback_accepts_stop_pour_only_while_pouring(mode):
    detector = _detector(
        [("result", "enough")],
        mode=mode,
        model_language="en",
    )

    accepted = detector.process_frame(_frame(), OperationState.POURING.value)

    assert accepted.event is not None
    assert accepted.event.event_type == StopEventType.STOP_POUR


def test_stable_candidate_is_cancelled_when_partial_text_changes():
    detector = _detector(
        [("partial", "멈춰"), ("partial", "정지")],
        mode="stable",
        stability_ms=300,
    )

    detector.process_frame(_frame(), OperationState.IDLE.value, now=1.0)
    changed = detector.process_frame(_frame(), OperationState.IDLE.value, now=1.1)

    assert changed.event is None
    assert changed.candidate_cancel_reason == "candidate changed from '멈춰'"


def test_final_mode_waits_for_result_and_reports_candidate_latency():
    detector = _detector(
        [("partial", "멈춰"), ("result", "멈춰")],
        mode="final",
        stability_ms=200,
    )

    partial = detector.process_frame(_frame(), OperationState.IDLE.value, now=2.0)
    final = detector.process_frame(_frame(), OperationState.IDLE.value, now=2.25)

    assert partial.event is None
    assert partial.reason == "waiting for utterance Result"
    assert final.event is not None
    assert final.event.detection_latency_ms == pytest.approx(250)
    assert final.event.recognition_mode == "final"


def test_an_emitted_event_is_not_cancelled_by_later_result_mismatch():
    detector = _detector(
        [("partial", "멈춰"), ("result", "멈추지 마")],
        mode="partial",
    )

    event_update = detector.process_frame(_frame(), OperationState.MOVING.value)
    result_update = detector.process_frame(_frame(), OperationState.MOVING.value)

    assert event_update.event is not None
    assert result_update.event is None
    assert result_update.candidate_cancel_reason is None
    assert result_update.reason == "event latched"


def test_one_event_per_utterance_and_separate_utterances_can_trigger_again():
    detector = _detector(
        [
            ("partial", "멈춰"),
            ("partial", "멈춰"),
            ("result", "멈춰"),
            ("partial", "멈춰"),
        ],
    )

    first = detector.process_frame(_frame(), OperationState.IDLE.value)
    duplicate = detector.process_frame(_frame(), OperationState.IDLE.value)
    boundary = detector.process_frame(_frame(), OperationState.IDLE.value)
    second_utterance = detector.process_frame(_frame(), OperationState.IDLE.value)

    assert first.event is not None
    assert duplicate.duplicate_blocked
    assert duplicate.event is None
    assert boundary.event is None
    assert second_utterance.event is not None


def test_korean_stop_recognizer_state_is_independent_between_instances():
    stop_detector = _detector([("partial", "멈춰")])
    ordinary_detector = _detector([("partial", "")])

    stop_update = stop_detector.process_frame(_frame(), OperationState.IDLE.value)
    ordinary_update = ordinary_detector.process_frame(
        _frame(),
        OperationState.IDLE.value,
    )

    assert stop_update.event is not None
    assert ordinary_update.event is None
    assert stop_detector._recognizer is not ordinary_detector._recognizer


def test_frame_sample_indices_are_monotonic_and_reset_preserves_cursor():
    detector = _detector([("partial", ""), ("partial", "")])

    first = detector.process_frame(_frame(), OperationState.IDLE.value)
    detector.reset()
    second = detector.process_frame(
        _frame(),
        OperationState.IDLE.value,
        sample_index=320,
    )

    assert first.audio_sample_index == 320
    assert second.audio_sample_index == 640
    assert detector.sample_cursor == 640
    assert detector._recognizer.reset_count == 1


def test_backward_sample_index_is_rejected():
    detector = _detector([("partial", ""), ("partial", "")])
    detector.process_frame(_frame(), OperationState.IDLE.value)

    with pytest.raises(ValueError, match="sample index가 역행"):
        detector.process_frame(
            _frame(),
            OperationState.IDLE.value,
            sample_index=0,
        )


def test_sample_gap_resets_pending_candidate_and_recognizer_state():
    detector = _detector(
        [("partial", "멈춰"), ("partial", "")],
        mode="stable",
        stability_ms=300,
    )
    detector.process_frame(_frame(), OperationState.IDLE.value, now=1.0)

    update = detector.process_frame(
        _frame(),
        OperationState.IDLE.value,
        now=1.1,
        sample_index=640,
    )

    assert update.candidate_phrase is None
    assert detector._recognizer.reset_count == 1
    assert detector.sample_cursor == 960


def test_installed_vocabulary_filters_unsupported_phrases():
    known_words = {
        "멈춰",
        "줘",
        "스톱",
        "정지",
        "정지해",
        "그만",
        "따라",
        "따라줘",
        "거기까지",
    }

    detector = _detector(
        [("partial", "멈춰")],
        word_lookup=lambda word: 1 if word in known_words else -1,
    )

    assert "멈춰" in detector.supported_phrases
    assert "멈춰줘" in detector.supported_phrases
    assert "그만 따라줘" in detector.supported_phrases
    assert "이제 그만" in detector.unsupported_phrases
    assert "충분해" in detector.unsupported_phrases


def test_normalization_removes_punctuation_but_preserves_word_order():
    assert normalize_stop_text(" 멈춰,   줘! ") == "멈춰 줘"
    assert normalize_stop_text("멈추지 마") != normalize_stop_text("멈춰")


@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("result_type", ["partial", "result", "vad_final"])
@pytest.mark.parametrize(
    ("word", "operation", "event_type"),
    [
        ("stop", "MOVING", StopEventType.STOP),
        ("enough", "POURING", StopEventType.STOP_POUR),
    ],
)
def test_single_english_mode_accepts_exact_variants(
    count, result_type, word, operation, event_type, monkeypatch
):
    text = " ".join([word] * count)
    recognizer = ScriptedRecognizer([(result_type, text)])
    monkeypatch.setattr(recognizer, "FinalResult", lambda: json.dumps({"text": text}))
    detector = StopDetector(
        "/unused/model",
        model_language="en",
        recognizer=recognizer,
        detection_mode="partial" if result_type == "partial" else "stable",
        repeat_count=1,
    )

    if result_type == "vad_final":
        update = detector.finalize(operation, now=1.0, vad_end=True)
    else:
        update = detector.process_frame(_frame(), operation, now=1.0)

    assert update.event is not None
    assert update.event.event_type == event_type
    assert update.event.matched_phrase == word
    assert update.event.recognized_text == text
    assert update.event.repeat_count == 1


@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("operation", ["IDLE", "MOVING", "STOPPED"])
def test_single_english_enough_variants_are_gated_outside_pouring(count, operation):
    text = " ".join(["enough"] * count)
    detector = _detector([("result", text)], mode="stable", model_language="en")

    update = detector.process_frame(_frame(), operation)

    assert update.event is None
    assert "not POURING" in update.reason


@pytest.mark.parametrize(
    "text",
    [
        "[unk] stop",
        "[unk] stop stop stop",
        "stop [unk]",
        "bring me water",
        "do not stop",
        "don't stop stop",
        "please stop stop now",
        "enough enough for me",
        "stop enough",
        "stop stop stop stop",
        "stopstop",
    ],
)
@pytest.mark.parametrize("result_type", ["partial", "result"])
def test_single_english_mode_rejects_nonexact_text(text, result_type):
    detector = _detector([(result_type, text)], model_language="en")

    update = detector.process_frame(_frame(), "POURING")

    assert update.event is None
    assert update.candidate_phrase is None


def test_single_english_repetition_respects_stability_and_utterance_deduplication():
    detector = _detector(
        [("partial", "stop stop")] * 3 + [("result", "stop stop stop")],
        mode="stable",
        model_language="en",
    )

    first = detector.process_frame(_frame(), "IDLE", now=1.0)
    stable = detector.process_frame(_frame(), "IDLE", now=1.2)
    duplicate = detector.process_frame(_frame(), "IDLE", now=1.3)
    result = detector.process_frame(_frame(), "IDLE", now=1.4)

    assert first.event is None
    assert stable.event is not None
    assert duplicate.event is result.event is None
    assert duplicate.duplicate_blocked and result.duplicate_blocked


def test_repeated_mode_uses_distinct_adjacent_word_positions_not_partial_repeats():
    detector = _detector(
        [("partial", "stop"), ("partial", "stop"), ("partial", "please stop stop now")],
        mode="partial",
        model_language="en",
        repeat_count=2,
    )

    first = detector.process_frame(_frame(), OperationState.IDLE.value)
    same_hypothesis = detector.process_frame(_frame(), OperationState.IDLE.value)
    repeated = detector.process_frame(_frame(), OperationState.IDLE.value)

    assert first.event is None
    assert same_hypothesis.event is None
    assert same_hypothesis.candidate_phrase is None
    assert repeated.event is not None
    assert repeated.event.matched_phrase == "stop ×2"
    assert repeated.event.repeat_count == 2
    assert repeated.event.repeat_timing_source == "partial_observation_estimate"


def test_repeated_korean_compact_spelling_is_normalized_without_fuzzy_matching():
    detector = _detector(
        [("partial", "정지정지")],
        mode="partial",
        repeat_count=2,
    )

    update = detector.process_frame(_frame(), OperationState.IDLE.value)

    assert update.event is not None
    assert update.event.matched_phrase == "정지 ×2"
    assert update.event.repeat_count == 2


def test_three_repeated_stop_words_meet_three_repeat_threshold():
    detector = _detector(
        [("partial", "멈춰 멈춰 멈춰")],
        mode="partial",
        repeat_count=3,
    )

    update = detector.process_frame(_frame(), OperationState.MOVING.value)

    assert update.event is not None
    assert update.event.matched_phrase == "멈춰 ×3"
    assert update.event.repeat_count == 3


def test_repeated_english_enough_maps_to_stop_pour_and_obeys_operation_state():
    detector = _detector(
        [("partial", "enough enough")],
        mode="partial",
        model_language="en",
        repeat_count=2,
    )

    ignored = detector.process_frame(_frame(), OperationState.MOVING.value)

    assert ignored.event is None
    assert "not POURING" in ignored.reason


def test_repeated_mode_rejects_nonadjacent_negatives_and_unknown_mixture():
    texts = [
        "do not stop",
        "stop [unk] stop",
        "enough to stop",
        "멈추지 마",
        "정지하면 안 돼",
    ]
    for language, text in (
        ("en", texts[0]),
        ("en", texts[1]),
        ("en", texts[2]),
        ("ko", texts[3]),
        ("ko", texts[4]),
    ):
        detector = _detector(
            [("partial", text)],
            mode="partial",
            model_language=language,
            repeat_count=2,
        )
        update = detector.process_frame(_frame(), OperationState.IDLE.value)
        assert update.event is None
        assert update.candidate_phrase is None


def test_repeated_mode_enforces_observed_1_5_second_window_as_an_estimate():
    results = [("partial", "stop")] * 77 + [("partial", "stop stop")]
    detector = _detector(
        results,
        mode="partial",
        model_language="en",
        repeat_count=2,
    )

    for _ in range(77):
        detector.process_frame(_frame(), OperationState.IDLE.value)
    update = detector.process_frame(_frame(), OperationState.IDLE.value)

    assert update.event is None
    assert update.reason == "repeated phrase exceeded time window"
    assert update.repeat_window_seconds > 1.5
    assert update.repeat_timing_source == "partial_observation_estimate"


def test_repeated_mode_uses_vosk_word_times_when_present():
    class TimedRecognizer(ScriptedRecognizer):
        def PartialResult(self):
            return json.dumps(
                {
                    "partial": "enough enough",
                    "partial_result": [
                        {"word": "enough", "start": 0.2, "end": 0.6},
                        {"word": "enough", "start": 0.7, "end": 1.1},
                    ],
                },
                ensure_ascii=False,
            )

    detector = StopDetector(
        "/unused/model",
        detection_mode="partial",
        model_language="en",
        repeat_count=2,
        recognizer=TimedRecognizer([("partial", "unused")]),
    )

    update = detector.process_frame(_frame(), OperationState.POURING.value)

    assert update.event is not None
    assert update.event.event_type == StopEventType.STOP_POUR
    assert update.event.repeat_window_seconds == pytest.approx(0.9)
    assert update.event.repeat_timing_source == "vosk_word_timing"


def test_repeated_mode_rejects_vosk_word_times_outside_window():
    class TimedRecognizer(ScriptedRecognizer):
        def PartialResult(self):
            return json.dumps(
                {
                    "partial": "stop stop",
                    "partial_result": [
                        {"word": "stop", "start": 0.1, "end": 0.3},
                        {"word": "stop", "start": 1.6, "end": 1.8},
                    ],
                },
                ensure_ascii=False,
            )

    detector = StopDetector(
        "/unused/model",
        detection_mode="partial",
        model_language="en",
        repeat_count=2,
        recognizer=TimedRecognizer([("partial", "unused")]),
    )

    update = detector.process_frame(_frame(), OperationState.IDLE.value)

    assert update.event is None
    assert update.reason == "repeated phrase exceeded time window"
    assert update.repeat_window_seconds == pytest.approx(1.7)
    assert update.repeat_timing_source == "vosk_word_timing"


def test_english_model_grammar_contains_supported_single_and_repeat_phrases(monkeypatch):
    class FakeModel:
        def vosk_model_find_word(self, word):
            return {"stop": 1, "enough": 2, "[unk]": 3}.get(word, -1)

    captured = {}

    class FakeRecognizer(ScriptedRecognizer):
        def __init__(self, *_args):
            del _args
            super().__init__([])

    def fake_recognizer(*args):
        captured["args"] = args
        return FakeRecognizer([])

    monkeypatch.setattr(stop_detector_module, "KaldiRecognizer", fake_recognizer)
    detector = StopDetector(
        "/unused/model",
        model_language="en",
        model=FakeModel(),
    )

    grammar = json.loads(captured["args"][2])
    assert grammar == [
        "stop",
        "stop stop",
        "stop stop stop",
        "enough",
        "enough enough",
        "enough enough enough",
        "[unk]",
    ]
    assert detector.grammar_status == "active with [unk]"
    assert detector.word_timing_supported


def test_english_model_without_unk_uses_unrestricted_recognizer(monkeypatch):
    class FakeModel:
        def vosk_model_find_word(self, word):
            return {"stop": 1, "enough": 2}.get(word, -1)

    captured = {}

    class FakeRecognizer(ScriptedRecognizer):
        def __init__(self, *_args):
            del _args
            super().__init__([])

    def fake_recognizer(*args):
        captured.setdefault("calls", []).append(args)
        return FakeRecognizer([])

    monkeypatch.setattr(stop_detector_module, "KaldiRecognizer", fake_recognizer)
    detector = StopDetector(
        "/unused/model",
        model_language="en",
        model=FakeModel(),
    )

    assert len(captured["calls"]) == 1
    assert len(captured["calls"][0]) == 2
    assert detector.grammar_status.startswith("not used")


def test_english_grammar_omits_a_missing_command_word_without_substitution(monkeypatch):
    class FakeModel:
        def vosk_model_find_word(self, word):
            return {"stop": 1, "[unk]": 3}.get(word, -1)

    captured = {}

    class FakeRecognizer(ScriptedRecognizer):
        def __init__(self, *_args):
            del _args
            super().__init__([])

    def fake_recognizer(*args):
        captured["args"] = args
        return FakeRecognizer([])

    monkeypatch.setattr(stop_detector_module, "KaldiRecognizer", fake_recognizer)
    detector = StopDetector(
        "/unused/model",
        model_language="en",
        model=FakeModel(),
    )

    grammar = json.loads(captured["args"][2])
    assert grammar == [
        "stop",
        "stop stop",
        "stop stop stop",
        "[unk]",
    ]
    assert detector.unsupported_phrases == ("enough",)


@pytest.mark.skipif(not MODEL_PATH.is_dir(), reason="installed Korean Vosk model unavailable")
def test_installed_korean_model_vocabulary_and_unk_behavior():
    detector = StopDetector(MODEL_PATH)

    assert detector.word_ids["멈춰"] >= 0
    assert detector.word_ids["멈춰줘"] == -1
    assert detector.word_ids["스톱"] >= 0
    assert detector.word_ids["정지해"] >= 0
    assert detector.word_ids["거기까지"] >= 0
    assert detector.word_ids["이제"] == -1
    assert detector.word_ids["충분해"] == -1
    assert detector.word_ids["따라도"] == -1
    assert detector.word_ids["넘치겠다"] == -1
    assert detector.word_ids["[unk]"] == -1
    assert detector.grammar_status.startswith("not used")
    assert detector.unsupported_phrases == (
        "이제 그만",
        "충분해",
        "더 안 따라도 돼",
        "넘치겠다",
    )
    silent_updates = [
        detector.process_frame(_frame(), OperationState.IDLE.value)
        for _ in range(10)
    ]
    assert all(update.event is None for update in silent_updates)


@pytest.mark.skipif(
    not Path("/data/models/vosk/vosk-model-small-en-us-0.15").is_dir(),
    reason="installed English Vosk model unavailable",
)
def test_installed_english_model_supports_stop_grammar_vocabulary():
    detector = StopDetector(
        "/data/models/vosk/vosk-model-small-en-us-0.15",
        model_language="en",
    )

    assert detector.word_ids["stop"] >= 0
    assert detector.word_ids["enough"] >= 0
    assert detector.word_ids["[unk]"] >= 0
    assert detector.grammar_status == "active with [unk]"
