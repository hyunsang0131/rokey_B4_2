import json

import numpy as np
import pytest

import voice_core.wake_detector as wake_detector_module
from voice_core.wake_detector import (
    ENGLISH_WAKE_PHRASE,
    WakeWordDetector,
    contains_exact_wake_phrase,
    match_wake_phrase,
    normalize_for_wake_match,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("자비스", True),
        ("자비스, 물", True),
        ("자비스!", True),
        ("로키야", False),
        ("헤이 로키", False),
        ("로키", False),
        ("자비스야", False),
        ("안녕하세요자비스", False),
    ],
)
def test_wake_phrase_requires_the_exact_expression(text, expected):
    assert contains_exact_wake_phrase(text) is expected


def test_normalization_only_removes_space_and_punctuation():
    assert normalize_for_wake_match("   자비스! ") == "자비스"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("jarvis", True),
        ("Jarvis!", True),
        ("hello rocky", False),
        ("hello rokey", False),
        ("hello rookie", False),
        ("loki", False),
        ("jarvisroad", False),
    ],
)
def test_english_wake_phrase_is_exact(text, expected):
    assert contains_exact_wake_phrase(text, ENGLISH_WAKE_PHRASE) is expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("jarvis", True),
        ("jarvis unk", True),
        ("jarvis jarvis", True),
        ("unk jarvis", False),
        ("unk jarvis unk", False),
        ("hello", False),
        ("rocky", False),
        ("hello rokey", False),
        ("hellorocky", False),
        ("jarvisroad", False),
    ],
)
def test_prefix_match_requires_exact_leading_tokens(text, expected):
    matched, prefix_matched, _ = match_wake_phrase(
        text,
        ENGLISH_WAKE_PHRASE,
        match_mode="prefix",
    )

    assert matched is expected
    assert prefix_matched is expected


def test_contains_match_preserves_match_after_leading_unknown():
    contains, prefix, _ = match_wake_phrase(
        "unk jarvis",
        ENGLISH_WAKE_PHRASE,
        match_mode="contains",
    )

    assert contains
    assert not prefix


class FakeRecognizer:
    def __init__(self, partial_results):
        self.partial_results = iter(partial_results)
        self.reset_count = 0

    def AcceptWaveform(self, _audio):
        return False

    def PartialResult(self):
        return json.dumps({"partial": next(self.partial_results)})

    def Reset(self):
        self.reset_count += 1


def test_detector_reports_only_once_until_reset():
    recognizer = FakeRecognizer(["자비스", "자비스"])
    detector = WakeWordDetector("unused", recognizer=recognizer)
    frame = np.zeros(320, dtype=np.int16)

    assert detector.process_frame(frame).recognized_text == "자비스"
    assert detector.process_frame(frame) is None

    detector.reset()
    assert recognizer.reset_count == 1
    assert detector.process_frame(frame).recognized_text == "자비스"


def test_english_detector_reports_english_phrase():
    recognizer = FakeRecognizer(["Jarvis!"])
    detector = WakeWordDetector(
        "unused",
        recognizer=recognizer,
        wake_phrase=ENGLISH_WAKE_PHRASE,
    )

    detection = detector.process_frame(np.zeros(320, dtype=np.int16))

    assert detection is not None
    assert detection.phrase == "jarvis"


class SequencedRecognizer:
    def __init__(self):
        self.results = iter(
            [
                (False, {"partial": "헬로"}),
                (True, {"text": "자비스"}),
            ]
        )
        self.current = None
        self.calls = []

    def AcceptWaveform(self, _audio):
        completed, self.current = next(self.results)
        return completed

    def PartialResult(self):
        self.calls.append("PartialResult")
        return json.dumps(self.current)

    def Result(self):
        self.calls.append("Result")
        return json.dumps(self.current)

    def FinalResult(self):
        self.calls.append("FinalResult")
        return json.dumps({"text": ""})

    def Reset(self):
        pass


class ScriptedRecognizer:
    def __init__(self, scripted_results):
        self.results = iter(scripted_results)
        self.current = None

    def AcceptWaveform(self, _audio):
        completed, self.current = next(self.results)
        return completed

    def PartialResult(self):
        return json.dumps(self.current)

    def Result(self):
        return json.dumps(self.current)

    def FinalResult(self):
        return json.dumps({"text": ""})

    def Reset(self):
        pass


def test_debug_path_reports_partial_result_result_and_final_result():
    recognizer = SequencedRecognizer()
    detector = WakeWordDetector("unused", recognizer=recognizer)
    frame = np.zeros(320, dtype=np.int16)

    partial = detector.process_frame_debug(frame)
    final = detector.process_frame_debug(frame)
    pending = detector.finalize_debug()

    assert partial.result_type == "partial"
    assert partial.recognized_text == "헬로"
    assert partial.normalized_text == "헬로"
    assert not partial.matched
    assert "정확한 '자비스'가 없습니다" in partial.reason

    assert final.result_type == "result"
    assert final.recognized_text == "자비스"
    assert final.normalized_text == "자비스"
    assert final.matched
    assert final.new_detection
    assert "정확한 '자비스'가 있습니다" in final.reason

    assert pending.result_type == "final"
    assert recognizer.calls == ["PartialResult", "Result", "FinalResult"]


@pytest.mark.parametrize("match_mode", ["contains", "prefix"])
def test_debug_path_emits_only_one_event_for_partial_and_result_match(match_mode):
    class MatchingRecognizer:
        def __init__(self):
            self.results = iter(
                [
                    (False, {"partial": "jarvis"}),
                    (
                        True,
                        {
                            "text": "jarvis",
                            "result": [
                                {"word": "jarvis", "conf": 0.91},
                            ],
                        },
                    ),
                ]
            )
            self.current = None

        def AcceptWaveform(self, _audio):
            completed, self.current = next(self.results)
            return completed

        def PartialResult(self):
            return json.dumps(self.current)

        def Result(self):
            return json.dumps(self.current)

        def Reset(self):
            pass

    detector = WakeWordDetector(
        "unused",
        recognizer=MatchingRecognizer(),
        wake_phrase=ENGLISH_WAKE_PHRASE,
    )
    frame = np.zeros(320, dtype=np.int16)

    partial = detector.process_frame_debug(frame, match_mode=match_mode)
    result = detector.process_frame_debug(frame, match_mode=match_mode)

    assert partial.matched and partial.new_detection
    assert result.matched and not result.new_detection
    assert result.match_mode == match_mode
    assert result.prefix_matched
    assert result.word_confidences == (("jarvis", 0.91),)


def test_stable_mode_confirms_only_after_continuous_matching_partials():
    recognizer = ScriptedRecognizer(
        [
            (False, {"partial": "jarvis"}),
            (False, {"partial": "jarvis"}),
            (False, {"partial": "jarvis"}),
            (True, {"text": "jarvis"}),
        ]
    )
    detector = WakeWordDetector(
        "unused", recognizer=recognizer, wake_phrase=ENGLISH_WAKE_PHRASE
    )
    frame = np.zeros(320, dtype=np.int16)

    started = detector.process_frame_debug(
        frame,
        detection_mode="stable",
        stability_ms=300,
        now=10.0,
        observation_sample=320,
    )
    waiting = detector.process_frame_debug(
        frame,
        detection_mode="stable",
        stability_ms=300,
        now=10.2,
        observation_sample=640,
    )
    confirmed = detector.process_frame_debug(
        frame,
        detection_mode="stable",
        stability_ms=300,
        now=10.301,
        observation_sample=960,
    )
    duplicate = detector.process_frame_debug(
        frame, detection_mode="stable", stability_ms=300, now=10.4
    )

    assert started.candidate_started
    assert not started.new_detection
    assert not waiting.new_detection
    assert confirmed.candidate_confirmed
    assert confirmed.new_detection
    assert confirmed.detection_latency_ms == pytest.approx(301)
    assert confirmed.candidate_observed_sample == 320
    assert not duplicate.new_detection


def test_reset_clears_stable_candidate_and_duplicate_detection_state():
    recognizer = ScriptedRecognizer(
        [
            (False, {"partial": "jarvis"}),
            (False, {"partial": "jarvis"}),
            (False, {"partial": "jarvis"}),
            (False, {"partial": "jarvis"}),
        ]
    )
    detector = WakeWordDetector(
        "unused", recognizer=recognizer, wake_phrase=ENGLISH_WAKE_PHRASE
    )
    frame = np.zeros(320, dtype=np.int16)

    detector.process_frame_debug(
        frame,
        detection_mode="stable",
        stability_ms=300,
        now=10.0,
        observation_sample=320,
    )
    detector.reset()
    restarted = detector.process_frame_debug(
        frame,
        detection_mode="stable",
        stability_ms=300,
        now=10.4,
        observation_sample=640,
    )

    assert restarted.candidate_started
    assert not restarted.new_detection
    assert restarted.candidate_duration_ms == 0


@pytest.mark.parametrize("changed_text", ["hello", "rocky", "[unk]", ""])
def test_stable_mode_cancels_candidate_when_partial_changes(changed_text):
    recognizer = ScriptedRecognizer(
        [
            (False, {"partial": "jarvis"}),
            (False, {"partial": changed_text}),
        ]
    )
    detector = WakeWordDetector(
        "unused", recognizer=recognizer, wake_phrase=ENGLISH_WAKE_PHRASE
    )
    frame = np.zeros(320, dtype=np.int16)

    detector.process_frame_debug(
        frame, detection_mode="stable", stability_ms=200, now=20.0
    )
    changed = detector.process_frame_debug(
        frame, detection_mode="stable", stability_ms=200, now=20.1
    )

    assert not changed.new_detection
    assert "후보가 취소됨" in changed.candidate_cancel_reason
    assert changed.candidate_duration_ms == pytest.approx(100)


def test_stable_mode_does_not_require_a_matching_completed_result():
    recognizer = ScriptedRecognizer(
        [
            (False, {"partial": "jarvis"}),
            (True, {"text": "[unk]"}),
            (False, {"partial": "jarvis"}),
        ]
    )
    detector = WakeWordDetector(
        "unused", recognizer=recognizer, wake_phrase=ENGLISH_WAKE_PHRASE
    )
    frame = np.zeros(320, dtype=np.int16)

    detector.process_frame_debug(
        frame,
        detection_mode="stable",
        stability_ms=300,
        now=25.0,
        observation_sample=320,
    )
    completed = detector.process_frame_debug(
        frame,
        detection_mode="stable",
        stability_ms=300,
        now=25.15,
        observation_sample=640,
    )
    confirmed = detector.process_frame_debug(
        frame,
        detection_mode="stable",
        stability_ms=300,
        now=25.301,
        observation_sample=960,
    )

    assert completed.result_type == "result"
    assert not completed.new_detection
    assert completed.candidate_cancel_reason is None
    assert completed.candidate_duration_ms == pytest.approx(150)
    assert confirmed.new_detection
    assert confirmed.candidate_observed_sample == 320


def test_stable_prefix_candidate_is_cancelled_when_unknown_moves_to_front():
    recognizer = ScriptedRecognizer(
        [
            (False, {"partial": "jarvis"}),
            (False, {"partial": "unk jarvis"}),
        ]
    )
    detector = WakeWordDetector(
        "unused", recognizer=recognizer, wake_phrase=ENGLISH_WAKE_PHRASE
    )
    frame = np.zeros(320, dtype=np.int16)

    started = detector.process_frame_debug(
        frame,
        detection_mode="stable",
        stability_ms=300,
        match_mode="prefix",
        now=27.0,
    )
    rejected = detector.process_frame_debug(
        frame,
        detection_mode="stable",
        stability_ms=300,
        match_mode="prefix",
        now=27.1,
    )

    assert started.candidate_started
    assert not started.new_detection
    assert rejected.prefix_matched is False
    assert not rejected.new_detection
    assert "unk jarvis" in rejected.candidate_cancel_reason


@pytest.mark.parametrize("detection_mode", ["partial", "stable", "final"])
def test_all_detection_modes_apply_prefix_match(detection_mode):
    completed = detection_mode == "final"
    payload = {"text" if completed else "partial": "unk jarvis"}
    recognizer = ScriptedRecognizer([(completed, payload)])
    detector = WakeWordDetector(
        "unused", recognizer=recognizer, wake_phrase=ENGLISH_WAKE_PHRASE
    )

    result = detector.process_frame_debug(
        np.zeros(320, dtype=np.int16),
        detection_mode=detection_mode,
        stability_ms=200,
        match_mode="prefix",
        now=28.0,
    )

    assert not result.matched
    assert not result.new_detection
    assert result.match_mode == "prefix"
    assert not result.prefix_matched


def test_final_mode_waits_for_completed_result_and_emits_once():
    recognizer = ScriptedRecognizer(
        [
            (False, {"partial": "jarvis"}),
            (True, {"text": "jarvis"}),
            (True, {"text": "jarvis"}),
        ]
    )
    detector = WakeWordDetector(
        "unused", recognizer=recognizer, wake_phrase=ENGLISH_WAKE_PHRASE
    )
    frame = np.zeros(320, dtype=np.int16)

    partial = detector.process_frame_debug(
        frame, detection_mode="final", now=30.0
    )
    result = detector.process_frame_debug(
        frame, detection_mode="final", now=30.4
    )
    duplicate = detector.process_frame_debug(
        frame, detection_mode="final", now=30.5
    )

    assert partial.candidate_started
    assert not partial.new_detection
    assert result.result_type == "result"
    assert result.new_detection
    assert result.detection_latency_ms == pytest.approx(400)
    assert not duplicate.new_detection


def test_word_confidence_can_be_enabled_when_vosk_supports_it():
    class RecognizerWithWordConfidence:
        enabled = False

        def SetWords(self, enabled):
            self.enabled = enabled

        def AcceptWaveform(self, _audio):
            return True

        def Result(self):
            return json.dumps(
                {
                    "text": "jarvis",
                    "result": [
                        {"word": "jarvis", "conf": 0.91},
                    ],
                }
            )

        def Reset(self):
            pass

    recognizer = RecognizerWithWordConfidence()
    detector = WakeWordDetector(
        "unused", recognizer=recognizer, wake_phrase=ENGLISH_WAKE_PHRASE
    )

    assert detector.enable_word_confidence()
    result = detector.process_frame_debug(np.zeros(320, dtype=np.int16))

    assert recognizer.enabled
    assert result.word_confidences == (("jarvis", 0.91),)


def test_model_word_lookup_reports_ids_and_unsupported_api(monkeypatch, tmp_path):
    class ModelWithLookup:
        def __init__(self, _path):
            pass

        def vosk_model_find_word(self, word):
            return {"헬로": 42, "로키": -1}[word]

    monkeypatch.setattr(wake_detector_module, "Model", ModelWithLookup)
    monkeypatch.setattr(
        wake_detector_module,
        "KaldiRecognizer",
        lambda *_args: SequencedRecognizer(),
    )
    model_path = tmp_path / "model"
    model_path.mkdir()
    detector = WakeWordDetector(model_path)

    assert detector.lookup_model_word("헬로") == 42
    assert detector.lookup_model_word("로키") == -1

    no_model = WakeWordDetector("unused", recognizer=SequencedRecognizer())
    assert no_model.lookup_model_word("헬로") is None


@pytest.mark.parametrize(
    "grammar",
    [
        ["jarvis"],
        ["jarvis", "[unk]"],
    ],
)
def test_grammar_is_passed_to_vosk_recognizer(monkeypatch, tmp_path, grammar):
    calls = {}

    class FakeModel:
        def __init__(self, _path):
            pass

    def fake_recognizer(model, sample_rate, grammar_json):
        calls["model"] = model
        calls["sample_rate"] = sample_rate
        calls["grammar"] = json.loads(grammar_json)
        return SequencedRecognizer()

    monkeypatch.setattr(wake_detector_module, "Model", FakeModel)
    monkeypatch.setattr(wake_detector_module, "KaldiRecognizer", fake_recognizer)
    model_path = tmp_path / "model"
    model_path.mkdir()

    WakeWordDetector(
        model_path,
        wake_phrase=ENGLISH_WAKE_PHRASE,
        grammar=grammar,
    )

    assert calls["sample_rate"] == 16_000
    assert calls["grammar"] == grammar
