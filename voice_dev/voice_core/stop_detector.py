"""Local Korean Vosk stop-command detection."""

from __future__ import annotations

import json
import math
import time
import unicodedata
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from vosk import KaldiRecognizer, Model


class StopDetectorError(RuntimeError):
    """Raised when the local stop recognizer cannot be initialized."""


class StopEventType(str, Enum):
    STOP = "STOP"
    STOP_POUR = "STOP_POUR"


class OperationState(str, Enum):
    IDLE = "IDLE"
    MOVING = "MOVING"
    POURING = "POURING"
    STOPPED = "STOPPED"


@dataclass(frozen=True)
class _PhrasePattern:
    event_type: StopEventType
    phrase: str
    token_variants: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class _StopMatch:
    event_type: StopEventType
    phrase: str
    repeat_count: int = 1
    repeat_window_seconds: float | None = None
    repeat_timing_source: str | None = None


@dataclass(frozen=True)
class StopEvent:
    event_id: str
    event_type: StopEventType
    source: str
    recognized_text: str
    matched_phrase: str
    recognition_mode: str
    audio_sample_index: int
    detected_monotonic_time: float
    detection_latency_ms: float
    operation_context: str
    candidate_started_sample: int | None
    speech_end_to_event_seconds: float | None
    frame_processing_seconds: float
    repeat_count: int = 1
    repeat_window_seconds: float | None = None
    repeat_timing_source: str | None = None


@dataclass(frozen=True)
class StopUpdate:
    result_type: str
    recognized_text: str
    normalized_text: str
    candidate_phrase: str | None
    candidate_started: bool
    candidate_duration_ms: float | None
    candidate_cancel_reason: str | None
    duplicate_blocked: bool
    event: StopEvent | None
    reason: str
    audio_sample_index: int
    frame_processing_seconds: float
    repeat_count: int | None = None
    repeat_window_seconds: float | None = None
    repeat_timing_source: str | None = None
    repeat_pattern: str | None = None
    phrase_matched: bool = False
    profile_phrase: str | None = None
    word_details: tuple[Any, ...] | None = None
    adjacent_gaps_seconds: tuple[float, ...] = ()


KO_FINAL_PROFILE = "ko-final"
KO_FINAL_MAX_GAP_SECONDS = 0.5
_KO_FINAL_PHRASES = (
    _PhrasePattern(StopEventType.STOP, "정지 정지 정지", (("정지", "정지", "정지"),)),
    _PhrasePattern(StopEventType.STOP_POUR, "그만 따라", (("그만", "따라"),)),
)


_PHRASES = (
    _PhrasePattern(StopEventType.STOP, "멈춰", (("멈춰",),)),
    _PhrasePattern(
        StopEventType.STOP,
        "멈춰줘",
        (("멈춰줘",), ("멈춰", "줘")),
    ),
    _PhrasePattern(StopEventType.STOP, "스톱", (("스톱",),)),
    _PhrasePattern(StopEventType.STOP, "정지", (("정지",),)),
    _PhrasePattern(StopEventType.STOP, "정지해", (("정지해",),)),
    _PhrasePattern(
        StopEventType.STOP_POUR,
        "그만 따라줘",
        (("그만", "따라줘"), ("그만", "따라", "줘")),
    ),
    _PhrasePattern(StopEventType.STOP_POUR, "그만 따라", (("그만", "따라"),)),
    _PhrasePattern(StopEventType.STOP_POUR, "이제 그만", (("이제", "그만"),)),
    _PhrasePattern(StopEventType.STOP_POUR, "충분해", (("충분해",),)),
    _PhrasePattern(StopEventType.STOP_POUR, "거기까지", (("거기까지",),)),
    _PhrasePattern(
        StopEventType.STOP_POUR,
        "더 안 따라도 돼",
        (("더", "안", "따라도", "돼"),),
    ),
    _PhrasePattern(StopEventType.STOP_POUR, "넘치겠다", (("넘치겠다",),)),
)

_ENGLISH_PHRASES = (
    _PhrasePattern(
        StopEventType.STOP,
        "stop",
        (("stop",), ("stop", "stop"), ("stop", "stop", "stop")),
    ),
    _PhrasePattern(
        StopEventType.STOP_POUR,
        "enough",
        (("enough",), ("enough", "enough"), ("enough", "enough", "enough")),
    ),
)

_REPEAT_WORDS = {
    "ko": ("정지", "멈춰", "스톱"),
    "en": ("stop", "enough"),
}


def normalize_stop_text(text: str) -> str:
    """Normalize spaces and punctuation while preserving token boundaries."""
    normalized = "".join(
        " " if char.isspace() or unicodedata.category(char).startswith("P") else char
        for char in text.casefold()
    )
    return " ".join(normalized.split())


def korean_stop_repeat_count(text: str) -> int:
    """Count an utterance containing only the Korean stop word."""
    compact = normalize_stop_text(text).replace(" ", "")
    count = compact.count("정지")
    return count if compact == "정지" * count else 0


def _expand_repeat_tokens(text: str, language: str) -> tuple[str, ...]:
    words = sorted(_REPEAT_WORDS[language], key=len, reverse=True)
    tokens: list[str] = []
    for token in normalize_stop_text(text).split():
        expanded = False
        for word in words:
            for count in (3, 2):
                if token == word * count:
                    tokens.extend((word,) * count)
                    expanded = True
                    break
            if expanded:
                break
        if not expanded:
            tokens.append(token)
    return tuple(tokens)


class StopDetector:
    """Recognize exact utterance phrases from the shared PCM frame stream."""

    def __init__(
        self,
        model_path: str | Path,
        sample_rate: int = 16_000,
        detection_mode: str = "stable",
        stability_ms: int = 200,
        model_language: str = "ko",
        repeat_count: int = 1,
        repeat_window_seconds: float = 1.5,
        model: Any | None = None,
        recognizer: Any | None = None,
        word_lookup: Callable[[str], int] | None = None,
        profile: str = "legacy",
    ) -> None:
        if sample_rate != 16_000:
            raise ValueError("Vosk stop detection supports 16 kHz audio only")
        if detection_mode not in {"partial", "stable", "final"}:
            raise ValueError(f"지원하지 않는 정지 감지 방식입니다: {detection_mode}")
        if stability_ms < 0:
            raise ValueError("정지 명령 안정화 시간은 음수일 수 없습니다.")
        if model_language not in {"ko", "en"}:
            raise ValueError(f"지원하지 않는 정지 감지 모델입니다: {model_language}")
        if repeat_count not in {1, 2, 3}:
            raise ValueError("반복 횟수는 1, 2, 3 중 하나여야 합니다.")
        if repeat_window_seconds <= 0:
            raise ValueError("반복 허용 시간은 0보다 커야 합니다.")
        if profile not in {"legacy", KO_FINAL_PROFILE}:
            raise ValueError(f"지원하지 않는 정지 프로필입니다: {profile}")
        if profile == KO_FINAL_PROFILE and model_language != "ko":
            raise ValueError("ko-final 프로필은 한국어 모델만 지원합니다.")

        self.sample_rate = sample_rate
        self.pcm_observer: Callable[[bytes], None] | None = None
        self.profile = profile
        self.detection_mode = "final" if profile == KO_FINAL_PROFILE else detection_mode
        self._profile_event_sample: int | None = None
        self.stability_ms = stability_ms
        self.model_language = model_language
        self.repeat_count = repeat_count
        self.repeat_window_seconds = repeat_window_seconds
        self._model = model
        if self._model is None and recognizer is None:
            path = Path(model_path)
            if not path.is_dir():
                raise StopDetectorError(f"Vosk stop model directory is missing: {path}")
            try:
                self._model = Model(str(path))
            except (OSError, RuntimeError) as exc:
                raise StopDetectorError(
                    f"Vosk stop model could not be initialized: {path}"
                ) from exc

        lookup = word_lookup
        if lookup is None and self._model is not None:
            candidate_lookup = getattr(self._model, "vosk_model_find_word", None)
            if callable(candidate_lookup):
                lookup = candidate_lookup
        self.vocabulary_lookup_supported = callable(lookup)
        if (
            self._model is not None
            and recognizer is None
            and not self.vocabulary_lookup_supported
        ):
            raise StopDetectorError(
                "Vosk model vocabulary lookup is unavailable; stop phrases "
                "cannot be verified safely."
            )

        phrases = _PHRASES if model_language == "ko" else _ENGLISH_PHRASES
        if profile == KO_FINAL_PROFILE:
            phrases = _KO_FINAL_PHRASES
        vocabulary_words = {
            token
            for pattern in phrases
            for variant in pattern.token_variants
            for token in variant
        }
        if model_language == "en":
            vocabulary_words.update(_REPEAT_WORDS["en"])
        vocabulary_words.add("[unk]")
        self.word_ids: dict[str, int | None] = {}
        if self.vocabulary_lookup_supported:
            try:
                self.word_ids = {word: int(lookup(word)) for word in vocabulary_words}
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                raise StopDetectorError("Vosk 모델 어휘를 조회할 수 없습니다.") from exc
        else:
            self.word_ids = {word: None for word in vocabulary_words}

        self._patterns: tuple[_PhrasePattern, ...] = tuple(
            _PhrasePattern(
                pattern.event_type,
                pattern.phrase,
                tuple(
                    variant
                    for variant in pattern.token_variants
                    if not self.vocabulary_lookup_supported
                    or all(self.word_ids[token] is not None and self.word_ids[token] >= 0
                           for token in variant)
                ),
            )
            for pattern in phrases
            if not self.vocabulary_lookup_supported
            or any(
                all(
                    self.word_ids[token] is not None and self.word_ids[token] >= 0
                    for token in variant
                )
                for variant in pattern.token_variants
            )
        )
        self.unsupported_phrases = tuple(
            pattern.phrase
            for pattern in phrases
            if pattern.phrase not in {supported.phrase for supported in self._patterns}
        )
        if model_language == "ko" and not self._patterns:
            raise StopDetectorError("모델 어휘에 지원 가능한 정지 문구가 없습니다.")
        if profile == KO_FINAL_PROFILE and self.unsupported_phrases:
            raise StopDetectorError(f"ko-final 어휘 누락: {', '.join(self.unsupported_phrases)}")
        self.repeat_words = tuple(
            word
            for word in _REPEAT_WORDS[model_language]
            if not self.vocabulary_lookup_supported
            or (self.word_ids.get(word) is not None and self.word_ids[word] >= 0)
        )

        self.grammar_status = (
            "provided recognizer"
            if recognizer is not None
            else "not used: no safe supported grammar"
        )
        if recognizer is None:
            if self._model is None:
                raise StopDetectorError("Vosk 모델이 준비되지 않았습니다.")
            unknown_word_id = self.word_ids.get("[unk]")
            grammar: list[str] = []
            if model_language == "en" and self.vocabulary_lookup_supported:
                supported_words = {
                    word
                    for word in _REPEAT_WORDS["en"]
                    if self.word_ids.get(word, -1) >= 0
                }
                for word in ("stop", "enough"):
                    if word in supported_words:
                        grammar.extend(
                            " ".join((word,) * count)
                            for count in (1, 2, 3)
                        )
            elif model_language == "ko" and profile != KO_FINAL_PROFILE:
                grammar = sorted(
                    {
                        " ".join(variant)
                        for pattern in self._patterns
                        for variant in pattern.token_variants
                    }
                )
            if (
                self.vocabulary_lookup_supported
                and unknown_word_id is not None
                and unknown_word_id >= 0
                and grammar
            ):
                grammar.append("[unk]")
                try:
                    recognizer = KaldiRecognizer(
                        self._model,
                        sample_rate,
                        json.dumps(grammar, ensure_ascii=False),
                    )
                    self.grammar_status = "active with [unk]"
                except (RuntimeError, ValueError) as exc:
                    self.grammar_status = (
                        f"unavailable ({type(exc).__name__}); unrestricted recognizer used"
                    )
            elif profile == KO_FINAL_PROFILE:
                self.grammar_status = "ko-final: unrestricted recognizer"
            else:
                self.grammar_status = (
                    "not used: required vocabulary or [unk] is absent; "
                    "unrestricted recognizer used"
                )
            if recognizer is None:
                try:
                    recognizer = KaldiRecognizer(self._model, sample_rate)
                except (RuntimeError, ValueError) as exc:
                    raise StopDetectorError(
                        "Vosk stop recognizer could not be initialized."
                    ) from exc
        self._recognizer = recognizer
        self.word_timing_supported = False
        partial_word_setter = getattr(self._recognizer, "SetPartialWords", None)
        if callable(partial_word_setter):
            try:
                partial_word_setter(True)
                self.word_timing_supported = True
            except (RuntimeError, ValueError) as exc:
                raise StopDetectorError(
                    "Vosk partial word timing could not be enabled"
                ) from exc
        word_setter = getattr(self._recognizer, "SetWords", None)
        if callable(word_setter):
            try:
                word_setter(True)
            except (RuntimeError, ValueError) as exc:
                raise StopDetectorError("Vosk word timing could not be enabled") from exc
        self.sample_cursor = 0
        self._candidate_pattern: _StopMatch | None = None
        self._candidate_started_at: float | None = None
        self._candidate_started_sample: int | None = None
        self._event_emitted = False
        self._last_partial_tokens: tuple[str, ...] = ()
        self._observed_token_samples: tuple[int, ...] = ()

    @property
    def supported_phrases(self) -> tuple[str, ...]:
        return tuple(pattern.phrase for pattern in self._patterns)

    def _parse_text(self, result_json: str, key: str) -> str:
        try:
            payload = json.loads(result_json)
        except json.JSONDecodeError as exc:
            raise StopDetectorError("Vosk returned malformed recognition JSON") from exc
        if not isinstance(payload, dict):
            raise StopDetectorError("Vosk returned an unexpected recognition JSON shape")
        text = payload.get(key, "")
        if not isinstance(text, str):
            raise StopDetectorError("Vosk returned a non-text recognition field")
        return text.strip()

    def _match(self, normalized_text: str) -> _PhrasePattern | None:
        tokens = tuple(normalized_text.split())
        if not tokens:
            return None
        for pattern in self._patterns:
            if tokens in pattern.token_variants:
                return pattern
        return None

    @staticmethod
    def _find_repeat(tokens: tuple[str, ...], allowed_words: tuple[str, ...], count: int):
        for index, word in enumerate(tokens):
            if word not in allowed_words:
                continue
            end = index + 1
            while end < len(tokens) and tokens[end] == word:
                end += 1
            actual_count = end - index
            if actual_count >= count:
                return index, word, actual_count
        return None

    def _repeated_match(
        self,
        result_json: str,
        result_type: str,
        sample_index: int,
    ) -> tuple[_StopMatch | None, _StopMatch | None]:
        text_key = "partial" if result_type == "partial" else "text"
        recognized_text = self._parse_text(result_json, text_key)
        tokens = _expand_repeat_tokens(recognized_text, self.model_language)
        repeated = self._find_repeat(
            tokens,
            self.repeat_words,
            self.repeat_count,
        )
        if repeated is None:
            common = 0
            while (
                common < len(tokens)
                and common < len(self._last_partial_tokens)
                and tokens[common] == self._last_partial_tokens[common]
            ):
                common += 1
            self._observed_token_samples = (
                self._observed_token_samples[:common]
                + (sample_index,) * (len(tokens) - common)
            )
            self._last_partial_tokens = tokens
            return None, None

        payload = json.loads(result_json)
        timing_key = "partial_result" if result_type == "partial" else "result"
        word_results = payload.get(timing_key, [])
        timed_tokens: list[tuple[str, float, float]] = []
        timing_complete = isinstance(word_results, list) and bool(word_results)
        if timing_complete:
            for item in word_results:
                if not isinstance(item, dict):
                    timing_complete = False
                    break
                word = item.get("word")
                start = item.get("start")
                end = item.get("end")
                if (
                    not isinstance(word, str)
                    or not isinstance(start, (int, float))
                    or not isinstance(end, (int, float))
                    or end < start
                ):
                    timing_complete = False
                    break
                expanded = _expand_repeat_tokens(word, self.model_language)
                if len(expanded) != 1:
                    timing_complete = False
                    break
                timed_tokens.append((expanded[0], float(start), float(end)))

        timing_run = (
            self._find_repeat(
                tuple(item[0] for item in timed_tokens),
                self.repeat_words,
                self.repeat_count,
            )
            if timing_complete
            else None
        )
        if timing_run is not None:
            first_index, word, actual_count = timing_run
            repeat_duration = (
                timed_tokens[first_index + actual_count - 1][2]
                - timed_tokens[first_index][1]
            )
            timing_source = "vosk_word_timing"
            self._last_partial_tokens = tokens
            self._observed_token_samples = (sample_index,) * len(tokens)
        else:
            common = 0
            while (
                common < len(tokens)
                and common < len(self._last_partial_tokens)
                and tokens[common] == self._last_partial_tokens[common]
            ):
                common += 1
            self._observed_token_samples = (
                self._observed_token_samples[:common]
                + (sample_index,) * (len(tokens) - common)
            )
            self._last_partial_tokens = tokens
            first_index, word, actual_count = repeated
            first_sample = self._observed_token_samples[first_index]
            last_sample = self._observed_token_samples[
                first_index + self.repeat_count - 1
            ]
            repeat_duration = max(0, last_sample - first_sample) / self.sample_rate
            timing_source = "partial_observation_estimate"

        event_type = (
            StopEventType.STOP_POUR
            if self.model_language == "en" and word == "enough"
            else StopEventType.STOP
        )
        match = _StopMatch(
            event_type=event_type,
            phrase=f"{word} ×{actual_count}",
            repeat_count=actual_count,
            repeat_window_seconds=repeat_duration,
            repeat_timing_source=timing_source,
        )
        if repeat_duration > self.repeat_window_seconds:
            return None, match
        return match, None

    def _reset_utterance(self) -> None:
        self._candidate_pattern = None
        self._candidate_started_at = None
        self._candidate_started_sample = None
        self._event_emitted = False
        self._last_partial_tokens = ()
        self._observed_token_samples = ()

    def _profile_repeat_timing(
        self, words: tuple[Any, ...]
    ) -> tuple[float | None, tuple[float, ...], str | None]:
        intervals = []
        if len(words) != 3:
            return None, (), "three separately timed 정지 words required"
        for word in words:
            if not isinstance(word, dict) or word.get("word") != "정지":
                return None, (), "word timings must match the three 정지 tokens in order"
            start, end = word.get("start"), word.get("end")
            if (
                type(start) not in (int, float) or type(end) not in (int, float)
                or not math.isfinite(start) or not math.isfinite(end)
                or not 0 <= start < end
            ):
                return None, (), "missing or invalid 정지 word timing"
            intervals.append((start, end))
        gaps = tuple(right[0] - left[1] for left, right in zip(intervals, intervals[1:]))
        duration = intervals[-1][1] - intervals[0][0]
        if any(gap < -1e-6 for gap in gaps):
            return duration, gaps, "정지 word timings overlap or are out of order"
        if duration > self.repeat_window_seconds + 1e-6:
            return duration, gaps, "정지 repeats exceeded total time window"
        if any(gap > KO_FINAL_MAX_GAP_SECONDS + 1e-6 for gap in gaps):
            return duration, gaps, "정지 repeats exceeded adjacent gap limit"
        return duration, gaps, None

    def _process_result(
        self,
        result_json: str,
        result_type: str,
        operation_context: str,
        sample_index: int,
        now: float,
        frame_processing_seconds: float,
        *,
        vad_end: bool = False,
    ) -> StopUpdate:
        text_key = "partial" if result_type == "partial" else "text"
        recognized_text = self._parse_text(result_json, text_key)
        normalized_text = normalize_stop_text(recognized_text)
        rejected_repeat: _StopMatch | None = None
        profile_reason = None
        profile_phrase = None
        word_details = None
        gaps = ()
        if self.profile == KO_FINAL_PROFILE:
            payload = json.loads(result_json)
            words = payload.get("partial_result" if result_type == "partial" else "result")
            word_details = tuple(words) if isinstance(words, list) else ()
            pattern = self._match(normalized_text)
            match = None
            if pattern is not None:
                profile_phrase = pattern.phrase
                if result_type == "partial" or (result_type == "final" and not vad_end):
                    profile_reason = "waiting for Result or normal VAD-end FinalResult"
                elif pattern.event_type == StopEventType.STOP:
                    duration, gaps, profile_reason = self._profile_repeat_timing(word_details)
                    repeat = _StopMatch(
                        pattern.event_type, pattern.phrase, 3, duration,
                        "vosk_word_timing" if duration is not None else None,
                    )
                    if profile_reason is None:
                        match = repeat
                    else:
                        rejected_repeat = repeat
                else:
                    match = _StopMatch(pattern.event_type, pattern.phrase)
        elif self.repeat_count == 1:
            pattern = self._match(normalized_text)
            match = (
                _StopMatch(pattern.event_type, pattern.phrase)
                if pattern is not None
                else None
            )
        else:
            match, rejected_repeat = self._repeated_match(
                result_json,
                result_type,
                sample_index,
            )
        candidate_started = False
        candidate_cancel_reason: str | None = None
        duplicate_blocked = False
        event: StopEvent | None = None
        candidate_duration_ms: float | None = None
        reason = profile_reason or (
            "repeated phrase exceeded time window"
            if rejected_repeat is not None
            else "no exact stop phrase match"
        )

        if self._event_emitted or (
            self.profile == KO_FINAL_PROFILE and self._profile_event_sample == sample_index
        ):
            duplicate_blocked = match is not None
            reason = "same utterance event already emitted" if duplicate_blocked else "event latched"
        elif match is None:
            if self._candidate_pattern is not None:
                candidate_cancel_reason = (
                    f"recognized text changed to {normalized_text or '<empty>'!r}"
                )
            self._candidate_pattern = None
            self._candidate_started_at = None
            self._candidate_started_sample = None
        else:
            same_candidate = (
                self._candidate_pattern is not None
                and (
                    self._candidate_pattern.event_type,
                    self._candidate_pattern.phrase,
                    self._candidate_pattern.repeat_count,
                )
                == (match.event_type, match.phrase, match.repeat_count)
            )
            if not same_candidate:
                if self._candidate_pattern is not None:
                    candidate_cancel_reason = (
                        f"candidate changed from {self._candidate_pattern.phrase!r}"
                    )
                self._candidate_pattern = match
                self._candidate_started_at = now
                self._candidate_started_sample = sample_index
                candidate_started = True
            candidate_started_at = (
                now
                if self._candidate_started_at is None
                else self._candidate_started_at
            )
            candidate_duration_ms = max(0.0, (now - candidate_started_at) * 1000.0)
            result_fallback = (
                self.detection_mode != "final"
                and (result_type == "result" or (result_type == "final" and vad_end))
            )
            if self.detection_mode == "final":
                eligible = result_type in {"result", "final"}
            elif result_fallback:
                eligible = True
            elif result_type == "partial":
                eligible = self.detection_mode == "partial" or (
                    candidate_duration_ms + 1e-6 >= self.stability_ms
                )
            else:
                eligible = False
            if match.event_type == StopEventType.STOP_POUR and operation_context != OperationState.POURING.value:
                reason = "STOP_POUR ignored because operation is not POURING"
            elif eligible:
                event = StopEvent(
                    event_id=uuid.uuid4().hex,
                    event_type=match.event_type,
                    source="local_voice",
                    recognized_text=recognized_text,
                    matched_phrase=match.phrase,
                    recognition_mode=self.detection_mode,
                    audio_sample_index=sample_index,
                    detected_monotonic_time=now,
                    detection_latency_ms=candidate_duration_ms,
                    operation_context=operation_context,
                    candidate_started_sample=self._candidate_started_sample,
                    speech_end_to_event_seconds=None,
                    frame_processing_seconds=frame_processing_seconds,
                    repeat_count=match.repeat_count,
                    repeat_window_seconds=match.repeat_window_seconds,
                    repeat_timing_source=match.repeat_timing_source,
                )
                self._event_emitted = True
                if self.profile == KO_FINAL_PROFILE:
                    self._profile_event_sample = sample_index
                reason = (
                    f"exact phrase accepted from {'FinalResult' if vad_end else 'Result'} fallback"
                    if result_fallback
                    else "exact phrase accepted"
                )
            elif self.detection_mode == "final":
                reason = "waiting for utterance Result"
            elif result_type == "final":
                reason = "FinalResult fallback requires a normal VAD end"
            else:
                reason = (
                    f"candidate held {candidate_duration_ms:.1f}ms; "
                    f"requires {self.stability_ms}ms"
                )

        candidate_phrase = (
            self._candidate_pattern.phrase
            if self._candidate_pattern is not None
            else None
        )
        update = StopUpdate(
            result_type=result_type,
            recognized_text=recognized_text,
            normalized_text=normalized_text,
            candidate_phrase=candidate_phrase,
            candidate_started=candidate_started,
            candidate_duration_ms=candidate_duration_ms,
            candidate_cancel_reason=candidate_cancel_reason,
            duplicate_blocked=duplicate_blocked,
            event=event,
            reason=reason,
            audio_sample_index=sample_index,
            frame_processing_seconds=frame_processing_seconds,
            phrase_matched=match is not None or profile_phrase is not None,
            profile_phrase=profile_phrase,
            word_details=word_details,
            adjacent_gaps_seconds=gaps,
            repeat_count=(
                match.repeat_count
                if match is not None
                else rejected_repeat.repeat_count
                if rejected_repeat is not None
                else None
            ),
            repeat_window_seconds=(
                match.repeat_window_seconds
                if match is not None
                else rejected_repeat.repeat_window_seconds
                if rejected_repeat is not None
                else None
            ),
            repeat_timing_source=(
                match.repeat_timing_source
                if match is not None
                else rejected_repeat.repeat_timing_source
                if rejected_repeat is not None
                else None
            ),
            repeat_pattern=(
                match.phrase
                if match is not None
                else rejected_repeat.phrase
                if rejected_repeat is not None
                else None
            ),
        )
        if result_type in {"result", "final"}:
            self._reset_utterance()
        return update

    def process_frame(
        self,
        frame: np.ndarray,
        operation_context: str,
        now: float | None = None,
        sample_index: int | None = None,
    ) -> StopUpdate:
        """Process one shared PCM16 frame and return diagnostic/event data."""
        if frame.dtype != np.int16:
            raise ValueError("Stop detector frames must use int16 samples")
        if frame.ndim == 2 and frame.shape[1] == 1:
            frame = frame[:, 0]
        if frame.ndim != 1 or frame.size == 0:
            raise ValueError("Stop detector requires a non-empty mono frame")
        try:
            operation_context = OperationState(operation_context).value
        except ValueError as exc:
            raise ValueError(
                f"지원하지 않는 테스트 작업 상태입니다: {operation_context}"
            ) from exc

        frame_start = self.sample_cursor if sample_index is None else sample_index
        if frame_start < self.sample_cursor:
            raise ValueError(
                f"정지 감지 sample index가 역행했습니다: "
                f"expected>={self.sample_cursor}, received={frame_start}"
            )
        if frame_start > self.sample_cursor:
            self.reset()
            self.sample_cursor = frame_start
        frame_end = frame_start + frame.size
        self.sample_cursor = frame_end
        started_at = time.perf_counter()
        try:
            pcm = frame.tobytes()
            if self.pcm_observer is not None:
                self.pcm_observer(pcm)
            completed = bool(self._recognizer.AcceptWaveform(pcm))
            result_json = (
                self._recognizer.Result()
                if completed
                else self._recognizer.PartialResult()
            )
        except (RuntimeError, ValueError) as exc:
            raise StopDetectorError("Vosk stop recognizer frame processing failed") from exc
        processing_seconds = time.perf_counter() - started_at
        detected_at = time.monotonic() if now is None else now
        return self._process_result(
            result_json,
            "result" if completed else "partial",
            operation_context,
            frame_end,
            detected_at,
            processing_seconds,
        )

    def finalize(
        self,
        operation_context: str,
        now: float | None = None,
        *,
        vad_end: bool = False,
    ) -> StopUpdate:
        """Flush Vosk, allowing result fallback at a normal VAD speech end."""
        started_at = time.perf_counter()
        try:
            result_json = self._recognizer.FinalResult()
        except (RuntimeError, ValueError) as exc:
            raise StopDetectorError("Vosk stop recognizer FinalResult failed") from exc
        processing_seconds = time.perf_counter() - started_at
        detected_at = time.monotonic() if now is None else now
        return self._process_result(
            result_json,
            "final",
            operation_context,
            self.sample_cursor,
            detected_at,
            processing_seconds,
            vad_end=vad_end,
        )

    def reset(self, sample_cursor: int | None = None) -> None:
        """Reset utterance state and optionally position the next audio sample."""
        try:
            self._recognizer.Reset()
        except (AttributeError, RuntimeError, ValueError) as exc:
            raise StopDetectorError("Vosk stop recognizer reset failed") from exc
        self._reset_utterance()
        self._profile_event_sample = None
        if sample_cursor is not None:
            if sample_cursor < 0:
                raise ValueError("sample_cursor cannot be negative")
            self.sample_cursor = sample_cursor
