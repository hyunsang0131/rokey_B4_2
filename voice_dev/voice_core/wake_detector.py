"""Strict, local Vosk wake-word detection."""

from __future__ import annotations

import json
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from vosk import KaldiRecognizer, Model

from .jarvis_recovery import JarvisRecovery, is_jarvis_pronunciation


WAKE_PHRASE = "자비스"
ENGLISH_WAKE_PHRASE = "jarvis"
FRIDAY_WAKE_PHRASES = ("프라이데이", "friday")
LEGACY_ENGLISH_WAKE_PHRASE = "hello rocky"
_SUPPORTED_WAKE_PHRASES = {WAKE_PHRASE, ENGLISH_WAKE_PHRASE, LEGACY_ENGLISH_WAKE_PHRASE, *FRIDAY_WAKE_PHRASES, "헬로 로키"}


class WakeModelError(RuntimeError):
    """Raised when the configured Vosk model cannot be loaded."""


@dataclass(frozen=True)
class WakeDetection:
    recognized_text: str
    phrase: str = WAKE_PHRASE


@dataclass(frozen=True)
class WakeDebugResult:
    result_type: str
    recognized_text: str
    normalized_text: str
    matched: bool
    reason: str
    new_detection: bool = False
    wake_phrase: str = WAKE_PHRASE
    word_confidences: tuple[tuple[str, float], ...] = ()
    candidate_started: bool = False
    candidate_confirmed: bool = False
    candidate_duration_ms: float | None = None
    candidate_cancel_reason: str | None = None
    detection_latency_ms: float | None = None
    match_mode: str = "contains"
    prefix_matched: bool = False
    candidate_rejection_reason: str | None = None
    candidate_observed_sample: int | None = None


def normalize_for_wake_match(text: str) -> str:
    """Normalize spaces and punctuation without fuzzy or phonetic matching."""
    normalized = "".join(
        " " if char.isspace() or unicodedata.category(char).startswith("P") else char
        for char in text.casefold()
    )
    return " ".join(normalized.split())


def contains_exact_wake_phrase(
    text: str,
    wake_phrase: str = WAKE_PHRASE,
) -> bool:
    normalized = normalize_for_wake_match(text)
    if wake_phrase not in _SUPPORTED_WAKE_PHRASES:
        raise ValueError(f"지원하지 않는 호출어입니다: {wake_phrase}")
    return f" {wake_phrase} " in f" {normalized} "


def match_wake_phrase(
    text: str,
    wake_phrase: str = WAKE_PHRASE,
    match_mode: str = "contains",
) -> tuple[bool, bool, str]:
    """Return selected-mode match, prefix-position match, and explanation."""
    if match_mode not in {"contains", "prefix"}:
        raise ValueError(f"지원하지 않는 호출어 match mode입니다: {match_mode}")

    normalized = normalize_for_wake_match(text)
    tokens = normalized.split()
    expected_tokens = normalize_for_wake_match(wake_phrase).split()
    prefix_matched = (
        len(tokens) >= len(expected_tokens)
        and tokens[: len(expected_tokens)] == expected_tokens
    )
    if match_mode == "prefix":
        matched = prefix_matched
        expected_phrase = " ".join(expected_tokens)
        reason = (
            f"첫 {len(expected_tokens)}개 토큰이 정확히 "
            f"'{expected_phrase}'입니다."
            if matched
            else f"첫 {len(expected_tokens)}개 토큰이 정확히 "
            f"'{expected_phrase}'가 아닙니다."
        )
    else:
        matched = contains_exact_wake_phrase(text, wake_phrase)
        reason = (
            f"정규화 텍스트에 정확한 '{wake_phrase}'가 있습니다."
            if matched
            else f"정규화 텍스트에 정확한 '{wake_phrase}'가 없습니다."
        )
    return matched, prefix_matched, reason


class WakeWordDetector:
    """Consume mono int16 frames and emit at most one match until reset."""

    def __init__(
        self,
        model_path: str | Path,
        sample_rate: int = 16_000,
        recognizer: Any | None = None,
        wake_phrase: str = WAKE_PHRASE,
        grammar: list[str] | None = None,
        recovery_model_path: str | Path | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        if wake_phrase not in _SUPPORTED_WAKE_PHRASES:
            raise ValueError(f"지원하지 않는 호출어입니다: {wake_phrase}")
        self.wake_phrase = wake_phrase
        self._model: Model | None = None
        if recognizer is None:
            path = Path(model_path)
            if not path.is_dir():
                raise WakeModelError(f"Vosk 모델 디렉터리가 없습니다: {path}")
            try:
                self._model = Model(str(path))
                if grammar is None:
                    recognizer = KaldiRecognizer(self._model, sample_rate)
                else:
                    recognizer = KaldiRecognizer(
                        self._model,
                        sample_rate,
                        json.dumps(grammar),
                    )
            except (OSError, RuntimeError) as exc:
                raise WakeModelError(f"Vosk 모델을 초기화할 수 없습니다: {path}") from exc
        self._recognizer = recognizer
        self._recovery = (
            JarvisRecovery(self._model, recovery_model_path, sample_rate)
            if self._model is not None and wake_phrase == WAKE_PHRASE and recovery_model_path is not None
            else None
        )
        self._detected = False
        self._candidate_started_at: float | None = None
        self._candidate_observed_sample: int | None = None

    def recover_jarvis(self, frame: np.ndarray, observation_sample: int) -> WakeDebugResult | None:
        if self._recovery is None or self._detected or not self._recovery.matches(frame.tobytes()):
            return None
        self._detected = True
        self._candidate_started_at = None
        return self._debug_result(
            "final", WAKE_PHRASE, new_detection=True, match_mode="prefix",
            candidate_confirmed=True, candidate_observed_sample=observation_sample,
        )

    def lookup_model_word(self, word: str) -> int | None:
        """Return the model word ID, -1 if absent, or None if lookup is unsupported."""
        lookup = getattr(self._model, "vosk_model_find_word", None)
        if not callable(lookup):
            return None
        return int(lookup(word))

    def enable_word_confidence(self) -> bool:
        """Enable Vosk word details when supported by the recognizer."""
        set_words = getattr(self._recognizer, "SetWords", None)
        if not callable(set_words):
            return False
        set_words(True)
        return True

    @staticmethod
    def _parse_result(
        result_json: str,
        text_key: str,
    ) -> tuple[str, tuple[tuple[str, float], ...]]:
        payload = json.loads(result_json)
        text = payload.get(text_key, "") or ""
        word_confidences: list[tuple[str, float]] = []
        for word_info in payload.get("result", []):
            word = word_info.get("word")
            confidence = word_info.get("conf")
            if word is not None and confidence is not None:
                word_confidences.append((str(word), float(confidence)))
        return text, tuple(word_confidences)

    def _recognize_frame(
        self,
        frame: np.ndarray,
    ) -> tuple[bool, str, tuple[tuple[str, float], ...]]:
        if frame.dtype != np.int16:
            raise ValueError("Wake detector frames must use int16 samples")
        if frame.ndim == 2 and frame.shape[1] == 1:
            frame = frame[:, 0]
        if frame.ndim != 1:
            raise ValueError("Wake detector requires mono audio")

        completed = bool(self._recognizer.AcceptWaveform(frame.tobytes()))
        result_json = (
            self._recognizer.Result()
            if completed
            else self._recognizer.PartialResult()
        )
        key = "text" if completed else "partial"
        recognized_text, word_confidences = self._parse_result(result_json, key)
        if completed and self._recovery is not None and is_jarvis_pronunciation(recognized_text):
            recognized_text = WAKE_PHRASE
        return completed, recognized_text, word_confidences

    @staticmethod
    def _debug_result(
        result_type: str,
        recognized_text: str,
        new_detection: bool = False,
        wake_phrase: str = WAKE_PHRASE,
        word_confidences: tuple[tuple[str, float], ...] = (),
        candidate_started: bool = False,
        candidate_confirmed: bool = False,
        candidate_duration_ms: float | None = None,
        candidate_cancel_reason: str | None = None,
        detection_latency_ms: float | None = None,
        match_mode: str = "contains",
        prefix_matched: bool = False,
        candidate_rejection_reason: str | None = None,
        candidate_observed_sample: int | None = None,
    ) -> WakeDebugResult:
        normalized_text = normalize_for_wake_match(recognized_text)
        matched, prefix_matched, reason = match_wake_phrase(
            recognized_text,
            wake_phrase,
            match_mode,
        )
        return WakeDebugResult(
            result_type=result_type,
            recognized_text=recognized_text,
            normalized_text=normalized_text,
            matched=matched,
            reason=reason,
            new_detection=new_detection,
            wake_phrase=wake_phrase,
            word_confidences=word_confidences,
            candidate_started=candidate_started,
            candidate_confirmed=candidate_confirmed,
            candidate_duration_ms=candidate_duration_ms,
            candidate_cancel_reason=candidate_cancel_reason,
            detection_latency_ms=detection_latency_ms,
            match_mode=match_mode,
            prefix_matched=prefix_matched,
            candidate_rejection_reason=candidate_rejection_reason,
            candidate_observed_sample=candidate_observed_sample,
        )

    def _detection_diagnostics(
        self,
        result_type: str,
        recognized_text: str,
        detection_mode: str,
        stability_ms: int,
        match_mode: str,
        now: float,
        observation_sample: int | None,
    ) -> dict[str, Any]:
        if detection_mode not in {"partial", "stable", "stable_or_final", "final"}:
            raise ValueError(f"지원하지 않는 호출어 감지 방식입니다: {detection_mode}")
        if stability_ms <= 0:
            raise ValueError("안정화 시간은 0보다 커야 합니다.")

        if self._detected:
            return {}

        matched, _, match_reason = match_wake_phrase(
            recognized_text,
            self.wake_phrase,
            match_mode,
        )
        candidate_started = False
        candidate_confirmed = False
        candidate_duration_ms: float | None = None
        candidate_cancel_reason: str | None = None
        candidate_rejection_reason: str | None = None
        detection_latency_ms: float | None = None
        candidate_observed_sample = self._candidate_observed_sample

        if matched:
            if self._candidate_started_at is None:
                self._candidate_started_at = now
                self._candidate_observed_sample = observation_sample
                candidate_observed_sample = observation_sample
                candidate_started = True
            candidate_duration_ms = max(
                0.0, (now - self._candidate_started_at) * 1000.0
            )
        elif self._candidate_started_at is not None:
            candidate_duration_ms = max(
                0.0, (now - self._candidate_started_at) * 1000.0
            )
            preserve_candidate = (
                detection_mode in {"stable", "stable_or_final"} and result_type in {"result", "final"}
            )
            if preserve_candidate:
                candidate_rejection_reason = (
                    "완료 결과는 stable partial 후보 취소 조건으로 사용하지 않습니다."
                )
            else:
                displayed_text = normalize_for_wake_match(recognized_text) or "<empty>"
                raw_text = recognized_text.strip() or "<empty>"
                candidate_cancel_reason = (
                    f"인식 결과가 '{raw_text}' (정규화: '{displayed_text}')로 변경되어 "
                    f"'{self.wake_phrase}' 후보가 취소됨: {match_reason}"
                )
                self._candidate_started_at = None
                self._candidate_observed_sample = None
                candidate_observed_sample = None
        elif not matched:
            candidate_rejection_reason = match_reason

        if detection_mode == "partial":
            eligible = matched
        elif detection_mode == "stable_or_final" and result_type in {"result", "final"}:
            eligible = matched
        elif detection_mode in {"stable", "stable_or_final"}:
            eligible = (
                matched
                and result_type == "partial"
                and candidate_duration_ms is not None
                and candidate_duration_ms >= stability_ms
            )
        else:
            eligible = matched and result_type in {"result", "final"}

        new_detection = bool(eligible and matched)
        if new_detection:
            self._detected = True
            candidate_confirmed = True
            detection_latency_ms = candidate_duration_ms or 0.0
            self._candidate_started_at = None

        return {
            "new_detection": new_detection,
            "candidate_started": candidate_started,
            "candidate_confirmed": candidate_confirmed,
            "candidate_duration_ms": candidate_duration_ms,
            "candidate_cancel_reason": candidate_cancel_reason,
            "detection_latency_ms": detection_latency_ms,
            "candidate_rejection_reason": candidate_rejection_reason,
            "candidate_observed_sample": candidate_observed_sample,
        }

    def process_frame(self, frame: np.ndarray) -> WakeDetection | None:
        """Feed one PCM frame; inspect both partial and completed utterances."""
        if self._detected:
            return None
        _, recognized_text, _ = self._recognize_frame(frame)
        if not contains_exact_wake_phrase(recognized_text, self.wake_phrase):
            return None

        self._detected = True
        return WakeDetection(
            recognized_text=recognized_text,
            phrase=self.wake_phrase,
        )

    def process_frame_debug(
        self,
        frame: np.ndarray,
        detection_mode: str = "partial",
        stability_ms: int = 300,
        match_mode: str = "contains",
        now: float | None = None,
        observation_sample: int | None = None,
    ) -> WakeDebugResult:
        """Inspect Vosk results and apply the selected KWS confirmation strategy."""
        completed, recognized_text, word_confidences = self._recognize_frame(frame)
        diagnostics = self._detection_diagnostics(
            "result" if completed else "partial",
            recognized_text,
            detection_mode,
            stability_ms,
            match_mode,
            time.monotonic() if now is None else now,
            observation_sample,
        )
        return self._debug_result(
            "result" if completed else "partial",
            recognized_text,
            wake_phrase=self.wake_phrase,
            word_confidences=word_confidences,
            match_mode=match_mode,
            **diagnostics,
        )

    def finalize_debug(
        self,
        detection_mode: str = "partial",
        stability_ms: int = 300,
        match_mode: str = "contains",
        now: float | None = None,
        observation_sample: int | None = None,
    ) -> WakeDebugResult:
        """Read Vosk's final pending text when the diagnostic session ends."""
        recognized_text, word_confidences = self._parse_result(
            self._recognizer.FinalResult(),
            "text",
        )
        if self._recovery is not None and is_jarvis_pronunciation(recognized_text):
            recognized_text = WAKE_PHRASE
        diagnostics = self._detection_diagnostics(
            "final",
            recognized_text,
            detection_mode,
            stability_ms,
            match_mode,
            time.monotonic() if now is None else now,
            observation_sample,
        )
        return self._debug_result(
            "final",
            recognized_text,
            wake_phrase=self.wake_phrase,
            word_confidences=word_confidences,
            match_mode=match_mode,
            **diagnostics,
        )

    def reset(self) -> None:
        """Start a fresh local recognition episode."""
        self._recognizer.Reset()
        self._detected = False
        self._candidate_started_at = None
        self._candidate_observed_sample: int | None = None
