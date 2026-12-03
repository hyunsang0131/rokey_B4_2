"""Session-scoped voice pipeline state machine."""

from __future__ import annotations

import math
import re
import time
import unicodedata
import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING

from voice_core.command_schema import ValidationStatus

if TYPE_CHECKING:
    from voice_core.dialogue import PendingDialogue


class VoiceState(str, Enum):
    IDLE = "IDLE"
    CAPTURING = "CAPTURING"
    TRANSCRIBING = "TRANSCRIBING"
    PARSING = "PARSING"
    VALIDATING = "VALIDATING"
    WAITING_COMMAND = "WAITING_COMMAND"
    WAITING_CLARIFICATION = "WAITING_CLARIFICATION"
    WAITING_CONFIRMATION = "WAITING_CONFIRMATION"
    ERROR = "ERROR"


class TranscriptionStatus(str, Enum):
    STALE = "STALE"
    WAITING_COMMAND = "WAITING_COMMAND"
    COMMAND = "COMMAND"
    EMPTY = "EMPTY"


_CANONICAL_WAKE = ("자비스", "jarvis")
# "자비 있어" is the same normalized spelling as "자비있어".
_OBSERVED_WAKE_ALIASES = ("자비있어", "차비스", "하비스", "자비", "차비", "샤비쓰", "짜비스", "사비스")
_ADDITIONAL_WAKE_ALIASES = ("자비쓰", "쟈비스", "쟈비쓰", "샤비스", "자비즈", "차비쓰", "하비쓰")
_WHOLE_ONLY_WAKE_ALIASES = {"자비있어", "자비", "차비", "짜비스", "사비스"}


def _wake_pattern(words: tuple[str, ...]) -> re.Pattern[str]:
    forms = [r"[\W_]*".join(map(re.escape, word.replace(" ", ""))) for word in sorted(words, key=len, reverse=True)]
    return re.compile(r"^[\W_]*(?P<phrase>" + "|".join(forms) + r")(?=$|[\W_])", re.IGNORECASE)


_WAKE_PREFIX_PATTERN = _wake_pattern(_CANONICAL_WAKE)
_WAKE_MISTRANSCRIPTIONS = {
    _CANONICAL_WAKE: _wake_pattern(_OBSERVED_WAKE_ALIASES + _ADDITIONAL_WAKE_ALIASES),
    ("헬로 로키", "hello rocky"): _wake_pattern(("헬로 루키", "헬로우 루키", "헬로우 로키")),
}
_WAKE_RECOVERY_TAIL_MS = 350
_COMMAND_EVIDENCE_TAIL_MS = 600
_WAKE_RECOVERY_MAX_VOICED_MS = 650
_WAKE_RECOVERY_MAX_LEAD_MS = 400
_KWS_LATE_CANDIDATE_MS = 300
_KWS_LATE_CONFIRMATION_MS = 650


@dataclass(frozen=True)
class WakeTiming:
    candidate_sample: int
    confirmed_sample: int
    speech_start_sample: int
    speech_end_sample: int
    sample_rate: int

    @property
    def post_confirmation_ms(self) -> float | None:
        # A voiced span and a KWS observation must actually overlap.
        if not (self.speech_start_sample <= self.candidate_sample <= self.speech_end_sample
                and self.candidate_sample <= self.confirmed_sample):
            return None
        return max(0, self.speech_end_sample - self.confirmed_sample) * 1000 / self.sample_rate

    @property
    def supports_wake_only_alias(self) -> bool:
        if not (self.speech_start_sample <= self.candidate_sample <= self.confirmed_sample
                and 0 < self.speech_end_sample - self.speech_start_sample
                <= _WAKE_RECOVERY_MAX_VOICED_MS * self.sample_rate / 1000):
            return False
        if self.candidate_sample > self.speech_end_sample:
            # Stable KWS can observe the candidate during trailing silence.
            return (
                self.candidate_sample - self.speech_end_sample
                <= _KWS_LATE_CANDIDATE_MS * self.sample_rate / 1000
                and self.confirmed_sample - self.speech_end_sample
                <= _KWS_LATE_CONFIRMATION_MS * self.sample_rate / 1000
            )
        return (
            self.post_confirmation_ms <= _WAKE_RECOVERY_TAIL_MS
            and self.candidate_sample - self.speech_start_sample
            <= _WAKE_RECOVERY_MAX_LEAD_MS * self.sample_rate / 1000
        )

    @property
    def supports_alias_prefix(self) -> bool:
        return (
            self.post_confirmation_ms is not None
            and self.candidate_sample - self.speech_start_sample
            <= _WAKE_RECOVERY_MAX_LEAD_MS * self.sample_rate / 1000
            and self.speech_end_sample - self.candidate_sample
            >= _COMMAND_EVIDENCE_TAIL_MS * self.sample_rate / 1000
        )



@dataclass(frozen=True)
class StateTransition:
    timestamp: str
    monotonic_time: float
    session_id: str | None
    previous: VoiceState
    current: VoiceState


@dataclass(frozen=True)
class TranscriptionDecision:
    status: TranscriptionStatus
    session_id: str
    raw_text: str
    command_text: str | None = None
    wake_phrase_removed: str | None = None
    wake_recovery: str | None = None


def leading_wake_phrase(text: str) -> str | None:
    """Return a supported literal wake spelling only when it is at the start."""
    match = _WAKE_PREFIX_PATTERN.match(text)
    return None if match is None else match.group("phrase")


def strip_leading_wake_phrase(text: str) -> str | None:
    """Remove a literal leading Korean or English wake phrase only."""
    match = _WAKE_PREFIX_PATTERN.match(text)
    if match is None:
        return None

    return _after_wake(text, match)


def _after_wake(text: str, match: re.Match[str]) -> str:
    cursor = match.end()
    while cursor < len(text) and (
        text[cursor].isspace() or text[cursor] == "_" or unicodedata.category(text[cursor]).startswith("P")
    ):
        cursor += 1
    return text[cursor:].strip()


DIALOGUE_WAIT_STATES = {VoiceState.WAITING_CLARIFICATION, VoiceState.WAITING_CONFIRMATION}


class VoiceStateMachine:
    """Reject invalid transitions and fence asynchronous results by session ID."""

    _ALLOWED = {
        VoiceState.IDLE: {VoiceState.CAPTURING, VoiceState.WAITING_COMMAND},
        VoiceState.CAPTURING: {VoiceState.TRANSCRIBING, VoiceState.WAITING_COMMAND,
                              *DIALOGUE_WAIT_STATES, VoiceState.ERROR},
        VoiceState.TRANSCRIBING: {
            VoiceState.IDLE,
            VoiceState.PARSING,
            VoiceState.WAITING_COMMAND,
            VoiceState.ERROR,
        },
        VoiceState.PARSING: {VoiceState.VALIDATING, VoiceState.ERROR},
        VoiceState.VALIDATING: {VoiceState.IDLE, VoiceState.ERROR, *DIALOGUE_WAIT_STATES},
        VoiceState.WAITING_CLARIFICATION: {VoiceState.CAPTURING, VoiceState.ERROR},
        VoiceState.WAITING_CONFIRMATION: {VoiceState.CAPTURING, VoiceState.ERROR},
        VoiceState.WAITING_COMMAND: {
            VoiceState.CAPTURING,
            VoiceState.IDLE,
            VoiceState.ERROR,
        },
        VoiceState.ERROR: {VoiceState.IDLE},
    }

    def __init__(
        self, follow_up_timeout_seconds: float = 5.0,
        dialogue_timeout_seconds: float = 20.0,
        *, continuous_command_seconds: float = 0.0,
        wake_phrases: tuple[str, ...] = _CANONICAL_WAKE,
    ) -> None:
        if follow_up_timeout_seconds <= 0:
            raise ValueError("follow_up_timeout_seconds must be positive")
        if not math.isfinite(dialogue_timeout_seconds) or dialogue_timeout_seconds <= 0:
            raise ValueError("dialogue_timeout_seconds must be finite and positive")
        if not math.isfinite(continuous_command_seconds) or continuous_command_seconds < 0:
            raise ValueError("continuous_command_seconds must be finite and nonnegative")
        self._wake_prefix = _wake_pattern(wake_phrases)
        embedded_forms = [re.escape(phrase).replace(r"\ ", r"\s*") for phrase in wake_phrases]
        self._embedded_wake = re.compile(
            r"(?<!\w)(?:" + "|".join(embedded_forms) + r")(?!\w)",
            re.IGNORECASE,
        )
        self._wake_alias = _WAKE_MISTRANSCRIPTIONS.get(wake_phrases)
        self.continuous_command_seconds = continuous_command_seconds
        self.continuous_deadline: float | None = None
        self.dialogue_timeout_seconds = dialogue_timeout_seconds
        self.pending_dialogue: PendingDialogue | None = None
        self.follow_up_timeout_seconds = follow_up_timeout_seconds
        self.state = VoiceState.IDLE
        self.session_id: str | None = None
        self.waiting_deadline: float | None = None
        self.waiting_started_at: float | None = None
        self.last_follow_up_wait_seconds: float | None = None
        self.transitions: list[StateTransition] = []

    def _transition(self, target: VoiceState) -> None:
        if target not in self._ALLOWED[self.state]:
            raise RuntimeError(f"허용되지 않은 상태 전환입니다: {self.state} -> {target}")
        previous = self.state
        self.state = target
        self.transitions.append(
            StateTransition(
                timestamp=datetime.now(timezone.utc).isoformat(),
                monotonic_time=time.monotonic(),
                session_id=self.session_id,
                previous=previous,
                current=target,
            )
        )

    def begin_capture(self) -> str:
        """Start a wake-word or follow-up command capture session."""
        if self.state == VoiceState.IDLE:
            self.session_id = uuid.uuid4().hex
        elif self.state not in {VoiceState.WAITING_COMMAND, *DIALOGUE_WAIT_STATES}:
            raise RuntimeError(f"현재 상태에서는 녹음을 시작할 수 없습니다: {self.state}")
        if self.state != VoiceState.WAITING_COMMAND:
            self.waiting_deadline = None
            self.waiting_started_at = None
        self.last_follow_up_wait_seconds = None
        self._transition(VoiceState.CAPTURING)
        assert self.session_id is not None
        return self.session_id

    def start_command_window(self, now: float) -> None:
        self.continuous_deadline = (
            now + self.continuous_command_seconds if self.continuous_command_seconds else None
        )

    def wait_for_next_command(self, now: float, *, renew: bool = False,
                              after_tts: bool = False) -> str | None:
        if (self.state != VoiceState.IDLE or self.continuous_deadline is None
                or (not renew and now >= self.continuous_deadline)):
            return None
        if renew:
            self.start_command_window(now)
        self.session_id = uuid.uuid4().hex
        self.waiting_started_at = None if after_tts else now
        self.waiting_deadline = None if after_tts else self.continuous_deadline
        self._transition(VoiceState.WAITING_COMMAND)
        return self.session_id

    def resume_waiting_command(self, session_id: str) -> bool:
        """Discard a short first-command capture without renewing its deadline."""
        if (self.session_id != session_id or self.state != VoiceState.CAPTURING
                or self.waiting_deadline is None):
            return False
        self._transition(VoiceState.WAITING_COMMAND)
        return True

    def begin_transcription(self, session_id: str) -> bool:
        """Move the active capture to STT; return False for stale sessions."""
        if session_id != self.session_id or self.state != VoiceState.CAPTURING:
            return False
        self._transition(VoiceState.TRANSCRIBING)
        return True

    def has_leading_wake(self, text: str) -> bool:
        return self._wake_prefix.match(text) is not None

    def complete_transcription(
        self,
        session_id: str,
        raw_text: str,
        now: float | None = None,
        wake_detected: bool = False,
        parse_command: bool = False,
        wake_timing: WakeTiming | None = None,
        allow_wakeless_command: bool = False,
    ) -> TranscriptionDecision:
        """Apply an STT result only to its originating session."""
        if session_id != self.session_id or self.state != VoiceState.TRANSCRIBING:
            return TranscriptionDecision(TranscriptionStatus.STALE, session_id, raw_text)

        text = raw_text.strip()
        literal = self._wake_prefix.match(text)
        alias = self._wake_alias.match(text) if literal is None and self._wake_alias is not None else None
        wake_match = literal or alias
        remainder = _after_wake(text, wake_match) if wake_match is not None else None

        if self.waiting_deadline is not None and (
            remainder == "" or (alias is not None and not wake_detected)
        ):
            verified = wake_detected and wake_timing is not None and wake_timing.supports_wake_only_alias
            self._transition(VoiceState.WAITING_COMMAND)
            return TranscriptionDecision(
                TranscriptionStatus.WAITING_COMMAND, session_id, raw_text,
                wake_recovery="repeat_wake" if verified else "unverified_repeat",
            )

        first_command_wait = self.waiting_deadline is not None
        # For uncertain replies during the existing window, retain its budget.
        recovery = None
        command = None
        wake_phrase = None
        if wake_detected:
            if literal:
                wake_phrase = literal.group("phrase")
                command = remainder
            elif alias:
                compact = re.sub(r"[\W_]", "", alias.group("phrase"))
                if remainder == "" and wake_timing is not None and wake_timing.supports_wake_only_alias:
                    recovery = "wake_only_alias"
                elif (remainder and compact not in _WHOLE_ONLY_WAKE_ALIASES
                      and wake_timing is not None and wake_timing.supports_alias_prefix):
                    wake_phrase = alias.group("phrase")
                    command = remainder
                else:
                    recovery = "repeat_command"
            elif not first_command_wait and self._embedded_wake.search(text):
                # A verified wake inside the initial transcript marks mixed
                # pre-roll. Re-ask instead of submitting or guessing a split.
                recovery = "repeat_command"
            # A follow-up already has an open command window. A stray KWS
            # match must not require the command to contain speech after it.
            elif wake_timing is not None and (
                not text or (not first_command_wait and not allow_wakeless_command and (
                    wake_timing.post_confirmation_ms is None
                    or wake_timing.post_confirmation_ms < _COMMAND_EVIDENCE_TAIL_MS
                ))
            ):
                recovery = "repeat_command"

        if first_command_wait and recovery == "repeat_command":
            self._transition(VoiceState.WAITING_COMMAND)
            return TranscriptionDecision(
                TranscriptionStatus.WAITING_COMMAND, session_id, raw_text,
                wake_recovery="unverified_repeat",
            )

        self.waiting_deadline = None
        self.waiting_started_at = None
        if command == "" or recovery is not None:
            waiting_started_at = time.monotonic() if now is None else now
            self.waiting_started_at = waiting_started_at
            self.waiting_deadline = (
                waiting_started_at + self.follow_up_timeout_seconds
            )
            self._transition(VoiceState.WAITING_COMMAND)
            return TranscriptionDecision(
                TranscriptionStatus.WAITING_COMMAND,
                session_id,
                raw_text,
                wake_phrase_removed=wake_phrase,
                wake_recovery=recovery,
            )

        if not text:
            self.continuous_deadline = None
            self._transition(VoiceState.ERROR)
            self._transition(VoiceState.IDLE)
            self.session_id = None
            self.pending_dialogue = None
            return TranscriptionDecision(TranscriptionStatus.EMPTY, session_id, raw_text)

        command_text = text if command is None else command
        if parse_command:
            self._transition(VoiceState.PARSING)
        else:
            self._transition(VoiceState.IDLE)
            self.session_id = None
        return TranscriptionDecision(
            TranscriptionStatus.COMMAND,
            session_id,
            raw_text,
            command_text=command_text,
            wake_phrase_removed=wake_phrase,
        )

    def begin_validation(self, session_id: str) -> bool:
        """Move a matching parsed request to deterministic validation."""
        if session_id != self.session_id or self.state != VoiceState.PARSING:
            return False
        self._transition(VoiceState.VALIDATING)
        return True

    def resume_dialogue_capture(self, session_id: str) -> bool:
        pending = self.pending_dialogue
        if (pending is None or session_id != self.session_id
                or session_id != pending.command.session_id or self.state != VoiceState.CAPTURING):
            return False
        self.pending_dialogue = replace(pending, inflight_until=None)
        self._transition(
            VoiceState.WAITING_CONFIRMATION
            if pending.command.validation_status == ValidationStatus.CONFIRM_REQUIRED
            else VoiceState.WAITING_CLARIFICATION
        )
        return True

    def wait_for_dialogue(self, pending: PendingDialogue) -> None:
        if pending.command.session_id != self.session_id or self.state != VoiceState.VALIDATING:
            raise RuntimeError("Only the active validation can open a dialogue")
        self.pending_dialogue = pending
        self._transition(
            VoiceState.WAITING_CONFIRMATION
            if pending.command.validation_status == ValidationStatus.CONFIRM_REQUIRED
            else VoiceState.WAITING_CLARIFICATION
        )

    def complete_validation(self, session_id: str) -> bool:
        """Complete a matching validation and release its session."""
        if session_id != self.session_id or self.state != VoiceState.VALIDATING:
            return False
        self._transition(VoiceState.IDLE)
        self.session_id = None
        self.pending_dialogue = None
        return True

    def expire_follow_up(self, now: float | None = None) -> bool:
        """Return to IDLE when the follow-up command window has expired."""
        if self.state != VoiceState.WAITING_COMMAND or self.waiting_deadline is None:
            return False
        current_time = time.monotonic() if now is None else now
        if current_time < self.waiting_deadline:
            return False
        if self.waiting_started_at is not None:
            self.last_follow_up_wait_seconds = max(
                0.0,
                current_time - self.waiting_started_at,
            )
        self._transition(VoiceState.IDLE)
        self.session_id = None
        self.waiting_deadline = None
        self.waiting_started_at = None
        self.continuous_deadline = None
        self.pending_dialogue = None
        return True

    def fail(self, session_id: str, error_type: str) -> bool:
        """Reset a matching session after an error; ignore stale worker errors."""
        if session_id != self.session_id or self.state not in {
            VoiceState.CAPTURING,
            VoiceState.TRANSCRIBING,
            VoiceState.PARSING,
            VoiceState.VALIDATING,
            VoiceState.WAITING_COMMAND,
            *DIALOGUE_WAIT_STATES,
        }:
            return False
        if not error_type:
            raise ValueError("error_type must be provided")
        self._transition(VoiceState.ERROR)
        self._transition(VoiceState.IDLE)
        self.session_id = None
        self.waiting_deadline = None
        self.waiting_started_at = None
        self.continuous_deadline = None
        self.pending_dialogue = None
        return True
