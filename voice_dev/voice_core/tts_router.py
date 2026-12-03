"""Route voice notices and track one prompt/output generation in the main loop."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import subprocess
import tempfile
import time
import uuid
import wave
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from voice_core.command_schema import (
    Beverage, Intent, InternalCommand, PourMode, TableRegion, ValidationStatus, target_percent,
)
from voice_core.dialogue import DELIVERY_OBJECT_QUESTION, MEAL_COUNT_QUESTION, Notice, TISSUE_SEAT_QUESTION, WATER_SEAT_QUESTION
from voice_core.object_vocabulary import OBJECT_NAMES
from voice_core.tts_player import PlaybackPriority, TTSPlayer

LOGGER = logging.getLogger(__name__)
FIXED = {
    Notice.ASK_PEOPLE_OR_SEATS: "ask_people_or_seats",
    Notice.ASK_SEAT: "ask_seat",
    Notice.ASK_LEVEL: "ask_level",
    Notice.CONFIRM_MEAL_COMPLETE: "confirm_meal_complete",
    Notice.COMMAND_CANCELLED: "cancelled",
    Notice.DIALOGUE_TIMEOUT: "timeout",
}
REJECTED = {
    "PEOPLE_LIMIT": "people_limit", "SEAT_LIMIT": "seat_limit", "SINGLE_SEAT": "single_seat",
    "MULTIPLE_INTENTS": "multiple_intents", "BUSY": "busy", "STOPPED": "stopped",
    "NO_ACTIVE_TASK": "no_active_task", "INVALID_DIALOGUE_REPLY": "retry",
    "CLARIFY_REQUEST": "clarify_request", "UNRECOGNIZED_COMMAND": "retry",
}
@dataclass(frozen=True)
class Speech:
    asset: str
    text: str | None = None


def command_readback(command: InternalCommand, *, question: bool = False) -> str | None:
    if command.validation_status != ValidationStatus.READY:
        return None

    intent = command.intent
    seats = ", ".join(f"{seat}번" for seat in command.target_seats)
    region = {
        TableRegion.LEFT: "식탁 왼쪽",
        TableRegion.RIGHT: "식탁 오른쪽",
        TableRegion.CENTER: "식탁 중앙",
    }.get(command.target_region, "")
    location = f"{seats} 자리" if seats else region

    if intent == Intent.SET_TABLE:
        if not question and command.people_count is not None:
            return f"네, {command.people_count}명 준비하겠습니다."
        target = location if seats else f"{command.people_count}인분"
        task = f"{target} 식사 준비"
    elif intent == Intent.POUR:
        if command.beverage != Beverage.WATER or not seats:
            return None
        if command.target_ratio is None:
            return f"네, {location}로 가져다드리겠습니다."
        return (f"네, {location}에 물을 "
                f"{target_percent(command.target_ratio)}퍼센트까지 따르겠습니다.")
    elif intent == Intent.CLEAR_TABLE:
        task = "식탁 정리"
    elif intent == Intent.FETCH_TISSUE:
        if not question:
            return f"네, {location}로 가져다드리겠습니다." if seats else "네, 휴지 가져오겠습니다."
        task = "휴지 가져오기"
    elif intent == Intent.WIPE_TABLE:
        task = f"{location} 닦기"
    elif intent in {Intent.SELECT_OBJECT, Intent.MOVE_OBJECT}:
        if command.object_id is None:
            return None
        code, _, number = command.object_id.partition("-")
        kind = OBJECT_NAMES.get(code)
        object_name = f"{kind} {number}번" if kind else f"객체 {command.object_id}"
        task = (f"{object_name} 선택" if intent == Intent.SELECT_OBJECT
                else f"{object_name}을 {location}으로 옮기기")
    else:
        return None
    if question:
        return f"{task} 작업을 실행할까요?"
    return f"네, {task} 작업을 실행하겠습니다."


def speech_for(notice: Notice, command: InternalCommand) -> Speech | None:
    if notice == Notice.ASK_PEOPLE_OR_SEATS and command.clarification_question == MEAL_COUNT_QUESTION:
        return Speech("ask_meal_count", MEAL_COUNT_QUESTION)
    if notice == Notice.ASK_SEAT:
        text = command.clarification_question
        if text == WATER_SEAT_QUESTION:
            return Speech("ask_water_delivery_seat", text)
        if text == TISSUE_SEAT_QUESTION:
            return Speech("ask_tissue_delivery_seat", text)
    if notice == Notice.ASK_OBJECT and command.clarification_question == DELIVERY_OBJECT_QUESTION:
        return Speech("ask_delivery_object", DELIVERY_OBJECT_QUESTION)
    if notice in {Notice.ASK_BEVERAGE, Notice.ASK_OBJECT, Notice.ASK_LOCATION, Notice.CONFIRM_COMMAND}:
        if not command.clarification_question:
            raise ValueError("필수 확인 질문이 없습니다.")
        return Speech(notice.value.lower(), command.clarification_question)
    if notice == Notice.CONFIRM_POUR:
        return Speech("confirm_pour_exact", pour_question(command))
    if notice == Notice.COMMAND_READY:
        text = command_readback(command)
        if text is None:
            return None
        if (command.intent in {Intent.POUR, Intent.FETCH_TISSUE} and command.target_ratio is None
                and len(command.target_seats) == 1 and command.target_seats[0] in (1, 2, 3)):
            return Speech(f"deliver_to_seat_{command.target_seats[0]}", text)
        return Speech("command_readback", text)
    if notice == Notice.COMMAND_REJECTED:
        if command.rejection_code in {"PEOPLE_LIMIT", "SEAT_LIMIT"} and command.rejection_reason:
            return Speech(REJECTED[command.rejection_code], command.rejection_reason)
        if (command.missing_fields == ("intent_detail",) and not command.safety_block_reason
                and command.rejection_code != "UNRECOGNIZED_COMMAND"):
            return Speech("clarify_request")
        return Speech(REJECTED.get(command.rejection_code, "unsupported"))
    if notice == Notice.CONFIRMATION_DENIED:
        return Speech("clear_hold" if command.intent == Intent.CLEAR_TABLE else "confirmation_denied")
    return Speech(FIXED[notice])


def pour_question(command: InternalCommand) -> str:
    if (
        command.intent != Intent.POUR or command.pour_mode != PourMode.TARGET_LEVEL
        or command.beverage != Beverage.WATER or command.target_ratio is None
        or not 0 < command.target_ratio <= 1 or len(command.target_seats) != 1
        or command.target_seats[0] not in (1, 2, 3, 4) or command.safety_block_reason
    ):
        raise ValueError("구체적인 따르기 확인 질문에 필요한 검증값이 없습니다.")
    return (f"{command.target_seats[0]}번 자리에 물을 "
            f"{target_percent(command.target_ratio)}% 수위까지 따를까요?")


def validate_asset(path: Path) -> None:
    with wave.open(str(path), "rb") as wav:
        frames = wav.getnframes()
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (
            1, 2, 24_000, "NONE"
        ) or not frames:
            raise ValueError(f"Invalid 24 kHz PCM16 mono TTS asset: {path}")
        pcm = wav.readframes(frames)
        if len(pcm) != frames * 2 or not any(pcm):
            raise ValueError(f"Truncated or silent TTS asset: {path}")


def validate_fixed_assets(directory: Path) -> None:
    names = (
        set(FIXED.values()) | set(REJECTED.values()) |
        {"wake", "release", "set_seats", "clear_table", "clear_hold", "unsupported",
         "confirmation_denied", *(f"meal_{i}" for i in range(1, 5))}
    )
    for name in sorted(names):
        validate_asset(directory / f"{name}.wav")


class QuestionCache:
    """Used by a single synthesis worker. Keep a bounded disk cache across runs."""

    def __init__(self, directory: Path, python: Path, helper: Path, *, timeout: float = 8.0,
                 max_bytes: int = 12 * 1024 * 1024) -> None:
        if not python.is_file() or not helper.is_file():
            raise ValueError("TTS 질문 합성용 .venv-tts 실행 환경을 찾을 수 없습니다.")
        self.directory = directory
        self.python = python
        self.helper = helper
        self.timeout = timeout
        self.max_bytes = max_bytes

    def get(self, text: str) -> Path:
        text = re.sub(r"(?<!\d)2\s*번", "이번", text)
        self.directory.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha256(("ko-KR-SunHiNeural:pcm24k:v1:" + text).encode()).hexdigest()
        path = self.directory / f"{key}.wav"
        if path.is_file():
            try:
                validate_asset(path)
                if path.stat().st_size > self.max_bytes:
                    raise ValueError("Cached question exceeds cache capacity")
            except (OSError, EOFError, wave.Error, ValueError):
                path.unlink(missing_ok=True)
            else:
                path.touch()
                self._trim(path)
                return path

        with tempfile.TemporaryDirectory(dir=self.directory) as temp_dir:
            output = Path(temp_dir) / "question.wav"
            env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
            subprocess.run(
                [str(self.python), str(self.helper), str(output), text],
                check=True, timeout=self.timeout, stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
            )
            validate_asset(output)
            if output.stat().st_size > self.max_bytes:
                raise ValueError("TTS question exceeds cache capacity")
            self._trim(path, output.stat().st_size)
            output.replace(path)
        return path

    def _trim(self, keep: Path, reserve: int = 0) -> None:
        entries = [(path, path.stat()) for path in self.directory.glob("*.wav")]
        total = sum(info.st_size for _, info in entries) + reserve
        for path, info in sorted(entries, key=lambda entry: entry[1].st_mtime_ns):
            if total <= self.max_bytes:
                break
            if path != keep:
                path.unlink(missing_ok=True)
                total -= info.st_size


@dataclass(frozen=True)
class Cue:
    request_id: str
    question_id: str | None
    generation: int
    session_id: str | None
    command_id: str | None
    notice: str
    wait_seconds: float | None


@dataclass(frozen=True)
class Completion:
    cue: Cue
    at: float
    error: str | None = None


class TTSRouter:
    """Match worker events to the single current cue without waiting in the audio loop."""

    def __init__(self, player: TTSPlayer, cache: QuestionCache, *,
                 playback_timeout: float = 10.0, tail: float = 0.2) -> None:
        self.player = player
        self.cache = cache
        self.playback_timeout = playback_timeout
        self.tail = tail
        self.generation = 0
        self.quiet_until = 0.0
        self.cue: Cue | None = None
        self._speech: Speech | None = None
        self._deadline = 0.0
        self._synthesis: Future[Path] | None = None
        self._synth_cue: Cue | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice-tts-synthesis")
        self._sequence = 0
        self._immediate_error: str | None = None

    def speak(self, speech: Speech, *, notice: str, session_id: str | None = None,
              command_id: str | None = None, wait_seconds: float | None = None,
              priority: int = PlaybackPriority.NORMAL) -> Cue:
        now = time.monotonic()
        if self.cue is not None:
            self.invalidate(now)
        question_id = uuid.uuid4().hex if wait_seconds is not None else None
        cue = Cue(uuid.uuid4().hex, question_id, self.generation, session_id, command_id, notice, wait_seconds)
        fallback = {
            "ask_meal_count": "ask_people_or_seats",
            "ask_water_delivery_seat": "ask_seat",
            "ask_tissue_delivery_seat": "ask_seat",
        }.get(speech.asset)
        if fallback is not None or speech.asset == "ask_delivery_object" or speech.asset.startswith("deliver_to_seat_"):
            asset_dir = getattr(self.player, "asset_dir", None)
            if asset_dir is not None:
                names = (speech.asset, fallback) if fallback is not None else (speech.asset,)
                for name in names:
                    try:
                        validate_asset(asset_dir / f"{name}.wav")
                    except (OSError, EOFError, wave.Error, ValueError):
                        continue
                    speech = Speech(name)
                    break
        self.cue, self._speech = cue, speech
        print(f"[TTS REQUEST] notice={notice} asset={speech.asset} request={cue.request_id} "
              f"session={session_id} generation={cue.generation} "
              f"dynamic={speech.text is not None} monotonic={now:.6f}")
        self._deadline = now + self.playback_timeout
        self._immediate_error = None
        if speech.text is None:
            if not self._enqueue(cue, speech.asset, priority=priority):
                self._immediate_error = "playback request rejected"
        elif self._synthesis is not None and not self._synthesis.done():
            self._immediate_error = "previous synthesis is still being cancelled"
        else:
            self._synthesis = self._executor.submit(self.cache.get, speech.text)
            self._synth_cue = cue
            self._deadline = now + self.cache.timeout
        return cue

    def _enqueue(self, cue: Cue, asset: str, *, path: Path | None = None,
                 priority: int = PlaybackPriority.NORMAL) -> bool:
        return self.player.play(asset, priority, cue.generation, request_id=cue.request_id, path=path)

    def invalidate(self, now: float | None = None, *, reason: str = "generation change") -> None:
        now = time.monotonic() if now is None else now
        if self.cue is not None:
            print(f"[TTS CANCEL REQUEST] notice={self.cue.notice} request={self.cue.request_id} "
                  f"generation={self.cue.generation} reason={reason} monotonic={now:.6f}")
        if self.cue is not None or self.player.status().current is not None:
            self.quiet_until = max(self.quiet_until, now + self.tail)
        self.generation += 1
        self.player.invalidate(self.generation)
        if self._synthesis is not None:
            self._synthesis.cancel()
        self._synth_cue = None
        self.cue = None
        self._immediate_error = None

    def blocked(self, now: float) -> bool:
        return self.cue is not None or self.player.is_playing() or now < self.quiet_until

    def _playback_tail(self, asset: str, status: str) -> float:
        if asset == "home_arrived" and status == "finished":
            return min(self.tail, 0.12)
        return self.tail

    def poll(self, now: float) -> Completion | None:
        cue = self.cue
        events = self.player.events(after=self._sequence)
        for event in events:
            self._sequence = event.sequence
            if event.kind in {"finished", "cancelled", "failed"}:
                # A cancelled stream can close after a new generation has
                # already invalidated its cue. Its speaker tail still matters.
                tail = self._playback_tail(event.request.name, event.kind)
                self.quiet_until = max(self.quiet_until, event.monotonic_time + tail)
            print(f"[TTS PLAYBACK] status={event.kind} asset={event.request.name} "
                  f"request={event.request.request_id} generation={event.request.generation_id} "
                  f"monotonic={event.monotonic_time:.6f} detail={event.detail!r}")
        if cue is not None:
            for event in events:
                if event.request.request_id != cue.request_id or event.request.generation_id != cue.generation:
                    continue
                if event.kind == "finished" and event.monotonic_time <= self._deadline:
                    return self._complete(cue, event.monotonic_time,
                                          tail=self._playback_tail(event.request.name, event.kind))
                if event.kind in {"cancelled", "failed", "discarded"}:
                    return self._complete(cue, now, event.detail or event.kind)

        future = self._synthesis
        if future is not None and future.done():
            synth_cue = self._synth_cue
            self._synthesis, self._synth_cue = None, None
            if synth_cue is not None and synth_cue == cue and now < self._deadline:
                try:
                    path = future.result()
                except Exception as exc:
                    LOGGER.warning("TTS synthesis failed: %s", type(exc).__name__)
                    return self._complete(cue, now, "question synthesis failed")
                assert self._speech is not None
                if not self._enqueue(cue, self._speech.asset, path=path):
                    return self._complete(cue, now, "playback request rejected")
                self._deadline = now + self.playback_timeout

        if cue is not None and self._immediate_error:
            return self._complete(cue, now, self._immediate_error)
        if cue is not None and now >= self._deadline:
            self.invalidate(now, reason="timeout")
            return Completion(cue, now, "synthesis or playback timed out")
        return None

    def _complete(self, cue: Cue, at: float, error: str | None = None,
                  *, tail: float | None = None) -> Completion:
        self.cue = None
        self._immediate_error = None
        self.quiet_until = max(self.quiet_until, at + (self.tail if tail is None else tail))
        return Completion(cue, at, error)

    def shutdown(self) -> None:
        self.invalidate()
        try:
            self.player.shutdown()
        finally:
            self._executor.shutdown(wait=True, cancel_futures=True)
