"""CLI for the Phase 1 standalone speech-recognition prototype."""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import sys
import subprocess
import threading
import time
import uuid
import wave
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
import yaml
from dotenv import load_dotenv

from voice_core.audio_buffer import AudioBufferError, AudioRingBuffer
from voice_core.audio_input import AudioDeviceError, AudioInput, find_input_device
from voice_core.command_schema import (
    Beverage,
    InternalCommand,
    Intent,
    IntentAnalysis,
    ValidationStatus,
)
from voice_core.command_validator import CommandValidator
from voice_core.dialogue import (
    MEAL_COUNT_QUESTION, exact_clarification, exact_task_request, normalize_seat_phrase,
    Notice, PendingDialogue, approval_reply, clean_reply, command_analysis, corrected_object_id, merge_reply, question_for, reply_transcription_prompt,
)
from voice_core.intent_parser import IntentParseResult, IntentParser, normalize_command_text
from voice_core.llm_client import LLMClient, LLMClientError
from voice_core.llm_worker import LLMRequest, LLMResponse, LLMWorker
from voice_core.meal_vocabulary import is_repeated_transcript, uncertain_action_candidate
from voice_core.object_vocabulary import OBJECT_CLASS_HINTS, OBJECT_NAME_HINTS
from voice_core.performance_logger import PerformanceLogger
from voice_core.mock_workflow import MockWorkflow
from voice_core.mock_test import PRESETS, describe
from voice_core.speaker_resolver import SpeakerResolver
from voice_core.stop_audio import StopAudioPipeline
from voice_core.stop_detector import (
    KO_FINAL_MAX_GAP_SECONDS,
    KO_FINAL_PROFILE,
    OperationState,
    StopDetector,
    StopDetectorError,
    StopEvent,
    StopEventType,
    StopUpdate,
    normalize_stop_text,
)
from voice_core.state_machine import (
    DIALOGUE_WAIT_STATES,
    TranscriptionStatus,
    VoiceState,
    VoiceStateMachine,
    WakeTiming,
)
from voice_core.stt_client import STTClient, STTError, TranscriptionResult, encode_pcm_wav
from voice_core.tts_player import ASSET_DIR, PlaybackPriority, TTSPlayer, reply_pcm_frames
from voice_core.tts_router import (
    Cue, QuestionCache, Speech, TTSRouter, command_readback, speech_for, validate_fixed_assets,
)
from voice_core.vad import SileroVAD, SpeechSegment, VADModelError, VADUpdate
from voice_core.wav_diagnostics import StopWavCapture, wav_summary
from voice_core.whisper_stop_pipeline import STOP_ENDPOINT_MS, WhisperStopPipeline, is_exact_korean_stop
from voice_core.wake_detector import (
    WakeDebugResult,
    WakeModelError,
    WakeWordDetector,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path(__file__).parent / "config" / "voice_config.yaml"


@dataclass(frozen=True)
class _STTRequest:
    session_id: str
    pcm: np.ndarray
    submitted_at: float
    session_started_at: float
    speech_ended_at: float | None = None
    wake_detected: bool = True
    request_id: str | None = None
    wake_timing: WakeTiming | None = None
    diagnostic_wav: Path | None = None
    context_prompt: str | None = None


@dataclass(frozen=True)
class _STTResponse:
    session_id: str
    result: TranscriptionResult | None
    error: STTError | None
    worker_queue_wait_seconds: float
    stt_api_call_seconds: float
    completed_at: float
    session_started_at: float
    speech_ended_at: float | None = None
    wake_detected: bool = True
    request_id: str | None = None
    wake_timing: WakeTiming | None = None


class _VADProbabilityStats:
    """Aggregate VAD probabilities without emitting per-window diagnostics."""

    def __init__(self) -> None:
        self.reset()

    def add(self, update: VADUpdate) -> None:
        if update.probability is None:
            return
        probability = update.probability
        self.count += 1
        self.total += probability
        self.minimum = (
            probability
            if self.minimum is None
            else min(self.minimum, probability)
        )
        self.maximum = (
            probability
            if self.maximum is None
            else max(self.maximum, probability)
        )
        self.current = probability
        self.inference_seconds += update.inference_seconds or 0.0

    def summary(self) -> str:
        if not self.count:
            return "windows=0 probability=n/a"
        assert self.minimum is not None
        assert self.maximum is not None
        assert self.current is not None
        average = self.total / self.count
        average_inference_ms = 1000.0 * self.inference_seconds / self.count
        return (
            f"windows={self.count} prob_min={self.minimum:.3f} "
            f"prob_avg={average:.3f} prob_max={self.maximum:.3f} "
            f"prob_current={self.current:.3f} "
            f"avg_inference={average_inference_ms:.3f}ms"
        )

    def reset(self) -> None:
        self.count = 0
        self.total = 0.0
        self.minimum: float | None = None
        self.maximum: float | None = None
        self.current: float | None = None
        self.inference_seconds = 0.0


class _StopDebugStats:
    """Aggregate Vosk stop-frame diagnostics for one reporting interval."""

    def __init__(self) -> None:
        self.reset()

    def add(self, update: StopUpdate) -> None:
        self.frames += 1
        self.processing_seconds += update.frame_processing_seconds
        self.candidates += int(update.candidate_started)
        self.cancellations += int(update.candidate_cancel_reason is not None)
        self.duplicates += int(update.duplicate_blocked)
        self.events += int(update.event is not None)
        self.sample_index = update.audio_sample_index

    def add_audio_frame(
        self,
        frame: np.ndarray,
        sample_index: int,
        *,
        duplicate: bool = False,
        gap_samples: int = 0,
    ) -> None:
        samples = frame.reshape(-1).astype(np.float64)
        self.input_frames += 1
        self.input_samples += int(samples.size)
        self.sum_squares += float(np.dot(samples, samples))
        if samples.size:
            self.peak = max(self.peak, int(np.max(np.abs(samples))))
        if frame.dtype == np.int16:
            limits = np.iinfo(np.int16)
            self.saturation_samples += int(
                np.count_nonzero((frame == limits.min) | (frame == limits.max))
            )
        self.input_duplicates += int(duplicate)
        self.gap_samples += gap_samples
        self.sample_index = sample_index + frame.shape[0]

    def add_vad_update(self, update: VADUpdate) -> None:
        if update.probability is None:
            return
        probability = update.probability
        self.vad_windows += 1
        self.vad_probability_sum += probability
        self.vad_probability_min = (
            probability
            if self.vad_probability_min is None
            else min(self.vad_probability_min, probability)
        )
        self.vad_probability_max = (
            probability
            if self.vad_probability_max is None
            else max(self.vad_probability_max, probability)
        )
        self.vad_probability_current = probability

    def report(
        self,
        elapsed_seconds: float,
        operation: str,
        queue_overflow_count: int,
        input_overflow_count: int,
    ) -> str:
        average_ms = (
            1000.0 * self.processing_seconds / self.frames
            if self.frames
            else 0.0
        )
        rate = self.frames / elapsed_seconds if elapsed_seconds > 0 else 0.0
        rms = (
            math.sqrt(self.sum_squares / self.input_samples)
            if self.input_samples
            else 0.0
        )
        rms_text = _dbfs(rms) if self.input_samples else "n/a"
        peak_text = _dbfs(self.peak) if self.input_samples else "n/a"
        saturation_text = _format_pcm16_saturation(
            self.saturation_samples,
            self.input_samples,
        )
        vad_average = (
            self.vad_probability_sum / self.vad_windows
            if self.vad_windows
            else None
        )
        vad_min = (
            "n/a"
            if self.vad_probability_min is None
            else f"{self.vad_probability_min:.3f}"
        )
        vad_max = (
            "n/a"
            if self.vad_probability_max is None
            else f"{self.vad_probability_max:.3f}"
        )
        vad_avg = "n/a" if vad_average is None else f"{vad_average:.3f}"
        vad_current = (
            "n/a"
            if self.vad_probability_current is None
            else f"{self.vad_probability_current:.3f}"
        )
        return (
            f"[STOP DEBUG] frames={self.frames} rate={rate:.1f}/s "
            f"avg_frame_processing={average_ms:.3f}ms "
            f"candidates={self.candidates} cancellations={self.cancellations} "
            f"duplicates_blocked={self.duplicates} events={self.events} "
            f"operation={operation} sample_index={self.sample_index} "
            f"input_frames={self.input_frames} input_samples={self.input_samples} "
            f"input_RMS={rms_text}dBFS input_Peak={peak_text}dBFS "
            f"saturation={saturation_text} "
            f"duplicate_frames={self.input_duplicates} gap_samples={self.gap_samples} "
            f"vad_windows={self.vad_windows} vad_prob_min={vad_min} "
            f"vad_prob_avg={vad_avg} vad_prob_max={vad_max} "
            f"vad_prob_current={vad_current} "
            f"queue_overflow={queue_overflow_count} "
            f"input_overflow={input_overflow_count}"
        )

    def reset(self) -> None:
        self.frames = 0
        self.processing_seconds = 0.0
        self.candidates = 0
        self.cancellations = 0
        self.duplicates = 0
        self.events = 0
        self.sample_index = 0
        self.input_frames = 0
        self.input_samples = 0
        self.sum_squares = 0.0
        self.peak = 0
        self.saturation_samples = 0
        self.input_duplicates = 0
        self.gap_samples = 0
        self.vad_windows = 0
        self.vad_probability_sum = 0.0
        self.vad_probability_min: float | None = None
        self.vad_probability_max: float | None = None
        self.vad_probability_current: float | None = None


class _STTWorker:
    """Run blocking API requests off the audio-processing thread."""

    def __init__(self, client: STTClient | None, timeout_seconds: float) -> None:
        self.client = client
        self.timeout_seconds = timeout_seconds
        self._requests: queue.Queue[_STTRequest | None] = queue.Queue(maxsize=1)
        self.responses: queue.Queue[_STTResponse] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="voice-stt-worker")
        self._thread.start()

    def submit(self, request: _STTRequest) -> None:
        if self.client is None:
            raise RuntimeError("STT is disabled in this isolated mock test")
        try:
            self._requests.put_nowait(request)
        except queue.Full as exc:
            raise RuntimeError("STT worker 요청 큐가 이미 사용 중입니다.") from exc

    def _run(self) -> None:
        while True:
            request = self._requests.get()
            if request is None:
                return
            started_at = time.monotonic()
            if request.diagnostic_wav is not None:
                try:
                    with request.diagnostic_wav.open("xb") as output:
                        output.write(encode_pcm_wav(request.pcm).getbuffer())
                    print(f"[STT WAV] saved {request.diagnostic_wav}", flush=True)
                except (OSError, ValueError) as exc:
                    print(f"[STT WAV ERROR] {exc}", file=sys.stderr)
            api_call_started_at = time.monotonic()
            try:
                if request.context_prompt is None:
                    result = self.client.transcribe(request.pcm)
                else:
                    result = self.client.transcribe(request.pcm, context_prompt=request.context_prompt)
            except STTError as exc:
                result = None
                error = exc
            except Exception:
                result = None
                error = STTError(
                    "unexpected",
                    "STT Worker에서 예상하지 못한 오류가 발생했습니다.",
                )
            else:
                error = None

            completed_at = time.monotonic()
            response = _STTResponse(
                session_id=request.session_id,
                result=result,
                error=error,
                worker_queue_wait_seconds=started_at - request.submitted_at,
                stt_api_call_seconds=completed_at - api_call_started_at,
                completed_at=completed_at,
                session_started_at=request.session_started_at,
                speech_ended_at=request.speech_ended_at,
                wake_detected=request.wake_detected,
                request_id=request.request_id,
                wake_timing=request.wake_timing,
            )
            self.responses.put(response)

    def close(self) -> None:
        shutdown_timeout = self.timeout_seconds * 2 + 2
        self._requests.put(None, timeout=shutdown_timeout)
        self._thread.join(timeout=shutdown_timeout)
        if self._thread.is_alive():
            raise TimeoutError("STT worker가 제한 시간 안에 종료되지 않았습니다.")


def _load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise ValueError(f"설정 파일 형식이 올바르지 않습니다: {path}")
    return config


def _audio_settings(config: dict[str, Any], device_override: int | None):
    settings = config["audio"]
    sample_rate = int(settings["sample_rate"])
    frame_duration_ms = int(settings["frame_duration_ms"])
    channels = int(settings["channels"])
    if sample_rate != 16_000 or channels != 1 or str(settings["dtype"]) != "int16":
        raise ValueError("Phase 1 오디오는 16000 Hz, mono, int16 형식만 지원합니다.")
    if sample_rate * frame_duration_ms % 1000:
        raise ValueError("frame_duration_ms는 정수 샘플 수로 변환되어야 합니다.")
    frame_samples = sample_rate * frame_duration_ms // 1000
    if frame_samples <= 0:
        raise ValueError("frame_duration_ms 설정이 올바르지 않습니다.")
    device_index = device_override if device_override is not None else settings["device"]
    index, name = find_input_device(
        device_index=device_index,
        name_contains=str(settings["device_name_contains"]),
        sample_rate=sample_rate,
    )
    latency = settings.get("input_latency_seconds")
    audio = AudioInput(
        device_index=index,
        sample_rate=sample_rate,
        channels=channels,
        frame_samples=frame_samples,
        queue_max_frames=int(settings["queue_max_frames"]),
        input_latency_seconds=None if latency is None else float(latency),
    )
    return audio, sample_rate, frame_samples, name


def _make_stt_client(
    config: dict[str, Any],
    prompt_enabled: bool | None = None,
) -> STTClient:
    load_dotenv(PROJECT_ROOT / ".env")
    settings = config["stt"]
    enabled = (
        bool(settings["context_enabled"])
        if prompt_enabled is None
        else prompt_enabled
    )
    return STTClient(
        api_key=os.getenv("OPENAI_API_KEY"),
        model=str(settings["model"]),
        language=str(settings["language"]),
        timeout_seconds=float(settings["timeout_seconds"]),
        context_enabled=enabled,
        context_prompt=str(settings["context_prompt"]).replace("{object_names}", OBJECT_NAME_HINTS),
    )


def _make_intent_parser(config: dict[str, Any]) -> tuple[IntentParser, str, float]:
    settings = config.get("llm")
    if not isinstance(settings, dict):
        raise ValueError("설정 파일에 llm 항목이 없습니다.")
    load_dotenv(PROJECT_ROOT / ".env")
    model = os.getenv("ROKEY_LLM_MODEL", str(settings.get("model", "gpt-5-mini")))
    prompt_path = Path(
        settings.get(
            "system_prompt_path",
            "voice_dev/config/llm_system_prompt.txt",
        )
    )
    if not prompt_path.is_absolute():
        prompt_path = PROJECT_ROOT / prompt_path
    with prompt_path.open("r", encoding="utf-8") as prompt_file:
        system_prompt = prompt_file.read().replace("{object_classes}", OBJECT_CLASS_HINTS)
    timeout_seconds = float(settings.get("timeout_seconds", 10))
    client = LLMClient(
        api_key=os.getenv("OPENAI_API_KEY"),
        model=model,
        timeout_seconds=timeout_seconds,
        system_prompt=system_prompt,
        transient_retries=int(settings.get("transient_retries", 1)),
    )
    return IntentParser(client), model, timeout_seconds


def _make_command_validator(config: dict[str, Any]) -> CommandValidator:
    settings = config.get("llm")
    if not isinstance(settings, dict):
        raise ValueError("설정 파일에 llm 항목이 없습니다.")
    return CommandValidator(
        allow_default_pour=bool(settings.get("allow_default_pour", False)),
        allow_pour_stop=bool(config.get("stop", {}).get("allow_pour_stop", True)),
        tissue_requires_seat=bool(config.get("session", {}).get("tissue_requires_seat", False)),
        pour_requires_confirmation=bool(
            settings.get("pour_requires_confirmation", True)
            or config.get("session", {}).get("confirm_general_commands", False)
        ),
        speaker_resolver=SpeakerResolver(
            confidence_threshold=settings.get("speaker_confidence_threshold"),
            maximum_age_seconds=float(
                settings.get("speaker_maximum_age_seconds", 1.0)
            ),
        ),
    )


def _internal_command_payload(command: InternalCommand) -> dict[str, Any]:
    return {
        "command_id": command.command_id,
        "session_id": command.session_id,
        "source": command.source,
        "timestamp": command.timestamp,
        "raw_text": command.raw_text,
        "intent": command.intent.value,
        "people_count": command.people_count,
        "target_seats": list(command.target_seats),
        "object_id": command.object_id,
        "target_region": command.target_region.value if command.target_region else None,
        "object_selection": (
            {"selection_id": command.object_selection.selection_id,
             "source": command.object_selection.source} if command.object_selection else None
        ),
        "beverage": None if command.beverage is None else command.beverage.value,
        "target_ratio": command.target_ratio,
        "pour_mode": None if command.pour_mode is None else command.pour_mode.value,
        "confirmation": command.confirmation,
        "ambiguous": command.ambiguous,
        "multiple_intents": command.multiple_intents,
        "negated": command.negated,
        "unsupported_parameter": command.unsupported_parameter,
        "missing_fields": list(command.missing_fields),
        "validation_status": command.validation_status.value,
        "requires_confirmation": command.requires_confirmation,
        "clarification_question": command.clarification_question,
        "rejection_reason": command.rejection_reason,
        "related_command_id": command.related_command_id,
        "safety_block_reason": command.safety_block_reason,
    }


def _stop_model_path(
    config: dict[str, Any],
    stop_settings: dict[str, Any],
    model_language: str,
) -> str:
    if model_language == "ko":
        return str(stop_settings["model_path"])
    english_settings = config.get("wake", {}).get("english", {})
    model_path = (
        stop_settings.get("english_model_path")
        or english_settings.get("model_path")
    )
    if not model_path:
        raise ValueError(
            "영어 정지 감지 모델 경로가 없습니다. "
            "stop.english_model_path 또는 wake.english.model_path를 설정하세요."
        )
    return str(model_path)


def _make_stop_vad(
    config: dict[str, Any],
    sample_rate: int,
    enabled: bool,
) -> SileroVAD | None:
    if not enabled:
        return None
    settings = config["vad"]
    return SileroVAD(
        settings["model_path"],
        sample_rate=sample_rate,
        threshold=float(settings["threshold"]),
        silence_duration_ms=int(settings["silence_duration_ms"]),
        minimum_speech_ms=int(settings["minimum_speech_ms"]),
        padding_ms=int(settings["padding_ms"]),
        maximum_speech_seconds=float(settings["maximum_command_seconds"]),
    )


def list_devices() -> None:
    try:
        devices = sd.query_devices()
    except sd.PortAudioError as exc:
        raise AudioDeviceError(f"오디오 장치 목록을 가져올 수 없습니다: {exc}") from exc
    for index, device in enumerate(devices):
        if device["max_input_channels"] > 0:
            print(
                f"[DEVICE] index={index} name={device['name']} "
                f"channels={device['max_input_channels']} "
                f"default_rate={device['default_samplerate']}"
            )


def test_microphone(config: dict[str, Any], device_override: int | None, seconds: float,
                    output_device: str | None = None) -> None:
    audio, sample_rate, _, name = _audio_settings(config, device_override)
    if output_device is not None:
        if output_device.isdecimal():
            output_device = int(output_device)
        try:
            sd.check_output_settings(device=output_device, channels=1, dtype="int16", samplerate=24_000)
        except sd.PortAudioError as exc:
            raise AudioDeviceError(f"TTS output 24 kHz mono PCM16 unavailable: {exc}") from exc
    if name.casefold() in {"pipewire", "pulse", "default"}:
        for command in ("get-default-source", "get-source-mute", "get-source-volume"):
            try:
                arguments = [] if command == "get-default-source" else ["@DEFAULT_SOURCE@"]
                result = subprocess.run(["pactl", command, *arguments], capture_output=True, text=True,
                                        timeout=2, check=True)
            except (OSError, subprocess.SubprocessError):
                break
            print(f"[AUDIO ENV] {command} {result.stdout.strip()}")
    frames = samples = energy = peak = 0
    try:
        audio.start()
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            try:
                frame = audio.read_frame(timeout=0.1).astype(np.float64)
            except TimeoutError:
                continue
            frames += 1
            samples += frame.size
            energy += float(np.sum(frame * frame))
            peak = max(peak, float(np.max(np.abs(frame))))
    finally:
        audio.close()
    rms = float(np.sqrt(energy / max(1, samples))) / 32768
    print("[AUDIO CHECK] " + json.dumps({
        "input": name, "output": output_device, "input_hz": sample_rate,
        "output_hz": 24000 if output_device is not None else None,
        "frames": frames, "samples": samples, "rms_dbfs": 20 * np.log10(max(rms, 1e-9)),
        "peak_dbfs": 20 * np.log10(max(peak / 32768, 1e-9)),
        "input_overflow": audio.input_overflow_count, "queue_overflow": audio.queue_overflow_count,
    }, ensure_ascii=False))
    if not frames or rms < 10 ** (-65 / 20):
        print("[AUDIO CHECK] 입력 없음 또는 매우 작음. 음소거, 장치 라우팅과 입력 레벨을 확인하세요.")
    if audio.overflowed.is_set():
        raise AudioDeviceError("마이크 입력 중 오버플로가 발생했습니다.")


def record_explicitly(
    config: dict[str, Any],
    device_override: int | None,
    seconds: float,
) -> np.ndarray:
    audio, sample_rate, _, name = _audio_settings(config, device_override)
    input(f"[MIC] {name}에서 {seconds:g}초 녹음합니다. 준비되면 Enter를 누르세요.")
    frames: list[np.ndarray] = []
    sample_count = 0
    target_samples = int(seconds * sample_rate)
    try:
        audio.start()
        while sample_count < target_samples:
            frame = audio.read_frame(timeout=1.0)
            frames.append(frame.reshape(-1).copy())
            sample_count += frame.shape[0]
            if audio.overflowed.is_set():
                raise AudioDeviceError("녹음 중 오디오 입력이 손실되었습니다.")
    finally:
        audio.close()
    return np.concatenate(frames)[:target_samples]


def test_whisper(
    config: dict[str, Any],
    device_override: int | None,
    seconds: float,
    prompt_enabled: bool | None = None,
) -> None:
    client = _make_stt_client(config, prompt_enabled=prompt_enabled)
    print(f"[STT PROMPT] enabled={client.context_enabled}")
    pcm = record_explicitly(config, device_override, seconds)
    result = client.transcribe(pcm)
    print(f"[STT] {result.text}")
    print(f"[PERF] STT latency: {result.latency_seconds:.3f}s")


def _print_wake_debug_result(result: WakeDebugResult) -> None:
    labels = {
        "partial": "VOSK PARTIAL",
        "result": "VOSK RESULT",
        "final": "VOSK FINAL",
    }
    raw_text = result.recognized_text or "<empty>"
    normalized_text = result.normalized_text or "<empty>"
    print(f"[{labels[result.result_type]}] {raw_text}")
    print(f"[NORMALIZED] {normalized_text}")
    print(f"[KWS MATCH MODE] {result.match_mode}")
    prefix_verdict = "MATCH" if result.prefix_matched else "NO MATCH"
    print(f"[KWS START POSITION] {prefix_verdict}")
    verdict = "MATCH" if result.matched else "NO MATCH"
    print(f"[KWS CHECK] {result.match_mode}: {verdict} — {result.reason}")
    if result.result_type in {"result", "final"} and result.word_confidences:
        confidence_text = " ".join(
            f"{word}={confidence:.3f}"
            for word, confidence in result.word_confidences
        )
        print(f"[VOSK WORD CONF] {confidence_text}")
    if result.candidate_started:
        timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
        print(f"[KWS CANDIDATE] STARTED at {timestamp}")
    if result.candidate_cancel_reason is not None:
        duration = result.candidate_duration_ms or 0.0
        print(
            f"[KWS CANDIDATE] CANCELLED after {duration:.1f} ms: "
            f"{result.candidate_cancel_reason}"
        )
    elif result.candidate_rejection_reason is not None:
        print(f"[KWS CANDIDATE] REJECTED: {result.candidate_rejection_reason}")
    if result.candidate_confirmed:
        duration = result.candidate_duration_ms or 0.0
        latency = result.detection_latency_ms or 0.0
        timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
        print(
            f"[KWS CANDIDATE] CONFIRMED at {timestamp}; "
            f"held {duration:.1f} ms; detection latency {latency:.1f} ms"
        )
    if result.new_detection:
        print(f"[KWS EVENT] '{result.wake_phrase}' detected")


def _print_changed_partial(
    result: WakeDebugResult,
    previous_text: str,
) -> str:
    has_diagnostics = (
        result.candidate_started
        or result.candidate_confirmed
        or result.candidate_cancel_reason is not None
    )
    if (
        result.result_type == "partial"
        and (result.recognized_text != previous_text or has_diagnostics)
    ):
        _print_wake_debug_result(result)
    return result.recognized_text


def _dbfs(amplitude: float) -> str:
    if amplitude <= 0:
        return "-inf"
    return f"{20 * math.log10(amplitude / 32768.0):.1f}"


def _count_pcm16_saturation(frame: np.ndarray) -> int:
    if frame.dtype != np.int16:
        raise ValueError("Saturation measurement requires PCM16 samples")
    limits = np.iinfo(np.int16)
    return int(np.count_nonzero((frame == limits.min) | (frame == limits.max)))


def _format_pcm16_saturation(saturation_samples: int, total_samples: int) -> str:
    if total_samples == 0:
        return "0/0 (n/a)"
    percentage = 100.0 * saturation_samples / total_samples
    return f"{saturation_samples}/{total_samples} ({percentage:.3f}%)"


def _start_stop_control_listener() -> queue.Queue[str] | None:
    if not sys.stdin.isatty():
        return None
    commands: queue.Queue[str] = queue.Queue()

    def read_commands() -> None:
        while True:
            line = sys.stdin.readline()
            if not line:
                return
            commands.put(line.strip())

    threading.Thread(
        target=read_commands,
        name="voice-stop-test-controls",
        daemon=True,
    ).start()
    print(
        "[STOP CONTROL] Type 'state idle|moving|pouring|stopped', "
        "'release', or 'quit'."
    )
    return commands


def _apply_stop_control(
    command: str,
    operation: str,
) -> tuple[str, bool, bool]:
    tokens = command.casefold().split()
    if not tokens:
        return operation, False, False
    if tokens == ["quit"]:
        return operation, False, True
    if tokens == ["release"]:
        return OperationState.IDLE.value, True, False
    if len(tokens) == 2 and tokens[0] == "state" and tokens[1].casefold() in {
        state.value.casefold() for state in OperationState
    }:
        return tokens[1].upper(), False, False
    print(
        "[STOP CONTROL] Invalid command. Use "
        "'state idle|moving|pouring|stopped', 'release', or 'quit'."
    )
    return operation, False, False


def _print_stop_update(
    update: StopUpdate,
    debug: bool,
    previous_text: str,
) -> str:
    if debug and update.word_details is not None and (
        update.result_type != "partial" or update.recognized_text != previous_text
    ):
        tokens = update.normalized_text.split()
        print(
            f"[STOP PROFILE] type={update.result_type} sample={update.audio_sample_index} "
            f"text={update.recognized_text!r} tokens={tokens!r} "
            f"words={update.word_details!r} matched={update.phrase_matched} "
            f"candidate={update.profile_phrase!r} repeat_count={tokens.count('정지')} "
            f"total_s={update.repeat_window_seconds!r} gaps_s={update.adjacent_gaps_seconds!r} "
            f"reason={update.reason!r}"
        )
    if debug and update.result_type == "final":
        event_type = update.event.event_type.value if update.event else "none"
        print(
            f"[STOP FINAL] text={update.recognized_text!r} "
            f"normalized={update.normalized_text!r} "
            f"empty={not update.recognized_text} matched={update.phrase_matched} "
            f"event={event_type} reason={update.reason!r}"
        )
    if debug and update.repeat_count is not None and update.repeat_count > 1:
        print(
            f"[STOP REPEAT] pattern={update.repeat_pattern!r} "
            f"count={update.repeat_count} "
            f"window={update.repeat_window_seconds!r}s "
            f"timing={update.repeat_timing_source or 'unavailable'} "
            f"reason={update.reason}"
        )
    if debug and (
        update.result_type != "final"
        and (
            update.result_type == "result"
            or update.recognized_text != previous_text
            or update.candidate_started
            or update.candidate_cancel_reason is not None
        )
    ):
        if update.candidate_phrase is not None:
            print(
                f"[STOP CANDIDATE] text={update.recognized_text!r} "
                f"matched={update.candidate_phrase!r} "
                f"mode={update.result_type} "
                f"sample={update.audio_sample_index} "
                f"repeat_count={update.repeat_count or 1} "
                f"repeat_window={update.repeat_window_seconds!r}s "
                f"timing={update.repeat_timing_source or 'not_applicable'}"
            )
        elif update.recognized_text or update.result_type == "result":
            print(
                f"[STOP {update.result_type.upper()}] "
                f"text={update.recognized_text!r} no exact phrase match"
            )
    if debug and update.candidate_cancel_reason is not None:
        print(
            f"[STOP CANDIDATE] cancelled: {update.candidate_cancel_reason}"
        )
    if debug and update.duplicate_blocked:
        print("[STOP DETECTOR] duplicate event blocked for this utterance")
    if debug and update.event is not None:
        print(
            f"[STOP DETECTOR] event accepted result={update.result_type} "
            f"reason={update.reason}"
        )
    if debug and update.candidate_phrase is not None:
        print(
            f"[STOP DEBUG] held={update.candidate_duration_ms or 0.0:.1f}ms "
            f"stability={update.reason}"
        )
    return update.recognized_text


class _VADDebugWindow:
    """Aggregate audio and inference telemetry for one terminal report interval."""

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold
        self._reset_interval()
        self.frame_dtype = "n/a"
        self.frame_shape: tuple[int, ...] = ()
        self.frame_size_samples = 0
        self.frame_size_bytes = 0
        self.model_input_dtype = "n/a"
        self.model_input_shape: tuple[int, ...] = ()
        self.current_probability: float | None = None
        self.state = "idle"
        self.speech_duration_seconds = 0.0
        self.silence_duration_seconds = 0.0
        self.decision_reason = "no complete model window processed yet"
        self.pending_samples = 0

    def _reset_interval(self) -> None:
        self.frame_count = 0
        self.sample_count = 0
        self.sum_squares = 0.0
        self.peak = 0
        self.saturation_samples = 0
        self.inference_count = 0
        self.inference_seconds_sum = 0.0
        self.probability_sum = 0.0
        self.probability_min: float | None = None
        self.probability_max: float | None = None
        self.above_threshold_count = 0
        self.normalized_min: float | None = None
        self.normalized_max: float | None = None

    def add_frame(self, frame: np.ndarray) -> None:
        self.frame_dtype = str(frame.dtype)
        self.frame_shape = tuple(frame.shape)
        self.frame_size_samples = int(frame.size)
        self.frame_size_bytes = int(frame.nbytes)
        samples = frame.reshape(-1).astype(np.float64)
        self.frame_count += 1
        self.sample_count += int(samples.size)
        self.sum_squares += float(np.dot(samples, samples))
        if samples.size:
            self.peak = max(self.peak, int(np.max(np.abs(samples))))
        if frame.dtype == np.int16:
            limits = np.iinfo(np.int16)
            self.saturation_samples += int(
                np.count_nonzero((frame == limits.min) | (frame == limits.max))
            )

    def add_update(self, update: VADUpdate, pending_samples: int) -> None:
        self.pending_samples = pending_samples
        self.state = update.state
        self.speech_duration_seconds = update.speech_duration_seconds
        self.silence_duration_seconds = update.silence_duration_seconds
        self.decision_reason = update.decision_reason
        if update.model_input_dtype is not None:
            self.model_input_dtype = update.model_input_dtype
            self.model_input_shape = update.model_input_shape
        if update.probability is None:
            return

        probability = update.probability
        self.current_probability = probability
        self.inference_count += 1
        self.inference_seconds_sum += update.inference_seconds or 0.0
        self.probability_sum += probability
        self.probability_min = (
            probability
            if self.probability_min is None
            else min(self.probability_min, probability)
        )
        self.probability_max = (
            probability
            if self.probability_max is None
            else max(self.probability_max, probability)
        )
        if probability >= self.threshold:
            self.above_threshold_count += 1
        if update.normalized_min is not None:
            self.normalized_min = (
                update.normalized_min
                if self.normalized_min is None
                else min(self.normalized_min, update.normalized_min)
            )
        if update.normalized_max is not None:
            self.normalized_max = (
                update.normalized_max
                if self.normalized_max is None
                else max(self.normalized_max, update.normalized_max)
            )

    @staticmethod
    def _value(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.6f}"

    def report(
        self,
        elapsed_seconds: float,
        queue_overflow_count: int,
        input_overflow_count: int,
    ) -> tuple[str, ...]:
        rms = (
            math.sqrt(self.sum_squares / self.sample_count)
            if self.sample_count
            else 0.0
        )
        rms_text = _dbfs(rms) if self.sample_count else "n/a"
        peak_text = _dbfs(self.peak) if self.sample_count else "n/a"
        saturation_text = _format_pcm16_saturation(
            self.saturation_samples,
            self.sample_count,
        )
        probability_average = (
            self.probability_sum / self.inference_count
            if self.inference_count
            else None
        )
        inference_rate = (
            self.inference_count / elapsed_seconds if elapsed_seconds > 0 else 0.0
        )
        average_inference_ms = (
            1000.0 * self.inference_seconds_sum / self.inference_count
            if self.inference_count
            else None
        )
        frame_shape = self.frame_shape or ()
        return (
            (
                f"[VAD DEBUG] MIC frames={self.frame_count} samples={self.sample_count} "
                f"raw_dtype={self.frame_dtype} raw_shape={frame_shape} "
                f"raw_frame_samples={self.frame_size_samples} "
                f"raw_frame_bytes={self.frame_size_bytes} "
                f"RMS={rms_text} dBFS Peak={peak_text} dBFS "
                f"Saturation={saturation_text} "
                f"queue_overflow_total={queue_overflow_count} "
                f"input_overflow_total={input_overflow_count}"
            ),
            (
                f"[VAD DEBUG] PREPROCESS model_dtype={self.model_input_dtype} "
                f"model_shape={self.model_input_shape} "
                f"normalized_min={self._value(self.normalized_min)} "
                f"normalized_max={self._value(self.normalized_max)} "
                f"pending_samples={self.pending_samples}"
            ),
            (
                f"[VAD DEBUG] INFER count={self.inference_count} "
                f"rate={inference_rate:.2f}/s "
                f"prob_min={self._value(self.probability_min)} "
                f"prob_avg={self._value(probability_average)} "
                f"prob_max={self._value(self.probability_max)} "
                f"prob_current={self._value(self.current_probability)} "
                f"threshold={self.threshold:.3f} "
                f"above_threshold={self.above_threshold_count} "
                f"avg_inference={self._value(average_inference_ms)} ms"
            ),
            (
                f"[VAD DEBUG] STATE={self.state} "
                f"speech={self.speech_duration_seconds:.3f}s "
                f"silence={self.silence_duration_seconds:.3f}s "
                f"reason={self.decision_reason}"
            ),
        )

    def reset_interval(self) -> None:
        self._reset_interval()


def test_wake_detector(
    config: dict[str, Any],
    device_override: int | None,
    debug: bool = False,
    model_name: str = "en",
    grammar: bool = False,
    grammar_unk: bool | None = None,
    detection_mode: str = "stable",
    stability_ms: int | None = None,
    match_mode: str = "prefix",
) -> None:
    wake_settings = config["wake"]
    if model_name == "ko":
        settings = wake_settings
        wake_phrase = str(settings["phrase"])
    else:
        settings = wake_settings["english"]
        wake_phrase = str(settings["phrase"])
    if grammar_unk is None:
        grammar_unk = model_name == "en" and not grammar
    if (grammar or grammar_unk) and model_name != "en":
        raise ValueError("Grammar 옵션은 --model en에서만 사용할 수 있습니다.")
    if grammar and grammar_unk:
        raise ValueError("--grammar와 --grammar-unk는 동시에 사용할 수 없습니다.")
    if stability_ms is not None and stability_ms <= 0:
        raise ValueError("--stability-ms는 0보다 커야 합니다.")
    if match_mode not in {"contains", "prefix"}:
        raise ValueError("--match-mode는 contains 또는 prefix여야 합니다.")

    audio, sample_rate, _, name = _audio_settings(config, device_override)
    selected_stability_ms = int(
        stability_ms
        if stability_ms is not None
        else settings.get("stability_ms", 300)
    )
    selected_grammar = (
        settings["grammar"]
        if grammar
        else settings["grammar_with_unk"]
        if grammar_unk
        else None
    )
    detector = WakeWordDetector(
        settings["model_path"],
        sample_rate=sample_rate,
        wake_phrase=wake_phrase,
        grammar=selected_grammar,
    )
    print(f"[SYSTEM] Audio device: {name}")
    print(f"[SYSTEM] Vosk initialized ({sample_rate} Hz, model={model_name})")
    print(f"[KWS] '{wake_phrase}'라고 말해 주세요. Ctrl+C로 종료합니다.")
    print(
        f"[KWS] detection mode={detection_mode}, "
        f"match mode={match_mode}, stability={selected_stability_ms} ms"
    )
    if debug:
        words = (*wake_phrase.split(), "[unk]") if model_name == "en" else tuple(wake_phrase.split())
        for word in words:
            word_id = detector.lookup_model_word(word)
            if word_id is None:
                status = "lookup API unavailable"
            elif word_id < 0:
                status = "NOT FOUND"
            else:
                status = f"FOUND (word ID {word_id})"
            print(f"[VOCAB] {word}: {status}")
        if detector.enable_word_confidence():
            print("[VOSK WORD CONF] enabled")
        else:
            print("[VOSK WORD CONF] unavailable")
        if selected_grammar is not None:
            print(f"[GRAMMAR] enabled: {selected_grammar}")
        else:
            print("[GRAMMAR] disabled (general recognition)")

    last_partial = ""
    debug_match_seen = False
    meter_started_at = time.monotonic()
    meter_frames = 0
    meter_samples = 0
    meter_sum_squares = 0.0
    meter_peak = 0
    meter_saturation_samples = 0

    try:
        audio.start()
        while True:
            try:
                frame = audio.read_frame(timeout=0.1 if debug else 1.0)
            except TimeoutError:
                frame = None
            if audio.overflowed.is_set():
                audio.clear_frames()
                audio.clear_overflow()
                detector.reset()
                last_partial = ""
                debug_match_seen = False
                meter_started_at = time.monotonic()
                meter_frames = 0
                meter_samples = 0
                meter_sum_squares = 0.0
                meter_peak = 0
                meter_saturation_samples = 0
                print("[ERROR] Audio queue overflow; KWS state reset.")
            elif frame is not None:
                if debug:
                    samples = frame.reshape(-1).astype(np.float64)
                    meter_frames += 1
                    meter_samples += samples.size
                    meter_sum_squares += float(np.dot(samples, samples))
                    meter_peak = max(meter_peak, int(np.max(np.abs(samples))))
                    meter_saturation_samples += _count_pcm16_saturation(frame)

                result = detector.process_frame_debug(
                    frame,
                    detection_mode=detection_mode,
                    stability_ms=selected_stability_ms,
                    match_mode=match_mode,
                )
                debug_match_seen = debug_match_seen or result.matched
                if debug:
                    if result.result_type == "partial":
                        last_partial = _print_changed_partial(result, last_partial)
                    else:
                        _print_wake_debug_result(result)
                        last_partial = ""
                elif result.new_detection:
                    print(f"[KWS] {result.wake_phrase} detected")

                if result.result_type == "result":
                    if debug_match_seen:
                        detector.reset()
                    debug_match_seen = False

            if debug:
                now = time.monotonic()
                elapsed = now - meter_started_at
                if elapsed >= 1.0:
                    if meter_samples:
                        rms = math.sqrt(meter_sum_squares / meter_samples)
                        rms_text = _dbfs(rms)
                        peak_text = _dbfs(meter_peak)
                        saturation_text = _format_pcm16_saturation(
                            meter_saturation_samples,
                            meter_samples,
                        )
                    else:
                        rms_text = peak_text = "n/a"
                        saturation_text = _format_pcm16_saturation(0, 0)
                    print(
                        f"[MIC] frames={meter_frames}/{elapsed:.2f}s "
                        f"RMS: {rms_text} dBFS Peak: {peak_text} dBFS "
                        f"Saturation: {saturation_text} samples"
                    )
                    meter_started_at = now
                    meter_frames = 0
                    meter_samples = 0
                    meter_sum_squares = 0.0
                    meter_peak = 0
                    meter_saturation_samples = 0
    finally:
        try:
            audio.close()
        finally:
            if debug or detection_mode == "final":
                result = detector.finalize_debug(
                    detection_mode=detection_mode,
                    stability_ms=selected_stability_ms,
                    match_mode=match_mode,
                )
                if debug:
                    _print_wake_debug_result(result)
                elif result.new_detection:
                    print(f"[KWS] {result.wake_phrase} detected")


def _recover_vad_overflow(audio: AudioInput, vad: SileroVAD) -> None:
    audio.clear_frames()
    audio.clear_overflow()
    vad.reset()


def test_stop_detector(
    config: dict[str, Any],
    device_override: int | None,
    debug: bool = False,
    stability_ms: int | None = None,
    operation: str | None = None,
    detection_mode: str | None = None,
    model_language: str = "ko",
    vad_enabled: bool | None = None,
    repeat_count: int | None = None,
    capture_wav_dir: Path | None = None,
    profile: str = "legacy",
) -> None:
    settings = config.get("stop")
    if not isinstance(settings, dict):
        raise ValueError("설정 파일에 stop 항목이 없습니다.")
    selected_operation = str(
        operation or settings.get("operation", OperationState.IDLE.value)
    ).upper()
    if selected_operation not in {state.value for state in OperationState}:
        raise ValueError(f"지원하지 않는 테스트 작업 상태입니다: {selected_operation}")
    selected_mode = str(
        detection_mode or settings.get("detection_mode", "stable")
    )
    if profile == KO_FINAL_PROFILE:
        if detection_mode not in {None, "final"} or repeat_count not in {None, 1}:
            raise ValueError("ko-final은 완료 결과와 고정된 명령 문구를 사용합니다.")
        selected_mode = "final"
    selected_stability = int(
        stability_ms
        if stability_ms is not None
        else settings.get("stability_ms", 200)
    )
    selected_repeat_count = int(
        repeat_count
        if repeat_count is not None
        else settings.get("repeat_count", 1)
    )
    selected_vad = bool(
        settings.get("vad_enabled", False)
        if vad_enabled is None
        else vad_enabled
    )
    repeat_window_seconds = float(settings.get("repeat_window_seconds", 1.5))
    model_path = _stop_model_path(config, settings, model_language)
    detector = StopDetector(
        model_path,
        detection_mode=selected_mode,
        stability_ms=selected_stability,
        model_language=model_language,
        repeat_count=selected_repeat_count,
        repeat_window_seconds=repeat_window_seconds,
        profile=profile,
    )
    audio, sample_rate, _, device_name = _audio_settings(config, device_override)
    stop_vad = _make_stop_vad(config, sample_rate, selected_vad)
    pipeline = StopAudioPipeline(
        detector,
        vad=stop_vad,
        pre_roll_ms=int(settings.get("pre_roll_ms", 500)),
    )

    print("[SYSTEM] Local stop detector initialized")
    print(f"[SYSTEM] Audio device: {device_name} ({sample_rate} Hz, mono PCM16)")
    print(f"[SYSTEM] Vosk model={model_language}: {model_path}")
    print(f"[STOP DETECTOR] Grammar: {detector.grammar_status}")
    if profile == KO_FINAL_PROFILE:
        print(
            f"[STOP PROFILE] ko-final: STOP=정지 정지 정지, STOP_POUR=그만 따라 "
            f"max_adjacent_gap={KO_FINAL_MAX_GAP_SECONDS:.3f}s "
            f"max_total_window={repeat_window_seconds:.3f}s"
        )
    print(
        f"[STOP DETECTOR] mode={selected_mode} "
        f"stability={selected_stability}ms "
        f"repeat={selected_repeat_count} "
        f"repeat_window={repeat_window_seconds:.3f}s "
        f"partial_word_timing={detector.word_timing_supported} "
        f"word_lookup={'available' if detector.vocabulary_lookup_supported else 'unavailable'}"
    )
    print(
        f"[STOP VAD] {'enabled' if stop_vad is not None else 'disabled'}"
        + (
            f" threshold={stop_vad.threshold:.3f} "
            f"pre_roll={pipeline.pre_roll_samples / sample_rate:.3f}s"
            if stop_vad is not None
            else ""
        )
    )
    print(
        "[VOCAB] supported: "
        + (", ".join(detector.supported_phrases) or "<none>")
    )
    print(
        "[VOCAB] unsupported by installed model: "
        + (", ".join(detector.unsupported_phrases) or "<none>")
    )
    print(f"[MOCK STATE] {selected_operation} (test-only)")
    print("[STOP DETECTOR] Listening; Ctrl+C to exit.")
    if debug:
        for word, word_id in sorted(detector.word_ids.items()):
            if word_id is None:
                status = "lookup unavailable"
            elif word_id < 0:
                status = "NOT FOUND"
            else:
                status = f"FOUND (word ID {word_id})"
            print(f"[VOCAB WORD] {word}: {status}")
        print(
            "[STOP DEBUG] speech_end_to_event is unmeasured; "
            "candidate_to_event is not total speech-to-stop latency."
        )

    previous_text = ""
    debug_stats = _StopDebugStats() if debug else None
    report_started_at = time.monotonic()
    commands = _start_stop_control_listener()
    capture = StopWavCapture(capture_wav_dir) if capture_wav_dir is not None else None
    try:
        if capture is not None:
            audio.pcm_observer = capture.record_mic
            detector.pcm_observer = capture.record_vosk
        audio.start()
        if capture is not None:
            print(
                f"[STOP WAV] directory={capture_wav_dir} "
                f"stream_sample_rate={audio.stream_sample_rate} Hz "
                f"vosk_sample_rate={detector.sample_rate} Hz"
            )
        while True:
            if commands is not None:
                while True:
                    try:
                        command = commands.get_nowait()
                    except queue.Empty:
                        break
                    previous_operation = selected_operation
                    selected_operation, release, quit_requested = _apply_stop_control(
                        command,
                        selected_operation,
                    )
                    if quit_requested:
                        return
                    if release:
                        pipeline.reset()
                        previous_text = ""
                        print("[STOP CONTROL] Explicit test release; state=IDLE")
                    elif selected_operation != previous_operation:
                        pipeline.reset()
                        previous_text = ""
                        print(
                            f"[MOCK STATE] {previous_operation} -> "
                            f"{selected_operation}"
                        )

            if audio.overflowed.is_set():
                queue_overflows = audio.queue_overflow_count
                input_overflows = audio.input_overflow_count
                audio.clear_frames()
                audio.clear_overflow()
                pipeline.reset()
                previous_text = ""
                if debug_stats is not None:
                    debug_stats.reset()
                print(
                    "[ERROR] Stop input overflow; queued frames discarded and "
                    f"recognizer reset (queue={queue_overflows}, "
                    f"input={input_overflows})."
                )
                continue
            try:
                frame, sample_index = audio.read_frame_with_index(
                    timeout=0.1 if debug else 1.0,
                )
            except TimeoutError:
                continue
            result = pipeline.process_frame(
                frame,
                selected_operation,
                sample_index=sample_index,
            )
            if debug_stats is not None:
                debug_stats.add_audio_frame(
                    frame,
                    sample_index,
                    duplicate=result.duplicate_frame,
                    gap_samples=result.gap_samples,
                )
                for vad_update in result.vad_updates:
                    debug_stats.add_vad_update(vad_update)
            if result.duplicate_frame:
                if debug:
                    print(
                        f"[STOP AUDIO] duplicate frame discarded at "
                        f"sample={sample_index}"
                    )
            if result.gap_samples:
                print(
                    f"[STOP AUDIO] sample gap={result.gap_samples}; "
                    "VAD history and recognizer reset"
                )
            if debug and result.speech_started_sample is not None:
                print(
                    f"[STOP VAD] speech_started_sample="
                    f"{result.speech_started_sample}"
                )
            if debug and result.pre_roll_start_sample is not None:
                print(
                    f"[STOP PRE-ROLL] samples="
                    f"{result.pre_roll_start_sample}:{result.pre_roll_end_sample} "
                    f"duration={(result.pre_roll_end_sample - result.pre_roll_start_sample) / sample_rate:.3f}s"
                )
            if debug and result.speech_ended_sample is not None:
                print(
                    f"[STOP VAD] speech_ended_segment_sample="
                    f"{result.speech_ended_sample}; recognizer reset"
                )

            preferred = None
            if profile == KO_FINAL_PROFILE:
                preferred = min(
                    (update.event for update in result.stop_updates if update.event is not None),
                    key=lambda event: event.event_type != StopEventType.STOP,
                    default=None,
                )
            for update in result.stop_updates:
                if debug_stats is not None:
                    debug_stats.add(update)
                previous_text = _print_stop_update(update, debug, previous_text)
                if update.event is None:
                    continue
                event = update.event
                if profile == KO_FINAL_PROFILE and event is not preferred:
                    if debug:
                        print(f"[STOP PROFILE] suppressed by batch priority: {event.event_type.value}")
                    continue
                print(
                    f"[STOP EVENT] type={event.event_type.value} "
                    f"matched={event.matched_phrase!r} "
                    f"operation={event.operation_context} "
                    f"repeat_count={event.repeat_count} "
                    f"repeat_window={event.repeat_window_seconds!r}s "
                    f"timing={event.repeat_timing_source or 'not_applicable'}"
                )
                print(
                    f"[PERF] candidate_to_event="
                    f"{event.detection_latency_ms / 1000.0:.3f}s "
                    f"frame_processing={event.frame_processing_seconds * 1000.0:.3f}ms "
                    "speech_end_to_event=n/a"
                )
                old_operation = selected_operation
                selected_operation = (
                    OperationState.STOPPED.value
                    if event.event_type == StopEventType.STOP
                    else OperationState.IDLE.value
                )
                print(
                    f"[MOCK STATE] {old_operation} -> {selected_operation} "
                    "(test-only; no robot command sent)"
                )
            if debug_stats is not None:
                now = time.monotonic()
                elapsed = now - report_started_at
                if elapsed >= 1.0:
                    print(
                        debug_stats.report(
                            elapsed,
                            selected_operation,
                            audio.queue_overflow_count,
                            audio.input_overflow_count,
                        )
                    )
                    debug_stats.reset()
                    report_started_at = now
    finally:
        try:
            audio.close()
        finally:
            if capture is not None:
                capture.close()
                for name, path in capture.paths.items():
                    print(
                        f"[STOP WAV] {wav_summary(path)} "
                        f"diagnostic_dropped_samples={capture.dropped_samples[name]}"
                    )


def test_vad(
    config: dict[str, Any],
    device_override: int | None,
    debug: bool = False,
) -> None:
    settings = config["vad"]
    vad = SileroVAD(
        settings["model_path"],
        threshold=float(settings["threshold"]),
        silence_duration_ms=int(settings["silence_duration_ms"]),
        minimum_speech_ms=int(settings["minimum_speech_ms"]),
        padding_ms=int(settings["padding_ms"]),
        maximum_speech_seconds=float(settings["maximum_command_seconds"]),
    )
    audio, sample_rate, _, name = _audio_settings(config, device_override)
    print(f"[SYSTEM] Audio device: {name}")
    print(f"[SYSTEM] Silero VAD initialized on CPU ({sample_rate} Hz)")
    print("[VAD] 발화를 감지합니다. Ctrl+C로 종료합니다.")
    if debug:
        print(
            f"[VAD DEBUG] threshold={vad.threshold:.3f} "
            f"window_samples={vad.window_samples} "
            f"minimum_speech={vad.minimum_speech_samples / sample_rate:.3f}s "
            f"silence_end={vad.silence_samples / sample_rate:.3f}s"
        )
    debug_window = _VADDebugWindow(vad.threshold) if debug else None
    report_started_at = time.monotonic()
    overflow_recovery_count = 0
    try:
        audio.start()
        while True:
            frame: np.ndarray | None = None
            try:
                frame = audio.read_frame(timeout=0.1 if debug else 1.0)
            except TimeoutError:
                pass
            if audio.overflowed.is_set():
                overflow_recovery_count += 1
                _recover_vad_overflow(audio, vad)
                frame = None
                print(
                    f"[ERROR] Audio overflow recovery #{overflow_recovery_count}; "
                    f"queue={audio.queue_overflow_count}, "
                    f"input={audio.input_overflow_count}; "
                    "frames discarded and VAD state reset."
                )
            if frame is not None:
                if debug_window is not None:
                    debug_window.add_frame(frame)
                for update in vad.process_frame(frame):
                    if debug_window is not None:
                        debug_window.add_update(update, vad.pending_samples)
                    if update.speech_started_sample is not None:
                        print(
                            "[VAD] Speech started at sample "
                            f"{update.speech_started_sample}"
                        )
                    if update.speech_ended is not None:
                        segment = update.speech_ended
                        duration = (
                            segment.end_sample - segment.start_sample
                        ) / sample_rate
                        print(
                            f"[VAD] Speech ended: duration={duration:.2f}s "
                            f"valid={segment.valid} too_long={segment.too_long}"
                        )

            if debug_window is not None:
                now = time.monotonic()
                elapsed = now - report_started_at
                if elapsed >= 1.0:
                    for line in debug_window.report(
                        elapsed,
                        audio.queue_overflow_count,
                        audio.input_overflow_count,
                    ):
                        print(line)
                    debug_window.reset_interval()
                    report_started_at = now
    finally:
        audio.close()


def _take_response(responses):
    try:
        return responses.get_nowait()
    except queue.Empty:
        return None


class VoiceApplication:
    """Coordinate streaming KWS/VAD and asynchronous STT for one microphone."""

    def __init__(
        self,
        config: dict[str, Any],
        device_override: int | None = None,
        debug: bool = False,
        prompt_enabled: bool | None = None,
        enable_stop_detector: bool = False,
        stop_detection_mode: str | None = None,
        stop_stability_ms: int | None = None,
        operation: str | None = None,
        stop_model_language: str = "ko",
        stop_vad_enabled: bool | None = None,
        stop_repeat_count: int | None = None,
        experimental_korean_stop: bool = False,
        input_name: str | None = None,
        enable_llm: bool | None = None,
        enable_tts: bool = False,
        tts_device: int | str | None = None,
        tts_assets_dir: Path = ASSET_DIR,
        tts_text_fallback: bool = False,
        tts_input_tail_ms: int | None = None,
        tts_gain_db: float = 0.0,
        capture_wav_dir: Path | None = None,
        performance_log: Path | None = None,
        mock_workflow: bool = False,
        local_clarification: bool = False,
        trace_short_dialogue: bool = False,
        mock_test: str | None = None,
        command_test: bool = False,
    ) -> None:
        self.command_test = command_test
        if command_test:
            if enable_tts or enable_stop_detector or mock_workflow or mock_test is not None:
                raise ValueError("--command-test는 음성 안내, 정지 감지, 모의 작업과 함께 사용할 수 없습니다.")
            enable_llm = True
        if experimental_korean_stop and not enable_stop_detector:
            raise ValueError("--experimental-korean-stop requires --enable-stop-detector")
        if experimental_korean_stop and stop_vad_enabled is False:
            raise ValueError("experimental Korean STOP requires its independent VAD")
        if mock_workflow and not enable_stop_detector:
            raise ValueError("--mock-workflow requires --enable-stop-detector")
        self.mock_workflow = MockWorkflow() if mock_workflow else None
        self._pending_mock_start: tuple[Cue, InternalCommand] | None = None
        self._mock_readback_finished = False
        self._mock_stop_ack: Cue | None = None
        self.trace_short_dialogue = trace_short_dialogue or mock_test == "short-reply"
        if mock_test is not None:
            if not mock_workflow or not experimental_korean_stop:
                raise ValueError("--mock-test requires mock workflow and experimental Korean STOP")
            operation = PRESETS[mock_test][0]
        self.mock_test = mock_test
        self.allow_pour_stop = bool(config.get("stop", {}).get("allow_pour_stop", True))
        self._stop_only_test = mock_test in {"pour-stop", "tts-stop", "quiet-stop", "latched"}
        no_test_api = self._stop_only_test or mock_test == "short-reply"
        if no_test_api:
            enable_llm = False
        self._korean_stop = None
        self.capture_wav_dir = capture_wav_dir
        self.tts: TTSRouter | None = None
        self.tts_text_fallback = tts_text_fallback
        if tts_input_tail_ms is not None and (not enable_tts or tts_input_tail_ms < 0):
            raise ValueError("--tts-input-tail-ms는 --enable-tts와 함께 0 이상으로 지정하세요.")
        self._tts_question_id: str | None = None
        self._tts_audio_blocked = False
        self._tts_skip_before = 0
        if enable_tts:
            if not enable_stop_detector:
                raise ValueError("--enable-tts에는 독립 STOP을 위한 --enable-stop-detector가 필요합니다.")
            try:
                if tts_device is None:
                    tts_device = int(sd.default.device[1])
                sd.check_output_settings(device=tts_device, channels=1, dtype="int16", samplerate=24_000)
                output_info = sd.query_devices(tts_device, "output")
                self._tts_device_label = (
                    f"device={tts_device!r} name={output_info['name']!r} "
                    f"host_api={sd.query_hostapis(output_info['hostapi'])['name']!r} "
                    f"requested_rate_hz=24000 default_rate_hz={output_info['default_samplerate']}"
                )
                validate_fixed_assets(tts_assets_dir)
                question_cache = QuestionCache(
                    PROJECT_ROOT / "voice_dev" / "logs" / "tts_cache",
                    PROJECT_ROOT / ".venv-tts" / "bin" / "python",
                    PROJECT_ROOT / "voice_dev" / "tools" / "synthesize_tts_question.py",
                )
            except Exception as exc:
                raise ValueError(f"TTS 초기화 실패: {exc}") from exc
        if input_name is not None:
            if device_override is not None:
                raise ValueError("--input-name and --device-index are mutually exclusive")
            config = dict(config, audio=dict(config["audio"], device=None,
                                             device_name_contains=input_name))
        self.config = config
        self.audio, self.sample_rate, self.frame_samples, self.device_name = _audio_settings(
            config,
            device_override,
        )
        self.buffer = AudioRingBuffer(
            self.sample_rate,
            float(config["buffer"]["seconds"]),
        )

        wake_config = config["wake"]
        self.korean_wake = wake_config.get("run_language") == "ko"
        wake_settings = dict(wake_config["english"])
        if self.korean_wake:
            wake_settings.update(model_path=wake_config["model_path"], phrase=wake_config["phrase"],
                                 grammar_with_unk=None, detection_mode="stable_or_final")
        self.wake_settings = wake_settings
        self.debug = debug
        stt_settings = config["stt"]
        self.prompt_enabled = (
            bool(stt_settings["context_enabled"])
            if prompt_enabled is None
            else prompt_enabled
        )
        self.kws_detection_mode = str(wake_settings["detection_mode"])
        self.kws_stability_ms = int(wake_settings["stability_ms"])
        self.kws_match_mode = str(wake_settings["match_mode"])
        self.kws_pre_roll_samples = (
            self.sample_rate * int(wake_settings["pre_roll_ms"]) // 1000
        )
        if self.kws_detection_mode not in {"stable", "stable_or_final"}:
            raise ValueError("통합 run 모드는 stable 또는 stable_or_final KWS가 필요합니다.")
        if self.kws_match_mode != "prefix":
            raise ValueError("통합 run 모드는 prefix KWS만 지원합니다.")
        if self.kws_stability_ms <= 0 or self.kws_pre_roll_samples < 0:
            raise ValueError("KWS 안정화 및 pre-roll 설정이 올바르지 않습니다.")
        if self.kws_pre_roll_samples > self.buffer.capacity_samples:
            raise ValueError("KWS pre-roll은 Ring Buffer 길이보다 클 수 없습니다.")
        self.wake = None
        if not self.command_test:
            self.wake = WakeWordDetector(
                wake_settings["model_path"],
                sample_rate=self.sample_rate,
                wake_phrase=str(wake_settings["phrase"]),
                grammar=wake_settings["grammar_with_unk"],
                recovery_model_path=wake_config["english"]["model_path"] if self.korean_wake else None,
            )
            if self.debug:
                self.wake.enable_word_confidence()
        vad_settings = config["vad"]
        self.vad = SileroVAD(
            vad_settings["model_path"],
            sample_rate=self.sample_rate,
            threshold=float(vad_settings["threshold"]),
            silence_duration_ms=int(vad_settings["silence_duration_ms"]),
            minimum_speech_ms=int(vad_settings["minimum_speech_ms"]),
            padding_ms=int(vad_settings["padding_ms"]),
            maximum_speech_seconds=float(vad_settings["maximum_command_seconds"]),
        )
        session_settings = config["session"]
        self.clarification_minimum_speech_seconds = (
            float(session_settings.get("clarification_minimum_speech_ms", vad_settings["minimum_speech_ms"])) / 1000
        )
        self.confirmation_minimum_speech_seconds = (
            float(session_settings.get("confirmation_minimum_speech_ms", vad_settings["minimum_speech_ms"])) / 1000
        )
        self.idle_commands = bool(session_settings.get("idle_commands", False))
        self.confirm_general_commands = bool(session_settings.get("confirm_general_commands", False))
        self.local_clarification = local_clarification or self.confirm_general_commands
        self.skip_redundant_confirmation = bool(session_settings.get("skip_redundant_confirmation", False))
        self.machine = VoiceStateMachine(
            float(session_settings["follow_up_timeout_seconds"]),
            float(session_settings.get("dialogue_timeout_seconds", 20.0)),
            continuous_command_seconds=float(session_settings.get("continuous_command_seconds", 0)),
            wake_phrases=(str(config["wake"]["phrase"]), str(wake_settings["phrase"])),
        )
        self._active_dialogue_stt_id: str | None = None
        self.stop_detector: StopDetector | WhisperStopPipeline | None = None
        self.stop_audio_pipeline: StopAudioPipeline | WhisperStopPipeline | None = None
        self.stop_debug_stats: _StopDebugStats | None = None
        self.stop_operation = OperationState.IDLE.value
        self.stop_latched = False
        self._voice_release_pending = False
        self.stop_detector_error: str | None = None
        self._stop_previous_text = ""
        if enable_stop_detector:
            stop_settings = config.get("stop")
            if not isinstance(stop_settings, dict):
                raise ValueError("설정 파일에 stop 항목이 없습니다.")
            selected_operation = (
                str(operation or stop_settings.get("operation", "idle")).upper()
            )
            if selected_operation not in {state.value for state in OperationState}:
                raise ValueError(f"지원하지 않는 테스트 작업 상태입니다: {selected_operation}")
            selected_mode = str(
                stop_detection_mode
                or stop_settings.get("detection_mode", "stable")
            )
            selected_stability = int(
                stop_stability_ms
                if stop_stability_ms is not None
                else stop_settings.get("stability_ms", 200)
            )
            selected_repeat_count = int(
                stop_repeat_count
                if stop_repeat_count is not None
                else stop_settings.get("repeat_count", 1)
            )
            selected_vad_enabled = bool(
                stop_settings.get("vad_enabled", False)
                if stop_vad_enabled is None
                else stop_vad_enabled
            )
            repeat_window_seconds = float(
                stop_settings.get("repeat_window_seconds", 1.5)
            )
            if experimental_korean_stop:
                from whisper_stop_test import MODEL as model_path

                self._korean_stop = WhisperStopPipeline(config)
                self.stop_detector = self.stop_audio_pipeline = self._korean_stop
                selected_mode, selected_vad_enabled = "strict-final", True
                stop_model_language = "ko-whisper-experimental"
            else:
                model_path = _stop_model_path(
                    config,
                    stop_settings,
                    stop_model_language,
                )
                self.stop_detector = StopDetector(
                    model_path,
                    sample_rate=self.sample_rate,
                    detection_mode=selected_mode,
                    stability_ms=selected_stability,
                    model_language=stop_model_language,
                    repeat_count=selected_repeat_count,
                    repeat_window_seconds=repeat_window_seconds,
                )
                stop_vad = _make_stop_vad(
                    config,
                    self.sample_rate,
                    selected_vad_enabled,
                )
                self.stop_audio_pipeline = StopAudioPipeline(
                    self.stop_detector,
                    vad=stop_vad,
                    pre_roll_ms=int(stop_settings.get("pre_roll_ms", 500)),
                )
            self.stop_debug_stats = _StopDebugStats()
            self.stop_operation = selected_operation
            if mock_test is not None and selected_operation == "STOPPED":
                self.stop_latched = True
            self.stop_detection_mode = selected_mode
            self.stop_stability_ms = selected_stability
            self.stop_model_language = stop_model_language
            self.stop_model_path = model_path
            self.stop_vad_enabled = selected_vad_enabled
            self.stop_repeat_count = selected_repeat_count
            self.stop_repeat_window_seconds = repeat_window_seconds

        llm_settings = config.get("llm", {})
        if not isinstance(llm_settings, dict):
            raise ValueError("설정 파일의 llm 항목은 mapping이어야 합니다.")
        self.llm_enabled = (
            bool(llm_settings.get("enabled", False))
            if enable_llm is None
            else enable_llm
        )
        self.llm_parser: IntentParser | None = None
        self.command_validator: CommandValidator | None = None
        self.llm_worker: LLMWorker | None = None
        self.llm_model: str | None = None
        self.llm_timeout = float(llm_settings.get("timeout_seconds", 10))
        self.active_llm_request_id: str | None = None
        self.llm_late_response_count = 0
        if self.llm_enabled:
            self.llm_parser, self.llm_model, self.llm_timeout = _make_intent_parser(
                config,
            )
            self.command_validator = _make_command_validator(config)

        self.stt_timeout = float(stt_settings["timeout_seconds"])
        stt_client = None if no_test_api else _make_stt_client(
            config,
            prompt_enabled=self.prompt_enabled,
        )
        self.worker = _STTWorker(
            stt_client,
            self.stt_timeout,
        )
        if self.llm_enabled:
            assert self.llm_parser is not None
            try:
                self.llm_worker = LLMWorker(
                    self.llm_parser,
                    timeout_seconds=self.llm_timeout,
                )
            except Exception:
                self.worker.close()
                raise
        log_dir = PROJECT_ROOT / "voice_dev" / "logs"
        default_log = f"mock-{uuid.uuid4().hex}.jsonl" if mock_workflow else "performance.jsonl"
        self.logger = PerformanceLogger(performance_log or log_dir / default_log)
        self.next_sample = self.vad.sample_cursor
        self._audio_sample_cursor = self.next_sample
        self.capture_start_sample: int | None = None
        self.capture_next_sample: int | None = None
        self.capture_frames: list[np.ndarray] = []
        self.capture_wake_detected = False
        self.session_started_at: dict[str, float] = {}
        self.session_vad_stats = _VADProbabilityStats()
        self.interval_vad_stats = _VADProbabilityStats()
        self.last_vad_state = "idle"
        self.last_vad_reason = "no inference yet"
        self._transition_index = 0
        if enable_tts:
            self.tts = TTSRouter(
                TTSPlayer(tts_assets_dir, device=tts_device, gain_db=tts_gain_db),
                question_cache,
                tail=(
                    tts_input_tail_ms / 1000
                    if tts_input_tail_ms is not None
                    else float(config.get("tts", {}).get("input_guard_tail_seconds", 0.2))
                ),
            )

    def _debug_enabled(self) -> bool:
        return bool(getattr(self, "debug", False))

    def _report_debug_interval(self) -> None:
        if not self._debug_enabled():
            return
        print(
            f"[DEBUG] state={self.machine.state.value} "
            f"vad_state={self.last_vad_state} "
            f"{self.interval_vad_stats.summary()} "
            f"reason={self.last_vad_reason} "
            f"queue_overflow={self.audio.queue_overflow_count} "
            f"input_overflow={self.audio.input_overflow_count}"
        )
        self.interval_vad_stats.reset()
        if self.stop_debug_stats is not None:
            print(
                self.stop_debug_stats.report(
                    1.0,
                    self.stop_operation,
                    self.audio.queue_overflow_count,
                    self.audio.input_overflow_count,
                )
            )
            self.stop_debug_stats.reset()

    def _debug_wake_result(
        self,
        result: WakeDebugResult,
        confirmation_sample: int,
    ) -> None:
        if not self._debug_enabled():
            return
        if result.candidate_started:
            print(
                f"[KWS CANDIDATE] started sample={result.candidate_observed_sample} "
                f"raw={result.recognized_text!r} "
                f"normalized={result.normalized_text!r}"
            )
        if result.candidate_cancel_reason is not None:
            print(
                f"[KWS CANDIDATE] cancelled after "
                f"{result.candidate_duration_ms or 0.0:.1f}ms: "
                f"{result.candidate_cancel_reason}"
            )
        if result.candidate_confirmed:
            print(
                f"[KWS CANDIDATE] confirmed sample={confirmation_sample} "
                f"observed_sample={result.candidate_observed_sample} "
                f"held={result.candidate_duration_ms or 0.0:.1f}ms "
                f"detection_latency={result.detection_latency_ms or 0.0:.1f}ms"
            )
        if result.new_detection:
            print(f"[KWS EVENT] '{result.wake_phrase}' detected")

    def _log_transitions(self) -> None:
        new_transitions = self.machine.transitions[self._transition_index :]
        for transition in new_transitions:
            if self._debug_enabled():
                print(
                    f"[STATE] {transition.previous.value} -> "
                    f"{transition.current.value} "
                    f"session={transition.session_id}"
                )
            self.logger.record(
                "state_transition",
                transition.session_id,
                from_state=transition.previous.value,
                to_state=transition.current.value,
            )
        self._transition_index = len(self.machine.transitions)

    def _print_idle(self) -> None:
        if getattr(self, "command_test", False):
            print("[COMMAND TEST READY] 다음 명령을 말씀하세요. Ctrl+C로 종료합니다.")
        elif getattr(self, "idle_commands", False):
            print("[IDLE] 일반 명령을 말씀해 주세요.")
        else:
            print("[IDLE] Waiting for wake word...")

    def _start_capture(
        self,
        start_sample: int,
        current_end_sample: int,
        wake_detected: bool,
        candidate_observed_sample: int | None = None,
    ) -> None:
        if self.machine.state == VoiceState.IDLE and wake_detected:
            self.machine.start_command_window(time.monotonic())
        session_id = self.machine.begin_capture()
        if self.buffer.oldest_sample is not None:
            start_sample = max(start_sample, self.buffer.oldest_sample)
        try:
            initial_audio = self.buffer.get_samples(start_sample, current_end_sample)
        except AudioBufferError:
            self.machine.fail(session_id, "audio_buffer_range")
            self._log_transitions()
            self.session_started_at.pop(session_id, None)
            self._reset_audio_context()
            print("[ERROR] 호출어 이전 오디오를 복원할 수 없어 세션을 취소했습니다.")
            return

        pending = self.machine.pending_dialogue
        if (pending is not None and pending.deadline is not None
                and pending.command.validation_status == ValidationStatus.CLARIFY
                and time.monotonic() < pending.deadline):
            max_capture = self.vad.maximum_speech_samples / self.sample_rate
            self.machine.pending_dialogue = replace(
                pending, inflight_until=pending.deadline + max_capture
                + getattr(self, "stt_timeout", 10) + self.llm_timeout + 1,
            )
        self.capture_start_sample = start_sample
        self.capture_next_sample = current_end_sample
        self.capture_frames = [initial_audio]
        self.capture_wake_detected = wake_detected
        self._capture_wake_observation = (
            (candidate_observed_sample, current_end_sample)
            if wake_detected and candidate_observed_sample is not None else None
        )
        self.session_vad_stats.reset()
        self.session_started_at.setdefault(session_id, time.monotonic())
        self.logger.record(
            "wake_detected",
            session_id,
            wake_detected=wake_detected,
        )
        self._log_transitions()
        print("[VAD] Recording speech...")
        if self._debug_enabled():
            candidate_pre_roll = (
                max(0, candidate_observed_sample - start_sample)
                if candidate_observed_sample is not None
                else max(0, initial_audio.size - self.frame_samples)
            )
            print(
                f"[RING] source={'wake' if wake_detected else 'follow-up'} "
                f"range=[{start_sample}, {current_end_sample}) "
                f"candidate_observed_sample={candidate_observed_sample} "
                f"pre_roll={candidate_pre_roll / self.sample_rate:.3f}s "
                f"audio={initial_audio.size / self.sample_rate:.3f}s"
            )

    def _append_capture_frame(
        self,
        frame: np.ndarray,
        frame_start_sample: int,
        frame_end_sample: int,
    ) -> None:
        if self.capture_next_sample is None or self.capture_next_sample >= frame_end_sample:
            return
        start = max(frame_start_sample, self.capture_next_sample)
        self.capture_frames.append(frame[start - frame_start_sample :].reshape(-1).copy())
        self.capture_next_sample = frame_end_sample

    def _reset_capture(self) -> None:
        self.capture_start_sample = None
        self.capture_next_sample = None
        self.capture_frames.clear()
        self.capture_wake_detected = False
        self._capture_wake_observation = None

    def _latest_audio_sample_cursor(self) -> int:
        cursors = [
            getattr(self, "_audio_sample_cursor", 0),
            self.next_sample,
            self.vad.sample_cursor,
        ]
        if self.stop_audio_pipeline is not None:
            cursors.append(self.stop_audio_pipeline.sample_cursor)
        elif self.stop_detector is not None:
            cursors.append(self.stop_detector.sample_cursor)
        return max(cursors)

    def _reset_audio_context(
        self,
        reason: str = "session reset",
        sample_cursor: int | None = None,
        *,
        align_to_latest: bool = True,
    ) -> None:
        if self.machine.state != VoiceState.TRANSCRIBING:
            self._active_dialogue_stt_id = None
        if self.stop_detector is None and sample_cursor is None:
            self.audio.clear_frames()
            self.audio.clear_overflow()
            self.audio.resume_delivery()
        self.buffer = AudioRingBuffer(
            self.sample_rate,
            float(self.config["buffer"]["seconds"]),
        )
        if self.stop_detector is None and sample_cursor is None:
            self.vad.reset()
        else:
            if sample_cursor is None:
                sample_cursor = self._latest_audio_sample_cursor()
            elif align_to_latest:
                sample_cursor = max(sample_cursor, self._latest_audio_sample_cursor())
            self._audio_sample_cursor = sample_cursor
            self.vad.reset(sample_cursor=sample_cursor)
        if self.wake is not None:
            self.wake.reset()
        self._voice_release_pending = False
        self.next_sample = self.vad.sample_cursor
        self.interval_vad_stats.reset()
        self.session_vad_stats.reset()
        self.last_vad_state = "idle"
        self.last_vad_reason = "audio context reset"
        self._reset_capture()
        if self._debug_enabled():
            rearmed = self.machine.state == VoiceState.IDLE and not self.stop_latched
            print(
                f"[KWS] recognizer reset; rearmed={rearmed} "
                f"state={self.machine.state.value} reason={reason!r} "
                f"sample_index={self.next_sample}"
            )

    def _abort_for_overflow(self) -> None:
        queue_overflow = self.audio.queue_overflow_count
        input_overflow = self.audio.input_overflow_count
        last_input_overflow = getattr(self.audio, "last_input_overflow", None)
        router = getattr(self, "tts", None)
        cue = getattr(router, "cue", None)
        print(f"[AUDIO OVERFLOW] state={self.machine.state.value} "
              f"tts_notice={getattr(cue, 'notice', None)!r} "
              f"tts_request={getattr(cue, 'request_id', None)!r} queue_overflow={queue_overflow} input_overflow={input_overflow} "
              f"last_input_sample_and_monotonic={last_input_overflow!r}")
        self.machine.continuous_deadline = None
        self._cancel_tts("audio overflow")
        session_id = self.machine.session_id
        if session_id is not None and self.machine.state in {
            VoiceState.CAPTURING,
            VoiceState.TRANSCRIBING,
            VoiceState.PARSING,
            VoiceState.VALIDATING,
            VoiceState.WAITING_COMMAND,
            *DIALOGUE_WAIT_STATES,
        }:
            self.machine.fail(session_id, "audio_overflow")
            self.session_started_at.pop(session_id, None)
            self.active_llm_request_id = None
        self.logger.record(
            "audio_overflow",
            session_id,
            error_type="audio_overflow",
            audio_overflow=True,
            queue_overflow=queue_overflow,
            input_overflow=input_overflow,
            last_input_overflow=last_input_overflow,
        )
        self._log_transitions()
        print("[ERROR] 오디오 입력 손실이 감지되어 현재 세션을 폐기했습니다.")
        recover = getattr(self.audio, "recover_overflow", None)
        cursor = recover() if callable(recover) else None
        if self.stop_detector is not None:
            if cursor is None:
                self.audio.clear_frames()
                self.audio.clear_overflow()
            try:
                if self.stop_audio_pipeline is not None:
                    if cursor is None:
                        self.stop_audio_pipeline.reset()
                    else:
                        self.stop_audio_pipeline.reset(sample_cursor=cursor)
                else:
                    self.stop_detector.reset()
                self._stop_previous_text = ""
                if self._debug_enabled():
                    print(
                        "[STOP DETECTOR] queue/input overflow; recognizer and "
                        "candidate reset"
                    )
            except StopDetectorError as exc:
                self._fail_stop_detector(exc)
        self._reset_audio_context(sample_cursor=cursor, align_to_latest=False)

    def _fail_stop_detector(self, error: Exception) -> None:
        if getattr(self, "_korean_stop", None) is not None:
            raise StopDetectorError(str(error)) from error
        self.stop_detector_error = type(error).__name__
        self.stop_detector = None
        self.stop_audio_pipeline = None
        if getattr(self, "tts", None) is not None:
            prompt_pending = self._tts_question_id is not None
            self._cancel_tts("local STOP detector failure")
            if prompt_pending:
                self._tts_prompt_failed()
            print("[TTS ERROR] 독립 STOP 검출 장애로 음성 안내를 중단했습니다.", file=sys.stderr)
        print(
            "[ERROR] Local stop detector failed; Phase 1 voice processing "
            f"continues without local stop protection ({self.stop_detector_error}).",
            file=sys.stderr,
        )
        self.logger.record(
            "stop_detector_error",
            self.machine.session_id,
            error_type=self.stop_detector_error,
        )

    def _handle_stop_event(self, event: StopEvent) -> None:
        received_at = time.monotonic()
        previous_operation = self.stop_operation
        workflow = getattr(self, "mock_workflow", None)
        return_enabled = workflow is not None and getattr(self, "mock_test", None) is None
        pour_only = event.event_type == StopEventType.STOP_POUR
        returning = return_enabled and workflow.begin_return(pour_only=pour_only)
        if return_enabled and pour_only and not returning:
            return
        router = getattr(self, "tts", None)
        cue = router.cue if router is not None else None
        playback_or_tail = router is not None and router.blocked(received_at)
        self._cancel_tts("STOP event")
        cancelled_at = time.monotonic()
        if returning:
            self.stop_operation = (OperationState.MOVING.value if pour_only
                                   else OperationState.STOPPED.value)
        else:
            self.stop_operation = OperationState.IDLE.value if pour_only else OperationState.STOPPED.value
        self.stop_latched = not returning
        self.machine.continuous_deadline = None
        if workflow is not None and not returning:
            workflow.finish("INTERRUPTED")
            workflow.selection = None
        interrupted_at = time.monotonic()
        print(
            f"[STOP EVENT] type={event.event_type.value} "
            f"matched={event.matched_phrase!r} "
            f"operation={event.operation_context} "
            f"source={event.source}"
        )
        if self._debug_enabled():
            print(f"[STOP EVENT] recognized_text={event.recognized_text!r}")
            if event.source == "local_voice":
                print(
                    f"[PERF] candidate_to_event="
                    f"{event.detection_latency_ms / 1000.0:.3f}s "
                    f"frame_processing={event.frame_processing_seconds * 1000.0:.3f}ms "
                    "speech_end_to_event=n/a"
                )
            else:
                print(
                    f"[PERF] stop_source={event.source} "
                    f"speech_end_to_event={event.speech_end_to_event_seconds!r}"
                )
        print(
            f"[MOCK STATE] {previous_operation} -> {self.stop_operation} "
            "(test-only; no robot command sent)"
        )

        session_id = self.machine.session_id
        if session_id is not None and self.machine.state != VoiceState.IDLE:
            error_source = (
                "local"
                if event.source == "local_voice"
                else event.source
            )
            if self.machine.fail(
                session_id,
                f"{error_source}_{event.event_type.value.lower()}",
            ):
                self.session_started_at.pop(session_id, None)
                self._log_transitions()
                print(
                    f"[STOP] Invalidated voice session {session_id}; "
                    "any late STT/LLM response will be ignored."
                )
        self.active_llm_request_id = None
        self._active_dialogue_stt_id = None
        self._reset_capture()
        log_fields: dict[str, Any] = {
            "stop_event_type": event.event_type.value,
            "stop_detection_mode": event.recognition_mode,
            "stop_event_source": event.source,
            "stop_operation_context": event.operation_context,
        }
        if event.source == "local_voice":
            log_fields["stop_candidate_to_event_seconds"] = (
                event.detection_latency_ms / 1000.0
            )
        self.logger.record("local_stop_event", session_id, **log_fields)
        if router is not None and self._debug_enabled():
            print(f"[TTS STOP] cue={cue} playback_or_tail={playback_or_tail} "
                  f"sample={event.audio_sample_index}")
        if self._debug_enabled() and event.source == "local_whisper_experimental":
            print(f"[STOP DELIVERY] delivery_ms={(received_at - event.detected_monotonic_time)*1000:.3f} "
                  f"mock_interrupt_ms={(interrupted_at-received_at)*1000:.3f} "
                  f"tts_cancel_request_ms={(cancelled_at-received_at)*1000:.3f}")
        self._reset_audio_context(reason="local stop event")
        if returning:
            pipeline = getattr(self, "_korean_stop", None)
            if pipeline is not None:
                pipeline.reset()
            if pour_only:
                self._start_mock_return()
            else:
                self._mock_stop_ack = self._speak(
                    Speech("stopped"), "MOCK_STOP_ACK", priority=PlaybackPriority.STOP,
                )
                if self._mock_stop_ack is None:
                    self._start_mock_return()
            return
        if router is not None and self.stop_operation == OperationState.STOPPED.value and (
            previous_operation != OperationState.STOPPED.value
        ):
            self._speak(Speech("stopped"), "MOCK_STOPPED", priority=PlaybackPriority.STOP)
        if self.stop_operation == OperationState.STOPPED.value:
            print("[STOP] 모의 정지를 해제하려면 호출어를 말하거나 'release'를 입력하세요.")
        else:
            print("[STOP] Commands latched. Type 'release' for mock release.")

    def _process_stop_frame(
        self,
        frame: np.ndarray,
        sample_index: int | None = None,
    ) -> bool:
        detector = self.stop_detector
        if detector is None or (
            self.stop_latched and self.stop_operation != OperationState.STOPPED.value
        ):
            return False
        try:
            pipeline = self.stop_audio_pipeline
            if pipeline is not None:
                input_sample_index = (
                    pipeline.sample_cursor
                    if sample_index is None
                    else sample_index
                )
                result = pipeline.process_frame(
                    frame,
                    self.stop_operation,
                    sample_index=input_sample_index,
                )
                updates = result.stop_updates
                if self.stop_debug_stats is not None:
                    self.stop_debug_stats.add_audio_frame(
                        frame,
                        input_sample_index,
                        duplicate=result.duplicate_frame,
                        gap_samples=result.gap_samples,
                    )
                    for vad_update in result.vad_updates:
                        self.stop_debug_stats.add_vad_update(vad_update)
                if result.duplicate_frame and self._debug_enabled():
                    print(
                        f"[STOP AUDIO] duplicate frame discarded at "
                        f"sample={sample_index}"
                    )
                if result.gap_samples:
                    print(
                        f"[STOP AUDIO] sample gap={result.gap_samples}; "
                        "VAD history and recognizer reset"
                    )
                if self._debug_enabled():
                    if result.speech_started_sample is not None:
                        print(
                            f"[STOP VAD] speech_started_sample="
                            f"{result.speech_started_sample}"
                        )
                    if result.pre_roll_start_sample is not None:
                        print(
                            f"[STOP PRE-ROLL] samples="
                            f"{result.pre_roll_start_sample}:"
                            f"{result.pre_roll_end_sample} "
                            f"duration="
                            f"{(result.pre_roll_end_sample - result.pre_roll_start_sample) / self.sample_rate:.3f}s"
                        )
                    if result.speech_ended_sample is not None:
                        print(
                            f"[STOP VAD] speech_ended_segment_sample="
                            f"{result.speech_ended_sample}; recognizer reset"
                        )
            else:
                update = detector.process_frame(
                    frame,
                    self.stop_operation,
                    sample_index=detector.sample_cursor,
                )
                updates = (update,)
                if self.stop_debug_stats is not None:
                    self.stop_debug_stats.add_audio_frame(
                        frame,
                        detector.sample_cursor - frame.shape[0],
                    )
        except (StopDetectorError, ValueError) as exc:
            if getattr(self, "_korean_stop", None) is not None:
                raise StopDetectorError(str(exc)) from exc
            self._fail_stop_detector(exc)
            return False
        if self._poll_korean_stop():
            return True
        for update in updates:
            if self.stop_debug_stats is not None:
                self.stop_debug_stats.add(update)
            self._stop_previous_text = _print_stop_update(
                update,
                self._debug_enabled(),
                self._stop_previous_text,
            )
            if update.event is not None and self._allows_stop_event(update.event):
                self._handle_stop_event(update.event)
                return True
        return False

    def _allows_stop_event(self, event: StopEvent) -> bool:
        return event.event_type != StopEventType.STOP_POUR or getattr(self, "allow_pour_stop", True)

    def _poll_korean_stop(self) -> bool:
        pipeline = getattr(self, "_korean_stop", None)
        if pipeline is None or self.stop_latched or self.audio.overflowed.is_set():
            return False
        router = getattr(self, "tts", None)
        playback_active = router is not None and router.blocked(time.monotonic())
        event = pipeline.poll(self.stop_operation, playback_active=playback_active)
        if event is None or not self._allows_stop_event(event):
            return False
        self._handle_stop_event(event)
        return True

    def _drain_stop_frames_before_response(self) -> None:
        if self.stop_detector is None:
            return
        while not self.stop_latched and not self.audio.overflowed.is_set():
            try:
                if hasattr(self.audio, "read_queued_frame_with_index"):
                    frame, sample_index = self.audio.read_queued_frame_with_index()
                else:
                    frame = self.audio.frames.get_nowait()
                    sample_index = (
                        self.stop_audio_pipeline.sample_cursor
                        if self.stop_audio_pipeline is not None
                        else self.stop_detector.sample_cursor
                    )
            except queue.Empty:
                self._poll_korean_stop()
                return
            self._audio_sample_cursor = max(
                self._audio_sample_cursor,
                sample_index + frame.shape[0],
            )
            self._process_stop_frame(frame, sample_index)

    def _ready_for_voice_response(self) -> bool:
        self._drain_stop_frames_before_response()
        pipeline = getattr(self, "_korean_stop", None)
        return not self.audio.overflowed.is_set() and (pipeline is None or not pipeline.pending)

    def _release_mock_stop(self, *, source: str) -> bool:
        """Rearm this prototype only. An external approval path would be separate."""
        if self.stop_detector is None and not getattr(
            self,
            "llm_enabled",
            False,
        ):
            print(
                "[STOP CONTROL] Release refused: local stop detector "
                "or LLM stop path is not available."
            )
            return False
        if self.stop_detector is None and source == "terminal":
            self.audio.resume_delivery()
        discard_queued_frames = getattr(self.audio, "discard_queued_frames", None)
        if callable(discard_queued_frames):
            sample_cursor = max(
                self._latest_audio_sample_cursor(),
                discard_queued_frames(),
            )
        else:
            self.audio.clear_frames()
            sample_cursor = self._latest_audio_sample_cursor()
        if self.stop_detector is not None:
            try:
                if self.stop_audio_pipeline is not None:
                    intentionally_discarded_samples = max(
                        0,
                        sample_cursor
                        - self.stop_audio_pipeline.sample_cursor,
                    )
                    self.stop_audio_pipeline.reset(
                        sample_cursor=sample_cursor,
                    )
                    if (
                        intentionally_discarded_samples
                        and self._debug_enabled()
                    ):
                        print(
                            "[STOP AUDIO] intentional discard while "
                            f"latched: samples={intentionally_discarded_samples} "
                            f"duration={intentionally_discarded_samples / self.sample_rate:.3f}s"
                        )
                else:
                    self.stop_detector.reset()
            except StopDetectorError as exc:
                self._fail_stop_detector(exc)
                return False
        self._stop_previous_text = ""
        self.stop_operation = OperationState.IDLE.value
        self.stop_latched = False
        self._cancel_tts("mock release")
        self._reset_audio_context(
            reason="voice test release" if source == "voice" else "explicit test release",
            sample_cursor=sample_cursor,
        )
        next_input = (
            "입력이 가능해지면 바로 일반 명령을 말씀해 주세요."
            if getattr(self, "idle_commands", False)
            else "새 명령을 하려면 호출어를 다시 말해 주세요."
        )
        print(f"[STOP CONTROL] Mock release source={source}; command processing re-armed in IDLE. {next_input}")
        self._speak(Speech("release"), "MOCK_RELEASE")
        return True

    def _mock_motion_active(self) -> bool:
        workflow = getattr(self, "mock_workflow", None)
        return (workflow is not None and getattr(self, "mock_test", None) is None
                and (workflow.active is not None or workflow.returning is not None))

    def _start_mock_return(self) -> None:
        if getattr(self, "_mock_stop_ack", None) is not None:
            pipeline = getattr(self, "_korean_stop", None)
            if pipeline is not None:
                pipeline.reset()
        self._mock_stop_ack = None
        self.stop_operation = OperationState.MOVING.value
        print(f"[MOCK RETURN] RETURNING_{self.mock_workflow.returning}. Type complete when arrived.")

    def _finish_mock_motion(self, reason: str) -> None:
        session_id = self.machine.session_id
        if session_id is not None and self.machine.state != VoiceState.IDLE:
            self.machine.fail(session_id, reason)
            self.session_started_at.pop(session_id, None)
            self._log_transitions()
        self.machine.continuous_deadline = None
        self.active_llm_request_id = None
        self._active_dialogue_stt_id = None
        sample_cursor = self.audio.discard_queued_frames()
        self._reset_audio_context(reason=reason, sample_cursor=sample_cursor)
        self.stop_operation = OperationState.IDLE.value

    def _poll_stop_controls(
        self,
        commands: queue.Queue[str] | None,
        *, stop_just_latched: bool = False,
    ) -> bool:
        if commands is None:
            return False
        while True:
            try:
                command = commands.get_nowait()
            except queue.Empty:
                return False
            workflow = getattr(self, "mock_workflow", None)
            action = command.strip().casefold()
            mode = getattr(self, "mock_test", None)
            if workflow is None and action.startswith("announce "):
                if not self.announce_meal_result(action.removeprefix("announce ")):
                    print("[TTS] 안내를 재생할 수 없습니다. 결과 이름과 TTS 대기 상태를 확인해 주세요.")
                continue
            if mode and action == "attempt":
                print(f"[MOCK TEST ATTEMPT] mode={mode} state={self.stop_operation} "
                      f"sample={self._latest_audio_sample_cursor()}")
                continue
            if mode == "tts-stop" and action == "probe":
                if not self.stop_latched:
                    self._speak(Speech("ask_people_or_seats"), "MOCK_TEST_TTS")
                continue
            if workflow is not None:
                if workflow.returning and action == "complete":
                    if getattr(self, "_mock_stop_ack", None) is not None:
                        print("[MOCK RETURN] Return starts after the stop announcement.")
                        continue
                    arrived_home = workflow.returning == "HOME"
                    workflow.complete_return()
                    self._finish_mock_motion("return_completed")
                    speech = (Speech("home_arrived", "홈 위치에 도착했습니다.")
                              if arrived_home else Speech("complete"))
                    self._speak(speech, "MOCK_RETURN_COMPLETED")
                    continue
                if workflow.returning and (action in {"fail", "release"} or action.startswith("state ")):
                    print("[MOCK RETURN] Return remains active until arrival is confirmed.")
                    continue
                if action == "progress":
                    if not self.stop_latched and workflow.active is not None:
                        workflow.progress()
                        self._speak(Speech("mock_progress", "모의 작업을 진행 중입니다."), "MOCK_PROGRESS")
                    continue
                if action in {"complete", "fail"}:
                    if not self.stop_latched and workflow.finish(
                        "COMPLETED" if action == "complete" else "FAILED"
                    ):
                        self._finish_mock_motion("mock_task_finished")
                        self._speak(Speech("complete" if action == "complete" else "task_failed"),
                                    "MOCK_COMPLETED" if action == "complete" else "MOCK_FAILED")
                    continue
                if workflow.active is not None and action.startswith("state "):
                    print("[MOCK TASK] Finish or stop the active task before changing state.")
                    continue
            operation, release, quit_requested = _apply_stop_control(
                command,
                self.stop_operation,
            )
            if quit_requested:
                if workflow is not None:
                    workflow.finish("UNFINISHED_AT_EXIT")
                return True
            if release:
                korean = getattr(self, "_korean_stop", None)
                if korean is not None and (
                    stop_just_latched or self._poll_korean_stop() or not self.stop_latched
                ):
                    print("[STOP CONTROL] No prior latch to release. Retry after STOP is confirmed.")
                    stop_just_latched = self.stop_latched
                    continue
                self._release_mock_stop(source="terminal")
                continue
            if operation != self.stop_operation:
                if self.stop_detector is not None:
                    try:
                        if self.stop_audio_pipeline is not None:
                            self.stop_audio_pipeline.reset()
                        else:
                            self.stop_detector.reset()
                    except StopDetectorError as exc:
                        self._fail_stop_detector(exc)
                        continue
                    self._stop_previous_text = ""
                print(f"[MOCK STATE] {self.stop_operation} -> {operation}")
                self.stop_operation = operation
                if self.stop_latched:
                    self._voice_release_pending = False
                    self.wake.reset()

    def _submit_transcription(
        self,
        segment: SpeechSegment,
        end_reason: str = "speech ended",
        speech_ended_at: float | None = None,
        voiced_duration_seconds: float = 0.0,
    ) -> None:
        session_id = self.machine.session_id
        if session_id is None or self.capture_start_sample is None:
            return
        if segment.too_long:
            self.machine.fail(session_id, "speech_too_long")
            self.logger.record(
                "session_error",
                session_id,
                error_type="speech_too_long",
            )
            self._log_transitions()
            maximum_seconds = self.vad.maximum_speech_samples / self.sample_rate
            print(f"[ERROR] 최대 발화 길이 {maximum_seconds:g}초를 초과했습니다.")
            self.session_started_at.pop(session_id, None)
            self._reset_audio_context()
            return
        if segment.valid and getattr(self, "mock_test", None) == "short-reply":
            if self.machine.resume_dialogue_capture(session_id):
                self._log_transitions()
                if not self._expire_dialogue():
                    print("[MOCK TEST LONG INPUT] Short-reply probe requires a shorter utterance.")
                    self._reset_audio_context(reason="diagnostic speech discarded")
            return
        pending = self.machine.pending_dialogue
        minimum_reply_seconds = float("inf")
        if pending is not None and getattr(self, "mock_test", None) != "short-reply":
            if pending.command.validation_status == ValidationStatus.CLARIFY:
                minimum_reply_seconds = getattr(self, "clarification_minimum_speech_seconds", float("inf"))
            elif pending.command.validation_status == ValidationStatus.CONFIRM_REQUIRED:
                minimum_reply_seconds = getattr(self, "confirmation_minimum_speech_seconds", float("inf"))
        if not segment.valid and voiced_duration_seconds < minimum_reply_seconds:
            if self.machine.resume_dialogue_capture(session_id):
                self._log_transitions()
                if not self._expire_dialogue():
                    if getattr(self, "trace_short_dialogue", False):
                        pending = self.machine.pending_dialogue
                        voiced_end = segment.end_sample - self.vad.padding_samples
                        print("[SHORT DIALOGUE TRACE] " + json.dumps({
                            "state": self.machine.state.value, "session_id": session_id,
                            "question": pending.question.value,
                            "capture_start": self.capture_start_sample, "capture_end": segment.end_sample,
                            "voice_start": voiced_end - round(voiced_duration_seconds * self.sample_rate),
                            "voice_end": voiced_end, "voiced_seconds": voiced_duration_seconds,
                            "deadline": pending.deadline, "disposition": "discarded",
                        }))
                    self._reset_audio_context(reason="short dialogue capture discarded")
                    print("[DIALOGUE] 짧은 답변을 폐기했습니다. 기존 제한 시간 안에 다시 답해 주세요.")
                    if self.machine.state == VoiceState.WAITING_CONFIRMATION:
                        print('[DIALOGUE] “응” 또는 “어, 해 줘”로 승인하고 “아니요”로 거부할 수 있습니다.')
                return
            if self.machine.resume_waiting_command(session_id):
                self._log_transitions()
                if not self._expire_follow_up():
                    self._reset_audio_context(reason="short first-command capture discarded")
                    print("[WAITING_COMMAND] 짧은 발화를 폐기했습니다. 기존 제한 시간까지 기다립니다.")
                return
            self.machine.fail(session_id, "speech_too_short")
            self.logger.record(
                "session_error",
                session_id,
                error_type="speech_too_short",
            )
            self._log_transitions()
            print("[ERROR] 발화가 너무 짧아 세션을 취소했습니다.")
            self.session_started_at.pop(session_id, None)
            self._reset_audio_context()
            return

        captured = np.concatenate(self.capture_frames)
        end_offset = segment.end_sample - self.capture_start_sample
        if end_offset <= 0 or end_offset > captured.size:
            self.machine.fail(session_id, "invalid_audio_range")
            self._log_transitions()
            self.session_started_at.pop(session_id, None)
            self._reset_audio_context()
            print("[ERROR] VAD 발화 구간과 캡처 구간이 겹치지 않아 세션을 취소했습니다.")
            return
        captured = captured[:end_offset].copy()
        if captured.size == 0:
            self.machine.fail(session_id, "empty_audio")
            self._log_transitions()
            self.session_started_at.pop(session_id, None)
            self._reset_audio_context()
            print("[ERROR] STT에 전달할 오디오가 비어 있습니다.")
            return

        if not self.machine.begin_transcription(session_id):
            self._reset_capture()
            return
        if self.stop_detector is None and getattr(self, "tts", None) is None:
            self.audio.pause_delivery()
        print("[VAD] Speech ended")
        print("[STT] Transcribing...")
        if self._debug_enabled():
            print(
                f"[VAD SEGMENT] range=[{segment.start_sample}, {segment.end_sample}) "
                f"reason={end_reason!r} "
                f"captured={captured.size / self.sample_rate:.3f}s "
                f"{self.session_vad_stats.summary()}"
            )
        duration = captured.size / self.sample_rate
        if self._debug_enabled():
            endpoint = time.monotonic() if speech_ended_at is None else speech_ended_at
            voiced_end = max(0, segment.end_sample - self.vad.padding_samples)
            wait = max(0, self.next_sample - voiced_end) / self.sample_rate
            print(f"[VOICE LATENCY] session={session_id} voiced_end_sample={voiced_end} "
                  f"vad_endpoint_sample={self.next_sample} vad_wait_estimate_s={wait:.6f} "
                  f"voice_end_estimate_monotonic={endpoint-wait:.6f} vad_monotonic={endpoint:.6f}")
        self.logger.record(
            "speech_captured",
            session_id,
            speech_duration_seconds=duration,
        )
        self.logger.record(
            "stt_request",
            session_id,
            prompt_enabled=self.prompt_enabled,
        )
        self._log_transitions()
        speech_ended_at = time.monotonic() if speech_ended_at is None else speech_ended_at
        submitted_at = time.monotonic()
        if self._debug_enabled():
            print(f"[VOICE STAGE] stage=stt_submit session={session_id} monotonic={submitted_at:.6f}")
        self._active_dialogue_stt_id = (
            uuid.uuid4().hex if self.machine.pending_dialogue is not None else None
        )
        wake_timing = None
        observation = getattr(self, "_capture_wake_observation", None)
        if observation is not None and voiced_duration_seconds > 0:
            voiced_end = segment.end_sample - self.vad.padding_samples
            voiced_start = max(0, voiced_end - round(voiced_duration_seconds * self.sample_rate))
            wake_timing = WakeTiming(*observation, voiced_start, voiced_end, self.sample_rate)
        capture_dir = getattr(self, "capture_wav_dir", None)
        diagnostic_wav = (
            capture_dir / f"stt-{session_id}-{self.capture_start_sample}-{segment.end_sample}.wav"
            if capture_dir is not None else None
        )
        try:
            self.worker.submit(
                _STTRequest(
                    diagnostic_wav=diagnostic_wav,
                    context_prompt=(reply_transcription_prompt(pending) if pending is not None else None),
                    wake_timing=wake_timing,
                    request_id=self._active_dialogue_stt_id,
                    session_id=session_id,
                    pcm=captured,
                    submitted_at=submitted_at,
                    session_started_at=self.session_started_at[session_id],
                    speech_ended_at=speech_ended_at,
                    wake_detected=self.capture_wake_detected,
                )
            )
        except RuntimeError as exc:
            self.machine.fail(session_id, "worker_queue")
            self.logger.record(
                "session_error",
                session_id,
                error_type="worker_queue",
            )
            self._log_transitions()
            print(f"[ERROR] {exc}")
            self.session_started_at.pop(session_id, None)
            self._reset_audio_context()
        finally:
            self._reset_capture()

    def _submit_llm_request(
        self,
        session_id: str,
        command_text: str,
        stt_response: _STTResponse,
    ) -> bool:
        worker = self.llm_worker
        if worker is None or self.machine.state != VoiceState.PARSING:
            return False
        request_id = uuid.uuid4().hex
        submitted_at = time.monotonic()
        self.active_llm_request_id = request_id
        if self._debug_enabled():
            print(f"[VOICE STAGE] stage=gpt_submit session={session_id} "
                  f"request={request_id} monotonic={submitted_at:.6f}")
        pending = self.machine.pending_dialogue
        analysis = None
        source = "local_clarification"
        pour_stop_text = "".join(normalize_stop_text(command_text).split())
        disabled_pour_stop = not getattr(self, "allow_pour_stop", True) and pour_stop_text in {
            "그만따라", "그만따라줘", "그만따라주세요", "물그만따라", "물그만따라줘", "물그만따라주세요",
            "물따르지마", "물따르지마세요",
        }
        if disabled_pour_stop or is_repeated_transcript(command_text):
            source = "local_transcript_guard"
            analysis = IntentAnalysis(
                intent=Intent.NO_COMMAND, people_count=None, target_seats=[], beverage=None,
                target_ratio=None, pour_mode=None, confirmation=None, ambiguous=False,
                multiple_intents=False, negated=False, unsupported_parameter=False,
            )
            if disabled_pour_stop:
                print("[STT GUARD] 따르기 중지 표현을 무시했습니다. 전체 정지는 ‘정지’입니다.")
            else:
                print("[STT GUARD] Repeated transcript ignored; API request skipped.")
        elif (getattr(self, "_korean_stop", None) is not None
              and is_exact_korean_stop(command_text)):
            source = "local_stop_transcript"
            analysis = IntentAnalysis(
                intent=Intent.STOP, people_count=None, target_seats=[], beverage=None,
                target_ratio=None, pour_mode=None, confirmation=None, ambiguous=False,
                multiple_intents=False, negated=False, unsupported_parameter=False,
            )
            print("[LLM] Exact STOP transcript; API request skipped.")
        elif pending is not None and getattr(self, "local_clarification", False):
            analysis = exact_clarification(pending, command_text)
            if analysis is not None:
                print("[LLM] Exact local clarification; API request skipped.")
        elif pending is None and getattr(self, "skip_redundant_confirmation", False):
            analysis = exact_task_request(command_text)
            if analysis is not None:
                source = "local_command"
                print("[LLM] Exact local command; API request skipped.")
        if analysis is not None:
            worker.responses.put_nowait(LLMResponse(
                request_id, session_id, command_text,
                IntentParseResult(command_text, analysis, 0), None, 0, 0,
                submitted_at, time.monotonic(), stt_response.session_started_at, source=source,
            ))
            return True
        if getattr(self, "skip_redundant_confirmation", False):
            command_text = normalize_seat_phrase(command_text)
        context = f"operation={self.stop_operation}"
        if not getattr(self, "allow_pour_stop", True):
            context += "; 따르기만 중지하는 표현은 현재 지원하지 않으므로 NO_COMMAND로 분류한다."
        if getattr(self.command_validator, "allow_default_pour", False):
            context += "; 수위 표현 없는 물 요청은 WATER로 해석하고 수위·방식은 null, 모호하지 않음으로 둔다."
        if pending is not None:
            context += f"; pending_intent={pending.command.intent.value}; question={pending.question.value}"
        try:
            worker.submit(
                LLMRequest(
                    request_id=request_id,
                    session_id=session_id,
                    raw_text=command_text,
                    context=context,
                    submitted_at=submitted_at,
                    session_started_at=stt_response.session_started_at,
                )
            )
        except RuntimeError as exc:
            self.active_llm_request_id = None
            if self.machine.fail(session_id, "llm_queue"):
                self.session_started_at.pop(session_id, None)
                self.logger.record(
                    "session_error",
                    session_id,
                    error_type="llm_queue",
                )
                self._log_transitions()
                print(f"[ERROR] {exc}")
            return False
        self.logger.record(
            "llm_request",
            session_id,
            llm_model=self.llm_model or "configured",
        )
        print("[LLM] Structured intent analysis started")
        if self._debug_enabled():
            print(
                f"[LLM DEBUG] request_id={request_id} "
                f"session_id={session_id} state={self.machine.state.value}"
            )
        return True

    def _discard_llm_response(self, response: LLMResponse) -> None:
        self.llm_late_response_count += 1
        self.logger.record(
            "llm_response_discarded",
            response.session_id,
            late_llm_response=True,
            llm_queue_wait_seconds=response.worker_queue_wait_seconds,
            llm_api_call_seconds=response.llm_api_call_seconds,
        )
        if self._debug_enabled():
            print(
                f"[LLM] Ignored stale response session={response.session_id} "
                f"request={response.request_id}"
            )

    def _record_llm_completion(
        self,
        response: LLMResponse,
        command: InternalCommand | None,
        validation_seconds: float,
    ) -> None:
        finished_at = time.monotonic()
        if self._debug_enabled():
            print(f"[VOICE STAGE] stage=gpt_complete session={response.session_id} "
                  f"request={response.request_id} source={response.source} "
                  f"monotonic={response.completed_at:.6f} validated={finished_at:.6f}")
        self.logger.record(
            "llm_complete" if response.source == "openai" else f"{response.source}_complete",
            response.session_id,
            llm_queue_wait_seconds=response.worker_queue_wait_seconds,
            llm_api_call_seconds=response.llm_api_call_seconds,
            command_validation_seconds=validation_seconds,
            stt_to_llm_seconds=finished_at - response.submitted_at,
            total_processing_seconds=finished_at - response.session_started_at,
            llm_model=(self.llm_model or "configured") if response.source == "openai" else response.source,
            intent=Intent.NO_COMMAND.value if command is None else command.intent.value,
            validation_status=None if command is None else command.validation_status.value,
            related_command_id=None if command is None else command.related_command_id,
            safety_block_reason=None if command is None else command.safety_block_reason,
        )
        if self._debug_enabled():
            print(
                f"[PERF] llm_queue_wait={response.worker_queue_wait_seconds:.3f}s "
                f"llm_api_call={response.llm_api_call_seconds:.3f}s "
                f"validation={validation_seconds:.6f}s "
                f"stt_to_llm={finished_at - response.submitted_at:.3f}s "
                f"total_session={finished_at - response.session_started_at:.3f}s"
            )

    def _cancel_tts(self, reason: str) -> None:
        self._pending_mock_start = None
        self._mock_readback_finished = False
        router = getattr(self, "tts", None)
        if router is not None:
            router.invalidate(reason=reason)
            self._tts_question_id = None
            self._tts_reply_arm = None

    def announce_meal_result(self, result: str, *, command_id: str | None = None) -> bool:
        """Play a meal result on the voice loop. False means playback was not accepted."""
        speech = {
            "cup_missing": Speech("cup_missing", "컵이 보이지 않습니다."),
            "clear_done": Speech("clear_done", "모두 정리했어요"),
            "clear_failed": Speech("clear_failed", "그릇확인이 어렵습니다"),
        }.get(result)
        router = getattr(self, "tts", None)
        if (speech is None or router is None or self.stop_latched
                or self.machine.state not in {VoiceState.IDLE, VoiceState.WAITING_COMMAND}
                or self.machine.pending_dialogue is not None or router.blocked(time.monotonic())):
            return False
        if self._speak(speech, "MEAL_RESULT", command_id=command_id) is None:
            return False
        print(f"[TTS MEAL RESULT] {speech.text}")
        return True

    def _speak(
        self, speech: Speech, notice: str, session_id: str | None = None,
        command_id: str | None = None, wait_seconds: float | None = None, *,
        priority: int = PlaybackPriority.NORMAL,
    ) -> Cue | None:
        router = getattr(self, "tts", None)
        if router is None or (self._mock_motion_active() and notice != "MOCK_STOP_ACK"):
            return
        if self.stop_detector_error is not None:
            if wait_seconds is not None:
                if self.tts_text_fallback:
                    self._arm_tts_reply(time.monotonic(), wait_seconds)
                else:
                    self._tts_prompt_failed()
            return
        self._pending_mock_start = None
        self._mock_readback_finished = False
        cue = router.speak(speech, notice=notice, session_id=session_id, command_id=command_id,
                           wait_seconds=wait_seconds, priority=priority)
        self._tts_audio_blocked = True
        self._tts_reply_arm = None
        if wait_seconds is None:
            return cue
        self._tts_question_id = cue.question_id
        if self.machine.state == VoiceState.WAITING_COMMAND:
            self.machine.waiting_started_at = self.machine.waiting_deadline = None
        elif self.machine.pending_dialogue is not None:
            self.machine.pending_dialogue = replace(self.machine.pending_dialogue, deadline=None)
        return cue

    def _start_announced_mock_task(self) -> None:
        pending = getattr(self, "_pending_mock_start", None)
        if pending is None or not self._mock_readback_finished or not self._ready_for_voice_response():
            return
        if self._pending_mock_start is not pending:
            return  # STOP may have run while queued input was drained.
        self._pending_mock_start = None
        self._mock_readback_finished = False
        cue, command = pending
        if cue.generation != self.tts.generation or self.stop_detector_error is not None:
            return
        operation = self.mock_workflow.start(command, self.stop_operation, self.stop_latched)
        if operation is not None:
            self.stop_operation = operation
            print(f"[VIRTUAL COMMAND] {json.dumps(_internal_command_payload(command), ensure_ascii=False)}")

    def _arm_tts_reply(self, when: float, duration: float) -> None:
        if self.machine.state == VoiceState.WAITING_COMMAND:
            self.machine.waiting_started_at = when
            self.machine.waiting_deadline = when + duration
            if self.machine.continuous_deadline is not None:
                self.machine.start_command_window(when)
        elif self.machine.pending_dialogue is not None:
            self.machine.pending_dialogue = replace(self.machine.pending_dialogue, deadline=when + duration)

    def _tts_prompt_failed(self) -> None:
        session_id = self.machine.session_id
        if session_id is not None and self.machine.fail(session_id, "tts_prompt_failed"):
            self.active_llm_request_id = None
            self.session_started_at.pop(session_id, None)
            self._log_transitions()
            self._reset_audio_context(reason="TTS prompt failure")
            print("[TTS] 정확한 음성 질문을 제공하지 못해 답변 대기를 취소했습니다.")

    def _poll_tts(self, now: float | None = None) -> None:
        router = getattr(self, "tts", None)
        if router is None:
            return
        now = time.monotonic() if now is None else now
        completed = router.poll(now)
        stop_ack = getattr(self, "_mock_stop_ack", None)
        if stop_ack is not None:
            if completed is not None and completed.cue == stop_ack and completed.error:
                print(f"[TTS ERROR] {stop_ack.notice}: {completed.error}")
            if router.cue != stop_ack and not router.player.is_playing():
                self._start_mock_return()
            return
        if completed is None:
            self._start_announced_mock_task()
            return
        cue = completed.cue
        if completed.error:
            print(f"[TTS ERROR] {cue.notice}: {completed.error}", file=sys.stderr)
        elif self._debug_enabled():
            print(f"[TTS] completed notice={cue.notice} generation={cue.generation} "
                  f"question={cue.question_id} request={cue.request_id}")
        pending_start = getattr(self, "_pending_mock_start", None)
        if pending_start is not None and cue == pending_start[0]:
            if completed.error is not None:
                self._pending_mock_start = None
                print("[MOCK TASK] 시작 안내가 완료되지 않아 명령을 취소했습니다.")
            else:
                self._mock_readback_finished = True
                self._start_announced_mock_task()
            return
        if (
            cue.wait_seconds is None or cue.question_id != self._tts_question_id
            or cue.session_id != self.machine.session_id
        ):
            return
        pending = self.machine.pending_dialogue
        if (
            self.machine.state not in {VoiceState.WAITING_COMMAND, *DIALOGUE_WAIT_STATES}
            or (pending is None and cue.notice not in {"WAKE", "WAKE_RETRY"})
            or (pending is not None and
                (pending.command.command_id != cue.command_id or pending.question.value != cue.notice))
        ):
            return
        self._tts_question_id = None
        if not completed.error or self.tts_text_fallback:
            if completed.error:
                question = pending.command.clarification_question if pending is not None else None
                print(f"[TTS TEXT FALLBACK] {question or '말씀해 주세요.'}")
            # The provisional deadline also bounds waiting if the microphone
            # stops delivering. On the first clean frame, start the full budget.
            self._tts_reply_arm = (cue.session_id, self.machine.state, cue.wait_seconds)
            self._arm_tts_reply(max(completed.at, router.quiet_until), cue.wait_seconds)
        else:
            self._tts_prompt_failed()

    def _emit_notice(
        self, notice: Notice, command: InternalCommand, message: str | None = None,
        *, speak: bool = True, wait_seconds: float | None = None,
    ) -> Cue | None:
        print("[USER NOTICE] " + json.dumps({
            "event": notice.value,
            "session_id": command.session_id,
            "command_id": command.command_id,
            "intent": command.intent.value,
            "missing_fields": list(command.missing_fields),
            "people_count": command.people_count,
            "target_seats": list(command.target_seats),
            "beverage": command.beverage.value if command.beverage else None,
            "target_ratio": command.target_ratio,
            "message": message,
            "rejection_code": command.rejection_code,
        }, ensure_ascii=False))
        workflow = getattr(self, "mock_workflow", None)
        if notice == Notice.COMMAND_REJECTED and workflow is not None and workflow.active is not None:
            print("[MOCK TASK] Active task remains open. Type complete or fail before retrying.")
        if not speak or getattr(self, "tts", None) is None:
            return
        try:
            speech = speech_for(notice, command)
        except ValueError as exc:
            print(f"[TTS ERROR] {exc}", file=sys.stderr)
            if wait_seconds is not None:
                self._tts_prompt_failed()
            return
        if speech is None:
            return
        if speech.text is not None:
            label = "TTS READBACK" if notice == Notice.COMMAND_READY else "TTS QUESTION"
            print(f"[{label}] {speech.text}")
        return self._speak(speech, notice.value, command.session_id, command.command_id, wait_seconds)


    def _finish_dialogue(self, command: InternalCommand, notice: Notice) -> None:
        assert command.session_id is not None
        self.machine.continuous_deadline = None
        self.machine.complete_validation(command.session_id)
        self.active_llm_request_id = None
        self.session_started_at.pop(command.session_id, None)
        self._log_transitions()
        self._reset_audio_context(reason="dialogue ended")
        self._emit_notice(notice, command)
        self._print_idle()

    def _retry_dialogue(self, pending: PendingDialogue, reason: str) -> None:
        self.active_llm_request_id = None
        command = pending.command
        router = getattr(self, "tts", None)
        if router is not None and pending.replayed:
            self._finish_dialogue(replace(command, rejection_code="INVALID_DIALOGUE_REPLY"),
                                  Notice.COMMAND_REJECTED)
            return
        self._emit_notice(Notice.COMMAND_REJECTED, command, reason, speak=False)
        wait_seconds = None
        if router is not None:
            assert pending.deadline is not None
            wait_seconds = max(0.0, pending.deadline - time.monotonic())
            pending = replace(pending, replayed=True)
        self.machine.wait_for_dialogue(replace(pending, inflight_until=None))
        self._log_transitions()
        self._reset_audio_context(reason="waiting for a valid dialogue reply")
        self._emit_notice(pending.question, command, command.clarification_question,
                          wait_seconds=wait_seconds)

    def _apply_dialogue_reply(
        self, pending: PendingDialogue, analysis: IntentAnalysis, text: str,
    ) -> InternalCommand | None:
        command = pending.command
        awaiting_approval = command.validation_status == ValidationStatus.CONFIRM_REQUIRED
        correction = corrected_object_id(command, text) if pending.question == Notice.CONFIRM_COMMAND else None
        if clean_reply(analysis) and analysis.intent == Intent.CANCEL:
            self._finish_dialogue(command, Notice.COMMAND_CANCELLED)
            return None
        if (correction is None and awaiting_approval and clean_reply(analysis)
                and analysis.intent == Intent.DENY and analysis.confirmation is False):
            self._finish_dialogue(command, Notice.CONFIRMATION_DENIED)
            return None

        if pending.question == Notice.ASK_OBJECT and command.intent == Intent.UNKNOWN:
            updated = exact_clarification(pending, text)
        elif correction is not None:
            updated = command_analysis(command).model_copy(
                update={"object_id": correction, "use_selected_object": False},
            )
        elif awaiting_approval:
            updated = command_analysis(command) if approval_reply(analysis, text, question=pending.question) else None
        else:
            updated = merge_reply(pending, analysis, text)
        if updated is None:
            self._retry_dialogue(pending, "현재 질문에 대한 답을 말씀해 주세요.")
            return None

        assert self.command_validator is not None
        workflow = getattr(self, "mock_workflow", None)
        result = self.command_validator.validate(
            updated,
            object_selection=workflow.selection if workflow else None,
            raw_text=command.raw_text, session_id=command.session_id, source=command.source,
            operation_state=self.stop_operation, stop_latched=self.stop_latched,
        )
        result = replace(result, command_id=command.command_id, timestamp=command.timestamp)
        approved = awaiting_approval and correction is None and (
            question_for(result) == pending.question
            or (pending.question == Notice.CONFIRM_COMMAND and result.validation_status == ValidationStatus.READY)
        )
        if approved and not result.safety_block_reason:
            return replace(
                result, confirmation=True, related_command_id=command.command_id,
                validation_status=ValidationStatus.READY, requires_confirmation=False,
                clarification_question=None, missing_fields=(),
            )
        return result

    def _expire_dialogue(self, now: float | None = None) -> bool:
        pending = self.machine.pending_dialogue
        if pending is None or pending.deadline is None:
            return False
        deadline = pending.deadline
        if pending.inflight_until is not None and self.machine.state in {
            VoiceState.CAPTURING, VoiceState.TRANSCRIBING, VoiceState.PARSING,
        }:
            deadline = pending.inflight_until
        if (time.monotonic() if now is None else now) < deadline:
            return False
        session_id = pending.command.session_id
        assert session_id is not None
        if not self.machine.fail(session_id, "dialogue_timeout"):
            return False
        self.active_llm_request_id = None
        self.session_started_at.pop(session_id, None)
        self._log_transitions()
        self.logger.record("dialogue_timeout", session_id, command_id=pending.command.command_id)
        self._reset_audio_context(reason="dialogue timeout")
        self._emit_notice(Notice.DIALOGUE_TIMEOUT, pending.command)
        self._print_idle()
        return True

    def _handle_llm_response(self, response: LLMResponse) -> None:
        self._expire_dialogue()
        if (
            response.session_id != self.machine.session_id
            or self.machine.state != VoiceState.PARSING
            or response.request_id != self.active_llm_request_id
        ):
            self._discard_llm_response(response)
            return

        if response.error is not None:
            if not self.machine.fail(
                response.session_id,
                f"llm_{response.error.category}",
            ):
                self._discard_llm_response(response)
                return
            self.active_llm_request_id = None
            self.session_started_at.pop(response.session_id, None)
            self.logger.record(
                "session_error",
                response.session_id,
                error_type=f"llm_{response.error.category}",
                llm_error_type=response.error.category,
                llm_queue_wait_seconds=response.worker_queue_wait_seconds,
                llm_api_call_seconds=response.llm_api_call_seconds,
                stt_to_llm_seconds=time.monotonic() - response.submitted_at,
                total_processing_seconds=time.monotonic()
                - response.session_started_at,
            )
            self._log_transitions()
            if self._debug_enabled():
                print(
                    "[LLM ERROR DEBUG] "
                    + json.dumps(
                        response.error.debug_details(model=self.llm_model),
                        ensure_ascii=False,
                    )
                )
            print(f"[ERROR] LLM {response.error.category}: {response.error}")
            self._reset_audio_context(reason="LLM request failed")
            self._print_idle()
            return

        if response.result is None or self.command_validator is None:
            if self.machine.fail(response.session_id, "llm_invalid_response"):
                self.active_llm_request_id = None
                self.session_started_at.pop(response.session_id, None)
                self.logger.record(
                    "session_error",
                    response.session_id,
                    error_type="llm_invalid_response",
                    llm_error_type="invalid_response",
                )
                self._log_transitions()
                print("[ERROR] LLM 응답 또는 명령 검증기가 없습니다.")
                self._reset_audio_context(reason="invalid LLM response")
                self._print_idle()
            return

        if not self.machine.begin_validation(response.session_id):
            self._discard_llm_response(response)
            return
        self._log_transitions()
        validation_started = time.perf_counter()
        try:
            analysis = response.result.analysis
            pending = self.machine.pending_dialogue
            if (self._mock_motion_active()
                    and analysis.intent not in {Intent.NO_COMMAND, Intent.STOP}
                    and not (analysis.intent == Intent.STOP_POUR
                             and self.stop_operation == OperationState.POURING.value)):
                self._record_llm_completion(response, None, time.perf_counter() - validation_started)
                self.machine.complete_validation(response.session_id)
                self.active_llm_request_id = None
                self.session_started_at.pop(response.session_id, None)
                self._log_transitions()
                self._reset_audio_context(reason="mock task busy")
                print("[MOCK TASK] 현재 동작 수행 중입니다. 정지 명령만 받습니다.")
                return
            if analysis.intent == Intent.NO_COMMAND and not getattr(self, "command_test", False):
                self._record_llm_completion(response, None, time.perf_counter() - validation_started)
                self.active_llm_request_id = None
                if pending is not None:
                    self.machine.wait_for_dialogue(replace(pending, inflight_until=None))
                else:
                    self.machine.complete_validation(response.session_id)
                    self.session_started_at.pop(response.session_id, None)
                    if self.stop_latched or self.machine.wait_for_next_command(time.monotonic()) is None:
                        self.machine.continuous_deadline = None
                self._log_transitions()
                self._reset_audio_context(reason="non-command speech")
                print("[LLM] NO_COMMAND")
                self._expire_dialogue()
                return
            if pending is not None and analysis.intent not in {Intent.STOP, Intent.STOP_POUR}:
                command = self._apply_dialogue_reply(pending, analysis, response.result.normalized_text)
                if command is None:
                    return
            else:
                workflow = getattr(self, "mock_workflow", None)
                text = response.result.normalized_text
                recovered = False
                if (
                    getattr(self, "confirm_general_commands", False)
                    and not getattr(self, "command_test", False)
                    and pending is None
                    and (analysis.intent == Intent.UNKNOWN or analysis.ambiguous)
                    and not (analysis.negated or analysis.multiple_intents or analysis.unsupported_parameter)
                ):
                    candidate = uncertain_action_candidate(text)
                    if candidate is not None and analysis.intent in {Intent.UNKNOWN, candidate}:
                        analysis = IntentAnalysis(
                            intent=candidate, people_count=None, target_seats=[],
                            beverage=Beverage.WATER if candidate == Intent.POUR else None,
                            target_ratio=None, pour_mode=None, confirmation=None, ambiguous=False,
                            multiple_intents=False, negated=False, unsupported_parameter=False,
                        )
                        recovered = True
                        print(f"[COMMAND CANDIDATE] {candidate.value}")
                command = self.command_validator.validate(
                    analysis,
                    object_selection=workflow.selection if workflow else None,
                    raw_text=response.result.normalized_text,
                    session_id=response.session_id,
                    source="whisper_llm_candidate" if recovered else "whisper_llm",
                    operation_state=self.stop_operation,
                    stop_latched=self.stop_latched,
                )
                if pending is not None and command.validation_status != ValidationStatus.READY:
                    self._retry_dialogue(pending, "현재 질문에 대한 답을 말씀해 주세요.")
                    return
        except (TypeError, ValueError):
            if self.machine.fail(response.session_id, "command_validation"):
                self.active_llm_request_id = None
                self.session_started_at.pop(response.session_id, None)
                self.logger.record(
                    "session_error",
                    response.session_id,
                    error_type="command_validation",
                    llm_error_type="command_validation",
                )
                self._log_transitions()
                print("[ERROR] LLM 명령 유효성 검사에 실패했습니다.")
                self._reset_audio_context(reason="command validation failed")
                self._print_idle()
            return
        validation_seconds = time.perf_counter() - validation_started

        if getattr(self, "command_test", False):
            self._record_llm_completion(response, command, validation_seconds)
            print("[COMMAND TEST] " + json.dumps(_internal_command_payload(command), ensure_ascii=False))
            self.machine.complete_validation(response.session_id)
            self.active_llm_request_id = None
            self.session_started_at.pop(response.session_id, None)
            self._log_transitions()
            self._reset_audio_context(reason="command test complete")
            self._print_idle()
            return

        if (
            command.validation_status == ValidationStatus.READY
            and command.intent in {Intent.STOP, Intent.STOP_POUR}
        ):
            self._record_llm_completion(
                response,
                command,
                validation_seconds,
            )
            stop_event = StopEvent(
                event_id=command.command_id,
                event_type=(
                    StopEventType.STOP
                    if command.intent == Intent.STOP
                    else StopEventType.STOP_POUR
                ),
                source="stt_exact_stop" if response.source == "local_stop_transcript" else "whisper_llm",
                recognized_text=command.raw_text,
                matched_phrase=command.intent.value,
                recognition_mode="llm",
                audio_sample_index=self.next_sample,
                detected_monotonic_time=time.monotonic(),
                detection_latency_ms=0.0,
                operation_context=self.stop_operation,
                candidate_started_sample=None,
                speech_end_to_event_seconds=None,
                frame_processing_seconds=0.0,
            )
            self._handle_stop_event(stop_event)
            return

        confirmed_tissue_seat = (
            command.intent == Intent.FETCH_TISSUE
            and len(command.target_seats) == 1
            and getattr(self.command_validator, "tissue_requires_seat", False)
        )
        skip_confirmation = confirmed_tissue_seat
        if (getattr(self, "skip_redundant_confirmation", False)
                and command.source != "whisper_llm_candidate"):
            exact_reply = None
            if pending is not None and command.intent in {Intent.SET_TABLE, Intent.POUR}:
                exact_reply = (
                    analysis if response.source == "local_clarification"
                    else exact_clarification(pending, response.raw_text)
                )
            if command.intent == Intent.FETCH_TISSUE and response.source == "local_command":
                skip_confirmation = True
            elif (command.intent == Intent.SET_TABLE and response.source == "local_command"
                    and command.validation_status == ValidationStatus.CLARIFY):
                command = replace(command, clarification_question=MEAL_COUNT_QUESTION)
            elif command.intent == Intent.SET_TABLE and exact_reply is not None:
                skip_confirmation = (
                    exact_reply.people_count is not None and exact_reply.people_count == command.people_count
                    and response.raw_text.strip().rstrip(".") != "투명"
                )
            elif command.intent == Intent.POUR and command.validation_status == ValidationStatus.CONFIRM_REQUIRED:
                explicit = exact_task_request(command.raw_text)
                skip_confirmation = (
                    (exact_reply is not None and exact_reply.target_ratio == command.target_ratio)
                    or (explicit is not None and explicit.target_ratio == command.target_ratio)
                )
                if skip_confirmation:
                    command = replace(
                        command, validation_status=ValidationStatus.READY,
                        requires_confirmation=False, clarification_question=None, missing_fields=(),
                    )
        if getattr(self, "confirm_general_commands", False):
            if (command.validation_status == ValidationStatus.READY and command.confirmation is not True
                    and command.intent != Intent.POUR and not skip_confirmation):
                confirmation_question = command_readback(command, question=True)
                if confirmation_question:
                    command = replace(
                        command, validation_status=ValidationStatus.CONFIRM_REQUIRED,
                        requires_confirmation=True, clarification_question=confirmation_question,
                    )
            elif command.intent == Intent.UNKNOWN and not analysis.unsupported_parameter:
                command = replace(command, rejection_code="UNRECOGNIZED_COMMAND")

        self._record_llm_completion(response, command, validation_seconds)
        print(
            f"[LLM STRUCTURED] "
            f"{json.dumps(response.result.analysis.model_dump(mode='json'), ensure_ascii=False)}"
        )
        print(
            f"[COMMAND VALIDATION] intent={command.intent.value} "
            f"status={command.validation_status.value} "
            f"source={command.source} id={command.command_id}"
        )
        if command.missing_fields:
            print(f"[COMMAND] missing_fields={list(command.missing_fields)}")
        if command.requires_confirmation:
            print("[COMMAND] confirmation_required=true")
        if command.clarification_question:
            print(f"[QUESTION] {command.clarification_question}")
        if command.rejection_reason:
            print(f"[REJECTED] {command.rejection_reason}")
        if command.safety_block_reason:
            print(f"[SAFETY BLOCK] {command.safety_block_reason}")
        self.active_llm_request_id = None
        question = question_for(command)
        if question is not None:
            self.machine.wait_for_dialogue(PendingDialogue(
                command, question, time.monotonic() + self.machine.dialogue_timeout_seconds,
            ))
            self._log_transitions()
            self._reset_audio_context(reason="waiting for dialogue reply")
            self._emit_notice(question, command, command.clarification_question,
                              wait_seconds=self.machine.dialogue_timeout_seconds)
            return

        self.machine.complete_validation(response.session_id)
        self._log_transitions()
        if command.validation_status == ValidationStatus.READY:
            workflow = getattr(self, "mock_workflow", None)
            if command.intent == Intent.CANCEL and workflow is not None and workflow.finish("CANCELLED"):
                self.stop_operation = OperationState.IDLE.value
                self._emit_notice(Notice.COMMAND_CANCELLED, command)
                self.session_started_at.pop(response.session_id, None)
                self.machine.continuous_deadline = None
                self._reset_audio_context(reason="mock task cancelled")
                return
            if workflow is None:
                self._emit_notice(Notice.COMMAND_READY, command)
                print(f"[VIRTUAL COMMAND] {json.dumps(_internal_command_payload(command), ensure_ascii=False)}")
            else:
                cue = self._emit_notice(Notice.COMMAND_READY, command)
                if cue is not None:
                    self._pending_mock_start = (cue, command)
                else:
                    print("[MOCK TASK] 시작 안내를 재생할 수 없어 명령을 취소했습니다.")
        else:
            self._emit_notice(
                Notice.COMMAND_REJECTED, command,
                command.safety_block_reason or command.rejection_reason or command.clarification_question,
            )
        self.session_started_at.pop(response.session_id, None)
        self._reset_audio_context(reason="LLM validation complete")
        if (command.validation_status == ValidationStatus.READY and command.intent != Intent.CANCEL
                and not self.stop_latched and self.stop_detector_error is None):
            now = time.monotonic()
            if getattr(self, "_continuous_retry_session", None) == response.session_id:
                self.machine.start_command_window(now)
            after_tts = getattr(self, "tts", None) is not None and self._tts_audio_blocked
            if self.machine.wait_for_next_command(now, renew=True, after_tts=after_tts) is not None:
                self._log_transitions()
                if not after_tts:
                    print(f"[VOICE INPUT] 추가 명령 가능 budget_seconds="
                          f"{self.machine.continuous_command_seconds:.3f}")
                return
        self.machine.continuous_deadline = None
        self._print_idle()

    def _process_wake_frame(
        self, frame: np.ndarray, frame_end: int, *, speech_ended: bool = False,
        wake_segment: SpeechSegment | None = None,
    ) -> WakeDebugResult:
        detection = self.wake.process_frame_debug(
            frame,
            detection_mode=self.kws_detection_mode,
            stability_ms=self.kws_stability_ms,
            match_mode=self.kws_match_mode,
            observation_sample=frame_end,
        )
        if speech_ended and getattr(self, "korean_wake", False) and detection.result_type != "result":
            final = self.wake.finalize_debug(
                detection_mode="final", match_mode=self.kws_match_mode, observation_sample=frame_end,
            )
            if final.normalized_text:
                if detection.new_detection:
                    final = replace(final, new_detection=True,
                                    candidate_observed_sample=detection.candidate_observed_sample)
                detection = final
        recover = getattr(self.wake, "recover_jarvis", None)
        if (getattr(self, "korean_wake", False) and wake_segment is not None and wake_segment.valid
                and recover is not None and not detection.matched):
            start = max(wake_segment.start_sample, self.buffer.oldest_sample or 0)
            end = min(wake_segment.end_sample, frame_end)
            if start < end:
                recovered = recover(self.buffer.get_samples(start, end), start)
                if recovered is not None:
                    detection = recovered
        self._debug_wake_result(detection, frame_end)
        return detection

    def _acknowledge_korean_wake(self, result: WakeDebugResult, endpoint: VADUpdate) -> bool:
        if (getattr(self, "tts", None) is None or not self.capture_wake_detected
                or result.result_type not in {"result", "final"}
                or result.normalized_text != result.wake_phrase
                or not 0 < endpoint.speech_duration_seconds <= 0.95):
            return False
        session_id = self.machine.session_id
        if session_id is None or not self.machine.begin_transcription(session_id):
            return False
        self.machine.complete_transcription(session_id, result.wake_phrase, wake_detected=True)
        self._log_transitions()
        print("[WAITING_COMMAND] 네, 말씀하세요.")
        self._reset_audio_context(reason="local Korean wake")
        self._speak(Speech("wake"), "WAKE", session_id, wait_seconds=self.machine.follow_up_timeout_seconds)
        return True

    def _handle_stopped_frame(self, frame: np.ndarray, sample_index: int) -> None:
        if sample_index < self.vad.sample_cursor:
            return
        if sample_index > self.vad.sample_cursor:
            self.vad.reset(sample_cursor=sample_index)
            self.wake.reset()
            self._voice_release_pending = False

        vad_updates = self.vad.process_frame(frame)
        speech_ended = any(update.speech_ended is not None for update in vad_updates)
        speech_active = self.vad.active_start_sample is not None
        if not self._voice_release_pending:
            detection = self._process_wake_frame(frame, sample_index + frame.shape[0], speech_ended=speech_ended)
            if detection.new_detection:
                self._voice_release_pending = speech_active or speech_ended
                if self._voice_release_pending:
                    print("[STOP CONTROL] Voice release requested; waiting for speech end.")
                else:
                    self.wake.reset()

        # Keep discarding the entire release utterance, including any trailing command.
        if self._voice_release_pending and speech_ended and not speech_active:
            self._voice_release_pending = False
            if not self.audio.overflowed.is_set() and not self._release_mock_stop(source="voice"):
                self.wake.reset()

    def _handle_audio_frame(self, frame: np.ndarray, sample_index: int) -> None:
        self._audio_sample_cursor = max(
            self._audio_sample_cursor, sample_index + frame.shape[0]
        )
        if self._process_stop_frame(frame, sample_index):
            return
        if self._mock_motion_active():
            return
        router = getattr(self, "tts", None)
        if router is not None:
            if router.blocked(time.monotonic()):
                self._tts_audio_blocked = True
                return
            if self._tts_audio_blocked:
                self._tts_audio_blocked = False
                self._tts_skip_before = max(
                    self._audio_sample_cursor, getattr(self.audio, "input_sample_cursor", 0),
                )
            if sample_index < self._tts_skip_before:
                return
            if self._tts_skip_before:
                # All queued audio at the end of the tail has already been
                # excluded. Keep the first clean frame for ordinary capture.
                # Preserve the existing extra frame discard for voice release.
                resume_sample = sample_index + (frame.shape[0] if self.stop_latched else 0)
                if self._debug_enabled():
                    print(f"[TTS GUARD] cleared monotonic={time.monotonic():.6f} "
                          f"queued_audio_cutoff={self._tts_skip_before} "
                          f"resume_sample={resume_sample}")
                self._tts_skip_before = 0
                self._reset_audio_context(reason="TTS input guard cleared (playback outcome logged separately)",
                                          sample_cursor=resume_sample, align_to_latest=self.stop_latched)
                reply = getattr(self, "_tts_reply_arm", None)
                self._tts_reply_arm = None
                if reply is not None and reply[:2] == (self.machine.session_id, self.machine.state):
                    now = time.monotonic()
                    self._arm_tts_reply(now, reply[2])
                    print(f"[VOICE INPUT] 답변 가능 state={self.machine.state.value} "
                          f"sample={resume_sample} monotonic={now:.6f} "
                          f"budget_seconds={reply[2]:.3f}")
                elif (self.machine.state == VoiceState.WAITING_COMMAND
                      and self.machine.waiting_deadline is None
                      and self.machine.continuous_deadline is not None):
                    duration = self.machine.continuous_command_seconds
                    self._arm_tts_reply(time.monotonic(), duration)
                    print(f"[VOICE INPUT] 추가 명령 가능 budget_seconds={duration:.3f} sample={resume_sample}")
                elif not self.stop_latched and self.machine.state in {VoiceState.IDLE, VoiceState.WAITING_COMMAND}:
                    print(f"[VOICE INPUT] 입력 가능 state={self.machine.state.value} sample={resume_sample}")
                if self.stop_latched:
                    return
        if self._expire_follow_up():
            return
        if getattr(self, "_stop_only_test", False):
            if self.mock_test == "latched" and self.stop_latched:
                if self.vad.sample_cursor != sample_index:
                    self.vad.reset(sample_cursor=sample_index)
                for update in self.vad.process_frame(frame):
                    if update.speech_started_sample is not None:
                        print(f"[MOCK TEST BLOCKED INPUT] sample={update.speech_started_sample}")
            return
        if self.stop_latched:
            if self.stop_operation == OperationState.STOPPED.value:
                self._handle_stopped_frame(frame, sample_index)
            return
        if self.machine.state != VoiceState.TRANSCRIBING:
            self._handle_frame(frame)

    def _handle_frame(self, frame: np.ndarray) -> None:
        frame_start = self.next_sample
        frame_end = frame_start + frame.shape[0]
        self.next_sample = frame_end
        self.buffer.append(frame, frame_start)
        vad_updates = self.vad.process_frame(frame)

        was_idle = self.machine.state == VoiceState.IDLE
        command_test = getattr(self, "command_test", False)
        idle_commands = getattr(self, "idle_commands", False)
        wake_result = None
        wake_endpoint = next((update for update in vad_updates if update.speech_ended is not None), None)
        if was_idle and not command_test:
            detection = self._process_wake_frame(
                frame, frame_end, speech_ended=wake_endpoint is not None,
                wake_segment=wake_endpoint.speech_ended if wake_endpoint is not None else None,
            )
            wake_result = detection
            if detection.new_detection:
                print(f"[KWS] {detection.wake_phrase} detected")
                candidate_sample = (
                    detection.candidate_observed_sample
                    if detection.candidate_observed_sample is not None
                    else frame_end
                )
                capture_start = max(
                    0,
                    candidate_sample - self.kws_pre_roll_samples,
                )
                speech_start = self.vad.active_start_sample
                if speech_start is not None:
                    capture_start = max(
                        capture_start,
                        max(0, speech_start - self.vad.padding_samples),
                    )
                else:
                    ended = next(
                        (
                            update.speech_ended
                            for update in reversed(vad_updates)
                            if update.speech_ended is not None
                        ),
                        None,
                    )
                    if ended is not None:
                        if capture_start >= ended.end_sample:
                            capture_start = ended.start_sample
                        else:
                            capture_start = max(capture_start, ended.start_sample)
                self._start_capture(
                    capture_start,
                    frame_end,
                    wake_detected=True,
                    candidate_observed_sample=candidate_sample,
                )
        if (
            self.machine.state in {VoiceState.WAITING_COMMAND, *DIALOGUE_WAIT_STATES}
            or (self.machine.state == VoiceState.IDLE and (idle_commands or command_test))
        ):
            started = next(
                (
                    update.speech_started_sample
                    for update in vad_updates
                    if update.speech_started_sample is not None
                ),
                None,
            )
            if started is not None:
                self._start_capture(
                    max(0, started - self.vad.padding_samples),
                    frame_end,
                    wake_detected=False,
                )

        watching_idle_capture = (
            idle_commands and not command_test and not was_idle
            and self.machine.state == VoiceState.CAPTURING
            and self.machine.pending_dialogue is None and self.machine.waiting_deadline is None
        )
        watching_first_reply = (
            self.machine.state in {VoiceState.WAITING_COMMAND, VoiceState.CAPTURING}
            and self.machine.waiting_deadline is not None
        )
        korean_initial_capture = (
            getattr(self, "korean_wake", False) and not was_idle
            and self.machine.state == VoiceState.CAPTURING
            and self.machine.pending_dialogue is None and self.machine.waiting_deadline is None
        )
        if ((watching_idle_capture or watching_first_reply) and not self.capture_wake_detected) or korean_initial_capture:
            detection = self._process_wake_frame(
                frame, frame_end, speech_ended=korean_initial_capture and wake_endpoint is not None,
                wake_segment=wake_endpoint.speech_ended if korean_initial_capture and wake_endpoint else None,
            )
            if korean_initial_capture:
                wake_result = detection
            if detection.new_detection:
                if self.machine.state == VoiceState.CAPTURING:
                    self.capture_wake_detected = True
                    if watching_idle_capture:
                        self.machine.start_command_window(time.monotonic())
                    if detection.candidate_observed_sample is not None:
                        self._capture_wake_observation = (detection.candidate_observed_sample, frame_end)
                else:
                    self.wake.reset()

        for update in vad_updates:
            self.last_vad_state = update.state
            self.last_vad_reason = update.decision_reason
            if self._debug_enabled():
                self.interval_vad_stats.add(update)
                if self.machine.state == VoiceState.CAPTURING:
                    self.session_vad_stats.add(update)
                if update.speech_started_sample is not None:
                    probability = (
                        "n/a"
                        if update.probability is None
                        else f"{update.probability:.3f}"
                    )
                    print(
                        f"[VAD] Speech started at sample "
                        f"{update.speech_started_sample} "
                        f"probability={probability}"
                    )
                if update.speech_ended is not None:
                    print(
                        f"[VAD] Speech ended at sample "
                        f"{update.speech_ended.end_sample}; "
                        f"reason={update.decision_reason}"
                    )

        if (getattr(self, "korean_wake", False) and wake_result is not None and wake_endpoint is not None
                and self._acknowledge_korean_wake(wake_result, wake_endpoint)):
            return

        if self.machine.state == VoiceState.CAPTURING:
            self._append_capture_frame(frame, frame_start, frame_end)
            for update in vad_updates:
                if update.speech_ended is not None:
                    self._submit_transcription(
                        update.speech_ended,
                        end_reason=update.decision_reason,
                        speech_ended_at=time.monotonic(),
                        voiced_duration_seconds=update.speech_duration_seconds,
                    )
                    break
            if (
                self.machine.state == VoiceState.CAPTURING
                and self.vad.active_start_sample is not None
                and frame_end - self.vad.active_start_sample
                > self.vad.maximum_speech_samples
            ):
                session_id = self.machine.session_id
                if session_id is not None:
                    self.machine.fail(session_id, "speech_too_long")
                    self.logger.record(
                        "session_error",
                        session_id,
                        error_type="speech_too_long",
                    )
                    self._log_transitions()
                    maximum_seconds = self.vad.maximum_speech_samples / self.sample_rate
                    print(f"[ERROR] 최대 발화 길이 {maximum_seconds:g}초를 초과했습니다.")
                    self.session_started_at.pop(session_id, None)
                    self._reset_audio_context()

    def _handle_response(self, response: _STTResponse) -> None:
        self._expire_dialogue()
        llm_worker = getattr(self, "llm_worker", None)
        if (
            response.session_id != self.machine.session_id
            or self.machine.state != VoiceState.TRANSCRIBING
            or response.request_id != getattr(self, "_active_dialogue_stt_id", None)
        ):
            if self._debug_enabled():
                print(
                    f"[STT] Ignored stale response for session "
                    f"{response.session_id}"
                )
            return
        self._active_dialogue_stt_id = None
        if self.stop_detector is None:
            self.audio.clear_frames()
            self.audio.clear_overflow()
        handled_at = time.monotonic()
        if self._debug_enabled():
            print(f"[VOICE STAGE] stage=stt_complete session={response.session_id} "
                  f"monotonic={response.completed_at:.6f} received={handled_at:.6f}")
            speech_end_latency = (
                "n/a"
                if response.speech_ended_at is None
                else f"{handled_at - response.speech_ended_at:.3f}s"
            )
            print(
                f"[PERF] worker_queue_wait="
                f"{response.worker_queue_wait_seconds:.3f}s "
                f"stt_api_call={response.stt_api_call_seconds:.3f}s "
                f"speech_end_to_result={speech_end_latency} "
                f"total_session={handled_at - response.session_started_at:.3f}s"
            )
        if response.error is not None:
            if not self.machine.fail(response.session_id, response.error.category):
                return
            self.logger.record(
                "session_error",
                response.session_id,
                error_type=response.error.category,
                worker_queue_wait_seconds=response.worker_queue_wait_seconds,
                stt_api_call_seconds=response.stt_api_call_seconds,
                total_processing_seconds=response.completed_at - response.session_started_at,
            )
            self._log_transitions()
            print(f"[ERROR] {response.error.category}: {response.error}")
            self.session_started_at.pop(response.session_id, None)
            self._reset_audio_context()
            self._print_idle()
            return

        assert response.result is not None
        decision = self.machine.complete_transcription(
            response.session_id,
            response.result.text,
            wake_detected=response.wake_detected,
            parse_command=llm_worker is not None,
            wake_timing=response.wake_timing,
            allow_wakeless_command=getattr(self, "idle_commands", False),
        )
        if self._debug_enabled() or getattr(self, "command_test", False):
            print(f"[STT RAW] {response.result.text}")
        if self._debug_enabled() and not getattr(self, "command_test", False):
            wake_in_transcription = (
                self.machine.has_leading_wake(response.result.text)
            )
            print(
                f"[STT WAKE CHECK] KWS event={response.wake_detected}; "
                f"Whisper leading wake phrase="
                f"{'present' if wake_in_transcription else 'absent'} "
                "(diagnostic only)"
            )
            if response.wake_detected:
                print(
                    f"[STT WAKE STRIP] applied="
                    f"{decision.wake_phrase_removed is not None} "
                    f"spelling={decision.wake_phrase_removed!r}"
                )
            else:
                print("[STT WAKE STRIP] skipped: KWS event=False")
        if decision.wake_recovery is not None:
            timing = response.wake_timing
            print(f"[STT WAKE RECOVERY] decision={decision.wake_recovery} timing={timing} "
                  f"voiced_tail_ms={timing.post_confirmation_ms if timing else None}")
        self.logger.record(
            "stt_complete",
            response.session_id,
            worker_queue_wait_seconds=response.worker_queue_wait_seconds,
            stt_api_call_seconds=response.stt_api_call_seconds,
            total_processing_seconds=response.completed_at - response.session_started_at,
        )
        self._log_transitions()
        if decision.status == TranscriptionStatus.STALE:
            return
        pending_llm = False
        if decision.status == TranscriptionStatus.EMPTY:
            self.logger.record(
                "session_error",
                response.session_id,
                error_type="empty_result",
            )
            print("[ERROR] 빈 STT 결과로 세션을 초기화했습니다.")
            self.session_started_at.pop(response.session_id, None)
        elif decision.status == TranscriptionStatus.WAITING_COMMAND:
            if decision.wake_recovery in {"repeat_wake", "unverified_repeat"}:
                if self._expire_follow_up():
                    return
                if decision.wake_recovery == "repeat_wake":
                    print("[WAITING_COMMAND] 네, 말씀하세요. 기존 제한 시간을 유지합니다.")
                    self._speak_within_follow_up("wake", "WAKE_REPEAT", response.session_id)
                else:
                    print("[WAITING_COMMAND] 호출어 근거가 부족해 명령으로 보내지 않았습니다.")
                    self._speak_within_follow_up("retry", "WAKE_UNVERIFIED", response.session_id)
            else:
                retry = decision.wake_recovery == "repeat_command"
                if retry:
                    self.machine.continuous_deadline = None
                    self._continuous_retry_session = response.session_id if response.wake_detected else None
                elif self.machine.waiting_started_at is not None:
                    self.machine.start_command_window(self.machine.waiting_started_at)
                print("[WAITING_COMMAND] 다시 말씀해 주세요." if retry else "[WAITING_COMMAND] 네, 말씀하세요.")
                self._speak(Speech("retry" if retry else "wake"), "WAKE_RETRY" if retry else "WAKE",
                            response.session_id, wait_seconds=self.machine.follow_up_timeout_seconds)
            if self._debug_enabled():
                print(
                    f"[WAITING_COMMAND] started_monotonic="
                    f"{self.machine.waiting_started_at} "
                    f"timeout={self.machine.follow_up_timeout_seconds:.3f}s"
                )
        elif decision.command_text is not None:
            if llm_worker is not None:
                pending_llm = self._submit_llm_request(
                    response.session_id,
                    decision.command_text,
                    response,
                )
                if not pending_llm:
                    self.session_started_at.pop(response.session_id, None)
            else:
                print(f"[RESULT] {decision.command_text}")
                self.logger.record(
                    "session_complete",
                    response.session_id,
                    command_text=decision.command_text,
                )
                print(f"[PERF] STT latency: {response.stt_api_call_seconds:.3f}s")
                if self._debug_enabled():
                    now = time.monotonic()
                    speech_end_latency = (
                        "n/a"
                        if response.speech_ended_at is None
                        else f"{now - response.speech_ended_at:.3f}s"
                    )
                    print(
                        f"[PERF DEBUG] speech_end_to_command={speech_end_latency} "
                        f"total_session={now - response.session_started_at:.3f}s"
                    )
                self.session_started_at.pop(response.session_id, None)
        self._reset_audio_context()
        if (
            decision.status != TranscriptionStatus.WAITING_COMMAND
            and not pending_llm
        ):
            self._print_idle()

    def _speak_within_follow_up(self, asset: str, notice: str, session_id: str) -> None:
        router = getattr(self, "tts", None)
        deadline = self.machine.waiting_deadline
        if router is None or deadline is None:
            return
        try:
            with wave.open(str(getattr(router.player, "asset_dir", ASSET_DIR) / f"{asset}.wav"), "rb") as wav:
                rate = wav.getframerate()
                duration = reply_pcm_frames(asset, wav.readframes(wav.getnframes()), rate) / rate
        except (OSError, wave.Error, EOFError):
            return
        if time.monotonic() + duration + router.tail >= deadline:
            print(f"[TTS] Skipping {notice}: insufficient remaining reply time.")
            return
        self._speak(Speech(asset), notice, session_id)

    def _expire_follow_up(self, now: float | None = None) -> bool:
        session_id = self.machine.session_id
        if not self.machine.expire_follow_up(now):
            return False

        router = getattr(self, "tts", None)
        if router is not None and router.cue is not None and router.cue.notice in {
            "WAKE_REPEAT", "WAKE_UNVERIFIED",
        }:
            self._cancel_tts("first-command timeout during repeated wake")
        wait_seconds = self.machine.last_follow_up_wait_seconds or 0.0
        if session_id is not None:
            self.session_started_at.pop(session_id, None)
        self._log_transitions()
        self.logger.record(
            "follow_up_timeout",
            session_id,
            follow_up_wait_seconds=wait_seconds,
            error_type="follow_up_timeout",
        )
        print(
            f"[WAITING_COMMAND] timeout=true elapsed={wait_seconds:.3f}s "
            "reason=no follow-up speech"
        )
        self._reset_audio_context(reason="follow-up timeout")
        self._print_idle()
        return True

    def _init_short_reply_test(self) -> None:
        session = self.machine.begin_capture()
        self.machine.begin_transcription(session)
        self.machine.complete_transcription(session, "식탁 정리해 줘", parse_command=True)
        self.machine.begin_validation(session)
        analysis = IntentAnalysis(
            intent=Intent.CLEAR_TABLE, people_count=None, target_seats=[], beverage=None,
            target_ratio=None, pour_mode=None, confirmation=None, ambiguous=False,
            multiple_intents=False, negated=False, unsupported_parameter=False,
        )
        command = _make_command_validator(self.config).validate(
            analysis, raw_text="식탁 정리해 줘", session_id=session, source="mock_test_injected",
            operation_state=self.stop_operation, stop_latched=self.stop_latched,
        )
        self.machine.wait_for_dialogue(PendingDialogue(command, Notice.CONFIRM_MEAL_COMPLETE, None))
        self._log_transitions()
        print("[MOCK TEST] approval provenance=injected; diagnostic input cannot execute tasks")
        self._emit_notice(Notice.CONFIRM_MEAL_COMPLETE, command, command.clarification_question,
                          wait_seconds=self.machine.dialogue_timeout_seconds)

    def run(self) -> None:
        print(f"[SYSTEM] Audio device: {self.device_name}")
        print(f"[SYSTEM] Sample rate: {self.sample_rate} Hz")
        print("[SYSTEM] Silero VAD initialized")
        if not self.command_test:
            print(
                "[SYSTEM] Vosk initialized "
                f"(model={self.wake_settings['model_path']})"
            )
            print(f"[SYSTEM] 호출어: {self.wake_settings['phrase']}")
        if self.tts is not None:
            print(f"[TTS GUARD] tail_ms={self.tts.tail * 1000:g}")
            print("[TTS] 안내 활성화. 모든 작업 및 정지 해제 안내는 모의 음성 대화용입니다.")
            print(f"[TTS DEVICE] {self._tts_device_label} channels=1 format=int16")
        if self.llm_worker is not None:
            print(
                f"[SYSTEM] LLM intent analysis enabled "
                f"(model={self.llm_model}, timeout={self.llm_timeout:.1f}s)"
            )
        if self.stop_detector is not None:
            print(
                "[SYSTEM] Local stop detector configured "
                f"(model={self.stop_model_language}:{self.stop_model_path})"
            )
            print(
                f"[MOCK STATE] {self.stop_operation} "
                "(test-only; no robot command sent)"
            )
            print(f"[STOP DETECTOR] Grammar: {self.stop_detector.grammar_status}")
            print(
                "[STOP DETECTOR] supported: "
                + ", ".join(self.stop_detector.supported_phrases)
            )
            print(
                "[STOP DETECTOR] unsupported: "
                + (", ".join(self.stop_detector.unsupported_phrases) or "<none>")
            )
        if self._debug_enabled() and not self.command_test:
            wake_settings = self.wake_settings
            print(
                f"[DEBUG] KWS phrase={wake_settings['phrase']!r} "
                f"grammar={wake_settings['grammar_with_unk']!r} "
                f"mode={self.kws_detection_mode} "
                f"stability={self.kws_stability_ms}ms "
                f"match={self.kws_match_mode} "
                f"pre_roll={self.kws_pre_roll_samples / self.sample_rate:.3f}s"
            )
            print(
                f"[KWS] active state=IDLE sample_index={self.next_sample}; "
                f"[STT PROMPT] enabled={self.prompt_enabled}"
            )
            if self.stop_detector is not None:
                print(
                    f"[STOP DEBUG] mode={self.stop_detection_mode} "
                    f"stability={self.stop_stability_ms}ms "
                    f"repeat={self.stop_repeat_count} "
                    f"repeat_window={self.stop_repeat_window_seconds:.3f}s "
                    f"vad={self.stop_vad_enabled} "
                    f"pre_roll="
                    f"{self.stop_audio_pipeline.pre_roll_samples / self.sample_rate:.3f}s "
                    f"partial_word_timing={self.stop_detector.word_timing_supported} "
                    f"state={self.stop_operation} "
                    "candidate_to_event excludes speech-end latency"
                )
        stop_commands = (
            _start_stop_control_listener()
            if not self.command_test and (self.stop_detector is not None or self.llm_enabled)
            else None
        )
        if self.mock_workflow is not None:
            print("[MOCK TASK] Test-only. Type 'progress', 'complete' or 'fail' for simulated status.")
            print(f"[MOCK TASK] Performance log: {self.logger.path}")
        elif stop_commands is not None and self.tts is not None:
            print("[TTS] Type 'announce cup_missing', 'announce clear_done', or 'announce clear_failed'.")
        capture = None
        try:
            capture_dir = self.capture_wav_dir
            if capture_dir is not None:
                capture = StopWavCapture(capture_dir, include_vosk=self.stop_detector is not None,
                                         stop_name="stop")
                if self.stop_detector is not None:
                    self.stop_detector.pcm_observer = capture.record_vosk
                if self.tts is not None:
                    references = capture_dir / "tts_reference"
                    references.mkdir(mode=0o700)
                    self.tts.player.reference_dir = references
                self.audio.pcm_observer = capture.record_mic
                print(f"[MIC WAV] capturing opt-in diagnostics to {capture.paths['mic']}")
            if self._korean_stop is not None:
                try:
                    self._korean_stop.start()
                    print(f"[KO STOP] local base CPU INT8 loaded; VAD endpoint {STOP_ENDPOINT_MS}ms")
                except (OSError, RuntimeError) as exc:
                    raise StopDetectorError(f"experimental Korean STOP initialization failed: {exc}") from exc
            self.audio.start()
            if getattr(self, "tts", None) is not None:
                print(f"[MIC STREAM] device={self.audio.device_index} name={self.device_name!r} "
                      f"rate_hz={self.audio.stream_sample_rate} "
                      f"latency_s={getattr(self.audio, 'stream_latency', None)}")
            if self.mock_test is not None:
                describe(self.mock_test)
                if self.mock_test == "short-reply":
                    self._init_short_reply_test()
                print(f"[MOCK TEST READY] state={self.stop_operation} / 답변 질문은 [VOICE INPUT] 표시 뒤 발화")
            self._print_idle()
            next_debug_report = time.monotonic() + 1.0
            response = llm_response = None
            while True:
                stop_just_latched = self._poll_korean_stop()
                if self._poll_stop_controls(stop_commands, stop_just_latched=stop_just_latched):
                    break
                now = time.monotonic()
                if self._debug_enabled() and now >= next_debug_report:
                    self._report_debug_interval()
                    next_debug_report = now + 1.0

                if self.audio.overflowed.is_set():
                    self._abort_for_overflow()
                    response = llm_response = None
                    continue

                if response is None:
                    response = _take_response(self.worker.responses)
                if response is not None and self._ready_for_voice_response():
                    self._handle_response(response)
                    response = None

                if self.llm_worker is not None:
                    if llm_response is None:
                        llm_response = _take_response(self.llm_worker.responses)
                    if llm_response is not None and self._ready_for_voice_response():
                        self._handle_llm_response(llm_response)
                        llm_response = None

                if self.audio.overflowed.is_set():
                    self._abort_for_overflow()
                    response = llm_response = None
                    continue
                self._poll_tts()
                self._expire_dialogue()
                self._expire_follow_up()

                try:
                    if hasattr(self.audio, "read_frame_with_index"):
                        frame, sample_index = self.audio.read_frame_with_index(
                            timeout=0.1,
                        )
                    else:
                        frame = self.audio.read_frame(timeout=0.1)
                        sample_index = (
                            self.stop_audio_pipeline.sample_cursor
                            if self.stop_audio_pipeline is not None
                            else self._audio_sample_cursor
                        )
                except TimeoutError:
                    continue

                try:
                    self._handle_audio_frame(frame, sample_index)
                except (AudioBufferError, STTError) as exc:
                    session_id = self.machine.session_id
                    if session_id is not None:
                        self.machine.fail(session_id, type(exc).__name__)
                        self._log_transitions()
                    print(f"[ERROR] {exc}")
                    self._reset_audio_context()
        finally:
            self._cancel_tts("shutdown")
            try:
                self.audio.close()
            finally:
                try:
                    if capture is not None:
                        capture.close()
                        if "stop" in capture.paths:
                            print(f"[STOP WAV] {capture.paths['stop']} "
                                  f"stop_writer_dropped_samples={capture.dropped_samples['stop']}")
                        print(f"[MIC WAV] {capture.paths['mic']} "
                              f"writer_dropped_samples={capture.dropped_samples['mic']} "
                              f"input_overflow={self.audio.input_overflow_count}")
                finally:
                    self._close_voice_workers()

    def _close_voice_workers(self) -> None:
        try:
            self.worker.close()
        finally:
            try:
                if self.llm_worker is not None:
                    self.llm_worker.close()
            finally:
                try:
                    if self.tts is not None:
                        self.tts.shutdown()
                finally:
                    pipeline = getattr(self, "_korean_stop", None)
                    if pipeline is not None:
                        pipeline.close()


def _print_validated_command(
    analysis: IntentAnalysis,
    command: InternalCommand,
    *,
    debug: bool,
) -> None:
    print(
        "[LLM STRUCTURED] "
        + json.dumps(analysis.model_dump(mode="json"), ensure_ascii=False)
    )
    print(
        f"[COMMAND VALIDATION] intent={command.intent.value} "
        f"status={command.validation_status.value} "
        f"source={command.source} id={command.command_id}"
    )
    if command.missing_fields:
        print(f"[COMMAND] missing_fields={list(command.missing_fields)}")
    if command.requires_confirmation:
        print("[COMMAND] confirmation_required=true")
    if command.clarification_question:
        print(f"[QUESTION] {command.clarification_question}")
    if command.rejection_reason:
        print(f"[REJECTED] {command.rejection_reason}")
    if command.safety_block_reason:
        print(f"[SAFETY BLOCK] {command.safety_block_reason}")
    if command.validation_status == ValidationStatus.READY:
        payload = _internal_command_payload(command)
        if not debug:
            payload.pop("raw_text", None)
        print(
            "[VIRTUAL COMMAND] "
            + json.dumps(payload, ensure_ascii=False)
        )


def test_llm_text(config: dict[str, Any], debug: bool = False) -> None:
    parser, model, timeout_seconds = _make_intent_parser(config)
    validator = _make_command_validator(config)
    print(
        f"[LLM TEST] model={model} timeout={timeout_seconds:.1f}s; "
        "type exit or quit to finish"
    )
    while True:
        try:
            raw_text = input("명령> ")
        except EOFError:
            break
        if raw_text.strip().casefold() in {"exit", "quit"}:
            break
        if not raw_text.strip():
            continue
        normalized_text = normalize_command_text(raw_text)
        print(f"[USER INPUT] {raw_text}")
        if debug:
            print(f"[LLM INPUT] raw={raw_text!r}")
            print(f"[LLM INPUT] normalized={normalized_text!r}")
        try:
            parsed = parser.parse(raw_text)
            command = validator.validate(
                parsed.analysis,
                raw_text=parsed.normalized_text,
                source="llm_test",
            )
        except (LLMClientError, ValueError) as exc:
            category = exc.category if isinstance(exc, LLMClientError) else "input"
            print(f"[ERROR] LLM {category}: {exc}")
            if debug and isinstance(exc, LLMClientError):
                print(
                    "[LLM ERROR DEBUG] "
                    + json.dumps(
                        exc.debug_details(model=model),
                        ensure_ascii=False,
                    )
                )
            continue
        _print_validated_command(parsed.analysis, command, debug=debug)
        print(f"[PERF] llm_api_call={parsed.api_call_seconds:.3f}s")


def test_command_validator(debug: bool = False) -> None:
    validator = CommandValidator()
    cases = (
        (
            "두 명 식사 준비해 줘",
            {
                "intent": "SET_TABLE",
                "people_count": 2,
            },
        ),
        (
            "식사 준비해 줘",
            {
                "intent": "SET_TABLE",
            },
        ),
        (
            "2번 자리에 물 반만 따라 줘",
            {
                "intent": "POUR",
                "target_seats": [2],
                "beverage": "WATER",
                "target_ratio": 0.5,
                "pour_mode": "TARGET_LEVEL",
            },
        ),
        (
            "콜라 따라 줘",
            {
                "intent": "POUR",
                "unsupported_parameter": True,
            },
        ),
        (
            "물 따르지 마",
            {
                "intent": "POUR",
                "negated": True,
            },
        ),
        (
            "식탁 정리해 줘",
            {
                "intent": "CLEAR_TABLE",
            },
        ),
    )
    defaults: dict[str, Any] = {
        "people_count": None,
        "target_seats": [],
        "beverage": None,
        "target_ratio": None,
        "pour_mode": None,
        "confirmation": None,
        "ambiguous": False,
        "multiple_intents": False,
        "negated": False,
        "unsupported_parameter": False,
    }
    for text, values in cases:
        payload = {**defaults, **values}
        analysis = IntentAnalysis.model_validate_json(
            json.dumps(payload, ensure_ascii=False),
        )
        command = validator.validate(
            analysis,
            raw_text=text,
            source="validator_test",
        )
        print(f"[USER INPUT] {text}")
        _print_validated_command(analysis, command, debug=debug)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ROKEY Phase 1 voice recognition with optional Phase 2 and 3 features"
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_audio_options(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--device-index", type=int)

    def add_prompt_options(subparser: argparse.ArgumentParser) -> None:
        group = subparser.add_mutually_exclusive_group()
        group.add_argument(
            "--prompt",
            dest="prompt_enabled",
            action="store_true",
            help="설정 파일의 Whisper 도메인 prompt 활성화",
        )
        group.add_argument(
            "--no-prompt",
            dest="prompt_enabled",
            action="store_false",
            help="Whisper prompt를 비활성화",
        )
        subparser.set_defaults(prompt_enabled=None)

    subparsers.add_parser("list-devices", help="입력 오디오 장치 목록 출력")
    mic = subparsers.add_parser("mic-test", help="마이크 스트림 상태 확인")
    mic.add_argument("--seconds", type=float, default=2.0)
    add_audio_options(mic)
    mic.add_argument("--input-name", help="입력 장치 이름 또는 이름 일부")
    mic.add_argument("--tts-device", help="24 kHz TTS 출력 장치 형식 검사")
    whisper = subparsers.add_parser("whisper-test", help="명시적으로 녹음한 음성의 STT")
    whisper.add_argument("--seconds", type=float, default=3.0)
    add_audio_options(whisper)
    add_prompt_options(whisper)
    kws = subparsers.add_parser("kws-test", help="Vosk 호출어 단독 테스트")
    add_audio_options(kws)
    kws.add_argument("--debug", action="store_true", help="Vosk 결과와 마이크 음량 진단 출력")
    kws.add_argument(
        "--model",
        choices=("ko", "en"),
        default="en",
        help="KWS 모델 선택 (기본: en)",
    )
    grammar_group = kws.add_mutually_exclusive_group()
    grammar_group.add_argument(
        "--grammar",
        action="store_true",
        help="영어 모델에 'jarvis' Grammar 제한 적용",
    )
    grammar_group.add_argument(
        "--grammar-unk",
        action="store_true",
        help="영어 모델에 'jarvis'와 [unk] Grammar 제한 적용",
    )
    grammar_group.add_argument(
        "--no-grammar", dest="grammar_unk", action="store_false",
        help="Grammar 없이 진단 (영어 기본은 jarvis와 [unk])",
    )
    kws.set_defaults(grammar_unk=None)
    kws.add_argument(
        "--detection-mode",
        choices=("partial", "stable", "final"),
        default="stable",
        help="호출어 확정 방식 (기본: stable)",
    )
    kws.add_argument(
        "--stability-ms",
        type=int,
        default=None,
        help="stable 방식의 유지 시간(ms); 기본값은 설정 파일 값",
    )
    kws.add_argument(
        "--match-mode",
        choices=("contains", "prefix"),
        default="prefix",
        help="호출어 위치 검사 (기본: prefix)",
    )
    vad = subparsers.add_parser("vad-test", help="Silero VAD 단독 테스트")
    vad.add_argument("--debug", action="store_true", help="1초 단위 VAD 입력/추론 진단 출력")
    add_audio_options(vad)
    stop_test = subparsers.add_parser(
        "stop-test",
        help="Vosk 로컬 정지 명령 비교 테스트 (Whisper/API 미사용)",
    )
    add_audio_options(stop_test)
    stop_test.add_argument("--debug", action="store_true", help="정지 후보 및 판정 진단 출력")
    stop_test.add_argument(
        "--profile", choices=("legacy", KO_FINAL_PROFILE), default="legacy",
        help="ko-final: 완료된 한국어 지정 문구만 판정",
    )
    stop_test.add_argument(
        "--capture-wav-dir",
        type=Path,
        help="새 디렉터리에 마이크와 Vosk 입력 WAV 저장 (기본 비활성화)",
    )
    stop_test.add_argument(
        "--model",
        choices=("ko", "en"),
        default="ko",
        help="정지 감지 모델 (기본: 한국어)",
    )
    stop_vad_group = stop_test.add_mutually_exclusive_group()
    stop_vad_group.add_argument(
        "--vad",
        dest="vad_enabled",
        action="store_true",
        help="정지 recognizer 입력을 독립 Silero VAD로 제한",
    )
    stop_vad_group.add_argument(
        "--no-vad",
        dest="vad_enabled",
        action="store_false",
        help="VAD 없이 연속 오디오를 정지 recognizer에 전달",
    )
    stop_test.set_defaults(vad_enabled=None)
    stop_test.add_argument(
        "--repeat",
        type=int,
        choices=(1, 2, 3),
        default=1,
        help="같은 정지 단어를 요구하는 연속 횟수 (기본: 1)",
    )
    stop_test.add_argument(
        "--stability-ms",
        type=int,
        choices=(0, 100, 200, 300),
        default=None,
        help="stable 방식의 후보 유지 시간(ms); 기본값은 설정 파일 값",
    )
    stop_test.add_argument(
        "--operation",
        choices=("idle", "moving", "pouring", "stopped"),
        default=None,
        help="테스트용 작업 상태",
    )
    stop_test.add_argument(
        "--detection-mode",
        choices=("partial", "stable", "final"),
        default=None,
        help="정지 이벤트 확정 방식",
    )
    llm_test = subparsers.add_parser(
        "llm-test",
        help="마이크 없이 한국어 텍스트를 LLM으로 분석",
    )
    llm_test.add_argument("--debug", action="store_true", help="구조화 응답과 검증 진단 출력")
    validator_test = subparsers.add_parser(
        "validator-test",
        help="API 없이 예제 구조화 데이터의 명령 검증",
    )
    validator_test.add_argument("--debug", action="store_true", help="검증 결과 상세 출력")
    run = subparsers.add_parser("run", help="전체 음성 인식 통합 실행")
    add_audio_options(run)
    add_prompt_options(run)
    run.add_argument("--debug", action="store_true", help="통합 파이프라인 진단 출력")
    llm_group = run.add_mutually_exclusive_group()
    llm_group.add_argument(
        "--enable-llm",
        dest="enable_llm",
        action="store_true",
        help="Whisper 결과를 비동기 LLM 명령 분석으로 전달",
    )
    llm_group.add_argument(
        "--disable-llm",
        dest="enable_llm",
        action="store_false",
        help="LLM 명령 분석을 비활성화",
    )
    run.set_defaults(enable_llm=None)
    run.add_argument("--capture-wav-dir", type=Path,
                     help="새 디렉터리에 원본 마이크와 STT 입력 WAV 기록")
    run.add_argument("--enable-tts", action="store_true", help="모의 음성 대화 안내 활성화")
    run.add_argument("--tts-device", help="출력 장치 번호 또는 이름")
    run.add_argument("--tts-assets-dir", type=Path, default=ASSET_DIR, help="로컬 안내 WAV 경로")
    run.add_argument("--tts-input-tail-ms", type=int, help="안내 재생 후 입력 차단 시간(ms) 비교용")
    run.add_argument("--tts-gain-db", type=float, default=0.0, help="안내 음량 감소량(dB, -30부터 0까지)")
    run.add_argument("--tts-text-fallback", action="store_true", help="질문 음성 실패 시 화면 질문으로 계속")

    run.add_argument(
        "--enable-stop-detector",
        action="store_true",
        help="같은 마이크 프레임에 로컬 정지 감지 추가",
    )
    run.add_argument("--experimental-korean-stop", action="store_true",
                     help="모의 실행용 로컬 Whisper 한국어 정지. 별도 .venv-opt3 워커 사용")
    run.add_argument("--input-name", help="입력 장치 이름 또는 이름 일부")
    run.add_argument("--performance-log", type=Path, help="모의 실행 성능 JSONL 경로")
    run.add_argument("--preflight", action="store_true", help="실행 전 2초 동안 마이크·출력 형식 점검")
    run.add_argument("--trace-short-dialogue", action="store_true",
                     help="폐기된 짧은 답변의 진단 메타데이터 기록")
    run.add_argument("--local-clarification", action="store_true",
                     help="인원/좌석 단일 정확 응답을 로컬로 처리")
    run.add_argument("--mock-test", choices=PRESETS, help="독립 가상 시험")
    run.add_argument("--command-test", action="store_true", help="호출어 없이 일반 명령 전사와 분류만 시험")
    run.add_argument("--mock-workflow", action="store_true",
                     help="검증된 후보를 가상 작업으로 실행, complete/fail로 종료")
    run.add_argument(
        "--stop-stability-ms",
        type=int,
        choices=(0, 100, 200, 300),
        default=None,
        help="stop stable 후보 유지 시간(ms)",
    )
    run.add_argument(
        "--stop-operation",
        choices=("idle", "moving", "pouring", "stopped"),
        default=None,
        help="정지 감지용 테스트 작업 상태",
    )
    run.add_argument(
        "--stop-detection-mode",
        choices=("partial", "stable", "final"),
        default=None,
        help="정지 이벤트 확정 방식",
    )
    run.add_argument(
        "--stop-model",
        choices=("ko", "en"),
        default="ko",
        help="정지 감지용 Vosk 모델 (기본: ko)",
    )
    run_stop_vad_group = run.add_mutually_exclusive_group()
    run_stop_vad_group.add_argument(
        "--stop-vad",
        dest="stop_vad_enabled",
        action="store_true",
        help="정지 감지에 독립 Silero VAD 활성화",
    )
    run_stop_vad_group.add_argument(
        "--no-stop-vad",
        dest="stop_vad_enabled",
        action="store_false",
        help="정지 감지에서 Silero VAD 비활성화",
    )
    run.set_defaults(stop_vad_enabled=None)
    run.add_argument(
        "--stop-repeat",
        type=int,
        choices=(1, 2, 3),
        default=1,
        help="정지 반복 단어 횟수 (기본: 1)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "list-devices":
            list_devices()
            return 0
        config = _load_config(args.config)
        if args.command == "mic-test":
            if args.seconds <= 0:
                raise ValueError("--seconds는 0보다 커야 합니다.")
            if args.input_name is not None:
                if args.device_index is not None:
                    raise ValueError("--input-name and --device-index are mutually exclusive")
                config = dict(config, audio=dict(config["audio"], device=None,
                                                 device_name_contains=args.input_name))
            if args.tts_device is None:
                test_microphone(config, args.device_index, args.seconds)
            else:
                test_microphone(config, args.device_index, args.seconds, args.tts_device)
        elif args.command == "whisper-test":
            if args.seconds <= 0:
                raise ValueError("--seconds는 0보다 커야 합니다.")
            test_whisper(
                config,
                args.device_index,
                args.seconds,
                prompt_enabled=args.prompt_enabled,
            )
        elif args.command == "kws-test":
            test_wake_detector(
                config,
                args.device_index,
                args.debug,
                args.model,
                args.grammar,
                args.grammar_unk,
                args.detection_mode,
                args.stability_ms,
                args.match_mode,
            )
        elif args.command == "vad-test":
            test_vad(config, args.device_index, args.debug)
        elif args.command == "stop-test":
            test_stop_detector(
                config,
                args.device_index,
                args.debug,
                stability_ms=args.stability_ms,
                operation=args.operation,
                detection_mode=args.detection_mode,
                model_language=args.model,
                vad_enabled=args.vad_enabled,
                repeat_count=args.repeat,
                capture_wav_dir=args.capture_wav_dir,
                profile=args.profile,
            )
        elif args.command == "llm-test":
            test_llm_text(config, debug=args.debug)
        elif args.command == "validator-test":
            test_command_validator(debug=args.debug)
        elif args.command == "run":
            if args.preflight:
                preflight_config = config
                if args.input_name is not None:
                    if args.device_index is not None:
                        raise ValueError("--input-name and --device-index are mutually exclusive")
                    preflight_config = dict(config, audio=dict(config["audio"], device=None,
                                                               device_name_contains=args.input_name))
                test_microphone(preflight_config, args.device_index, 2.0,
                                (args.tts_device or str(sd.default.device[1])) if args.enable_tts else None)
            VoiceApplication(
                config,
                args.device_index,
                debug=args.debug,
                prompt_enabled=args.prompt_enabled,
                enable_stop_detector=args.enable_stop_detector,
                stop_detection_mode=args.stop_detection_mode,
                stop_stability_ms=args.stop_stability_ms,
                operation=args.stop_operation,
                stop_model_language=args.stop_model,
                stop_vad_enabled=args.stop_vad_enabled,
                stop_repeat_count=args.stop_repeat,
                experimental_korean_stop=args.experimental_korean_stop,
                input_name=args.input_name,
                performance_log=args.performance_log,
                mock_workflow=args.mock_workflow,
                local_clarification=args.local_clarification,
                trace_short_dialogue=args.trace_short_dialogue,
                mock_test=args.mock_test,
                command_test=args.command_test,
                enable_llm=args.enable_llm,
                enable_tts=args.enable_tts,
                tts_device=int(args.tts_device) if (args.tts_device or "").isdecimal() else args.tts_device,
                tts_assets_dir=args.tts_assets_dir,
                tts_text_fallback=args.tts_text_fallback,
                tts_input_tail_ms=args.tts_input_tail_ms,
                tts_gain_db=args.tts_gain_db,
                capture_wav_dir=args.capture_wav_dir,
            ).run()
    except KeyboardInterrupt:
        print("\n[SYSTEM] 종료 요청을 받아 자원을 정리했습니다.")
        return 0
    except (
        AudioDeviceError,
        STTError,
        LLMClientError,
        StopDetectorError,
        VADModelError,
        WakeModelError,
        OSError,
        ValueError,
    ) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
