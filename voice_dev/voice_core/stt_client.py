"""Memory-only WAV encoding and OpenAI audio transcription."""

from __future__ import annotations

import io
import time
import wave
from dataclasses import dataclass

import numpy as np
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    InternalServerError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
)


class STTError(RuntimeError):
    """A safe-to-log transcription error without request credentials."""

    def __init__(self, category: str, message: str) -> None:
        super().__init__(message)
        self.category = category


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    latency_seconds: float


def encode_pcm_wav(pcm: np.ndarray, sample_rate: int = 16_000) -> io.BytesIO:
    """Encode mono int16 samples to an in-memory WAV stream."""
    samples = np.asarray(pcm)
    if samples.dtype != np.int16:
        raise ValueError("PCM audio must use int16 samples")
    if samples.ndim == 2 and samples.shape[1] == 1:
        samples = samples[:, 0]
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("PCM audio must be a non-empty mono signal")

    wav_stream = io.BytesIO()
    with wave.open(wav_stream, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(samples.tobytes())
    wav_stream.seek(0)
    wav_stream.name = "speech.wav"
    return wav_stream


class STTClient:
    """Call the transcription API with one explicit transient-error retry."""

    _SUPPORTED_MODELS = {
        "whisper-1": True,
        "gpt-4o-transcribe": False,
        "gpt-4o-mini-transcribe": False,
    }

    def __init__(
        self,
        api_key: str | None,
        model: str = "whisper-1",
        language: str = "ko",
        timeout_seconds: float = 10.0,
        context_enabled: bool = False,
        context_prompt: str = "",
        client: OpenAI | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if client is None and not api_key:
            raise STTError("missing_api_key", "OPENAI_API_KEY 환경변수가 설정되지 않았습니다.")
        if model not in self._SUPPORTED_MODELS:
            supported = ", ".join(self._SUPPORTED_MODELS)
            raise STTError(
                "unsupported_model",
                f"지원하지 않는 transcription 모델입니다. 지원 모델: {supported}",
            )
        self.model = model
        self.language = language
        self.context_enabled = context_enabled
        self.context_prompt = context_prompt
        self.client = (
            client
            if client is not None
            else OpenAI(
                api_key=api_key,
                timeout=timeout_seconds,
                max_retries=0,
            )
        )

    def transcribe(
        self, pcm: np.ndarray, sample_rate: int = 16_000, *, context_prompt: str | None = None,
    ) -> TranscriptionResult:
        wav_stream = encode_pcm_wav(pcm, sample_rate)
        request = {
            "model": self.model,
            "file": wav_stream,
            "language": self.language,
            "response_format": "json",
        }
        if self._SUPPORTED_MODELS[self.model]:
            request["temperature"] = 0
        prompt = self.context_prompt if context_prompt is None else context_prompt
        if self.context_enabled and prompt:
            request["prompt"] = prompt

        started = time.perf_counter()
        for attempt in range(2):
            wav_stream.seek(0)
            try:
                response = self.client.audio.transcriptions.create(**request)
                text = response.text.strip()
                if not text:
                    raise STTError("empty_result", "음성 인식 결과가 비어 있습니다.")
                return TranscriptionResult(
                    text=text,
                    latency_seconds=time.perf_counter() - started,
                )
            except STTError:
                raise
            except AuthenticationError as exc:
                raise STTError("authentication", "OpenAI API 인증에 실패했습니다.") from exc
            except PermissionDeniedError as exc:
                raise STTError("permission", "OpenAI API 사용 권한이 없습니다.") from exc
            except RateLimitError as exc:
                code = str(getattr(exc, "code", "") or "").casefold()
                body = getattr(exc, "body", None)
                if isinstance(body, dict):
                    error_body = body.get("error")
                    if isinstance(error_body, dict):
                        code = " ".join(
                            (
                                code,
                                str(error_body.get("code", "")),
                                str(error_body.get("type", "")),
                            )
                        ).casefold()
                category = "billing" if code in {
                    "insufficient_quota",
                    "billing_hard_limit_reached",
                } or "insufficient_quota" in code or "billing" in code else "rate_limit"
                message = (
                    "OpenAI API 결제 또는 사용량 한도를 확인해 주세요."
                    if category == "billing"
                    else "OpenAI API 요청 한도에 도달했습니다."
                )
                raise STTError(category, message) from exc
            except APITimeoutError as exc:
                if attempt == 0:
                    continue
                raise STTError("timeout", "OpenAI API 요청 시간이 초과되었습니다.") from exc
            except APIConnectionError as exc:
                if attempt == 0:
                    continue
                raise STTError("network", "OpenAI API 네트워크 연결에 실패했습니다.") from exc
            except (InternalServerError, APIStatusError) as exc:
                if exc.status_code >= 500 and attempt == 0:
                    continue
                category = "server" if exc.status_code >= 500 else "api_error"
                raise STTError(category, f"OpenAI API 오류가 발생했습니다 (HTTP {exc.status_code}).") from exc

        raise STTError("network", "OpenAI API 요청이 실패했습니다.")
