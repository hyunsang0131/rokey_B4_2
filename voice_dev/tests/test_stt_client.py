import io
import wave
from types import SimpleNamespace

import numpy as np
import httpx
import pytest
from openai import APIConnectionError, AuthenticationError, InternalServerError, RateLimitError

from voice_core.stt_client import STTClient, STTError, encode_pcm_wav


class FakeTranscriptions:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs.copy())
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def make_client(fake_transcriptions, **kwargs):
    fake_openai = SimpleNamespace(
        audio=SimpleNamespace(transcriptions=fake_transcriptions)
    )
    return STTClient(api_key=None, client=fake_openai, **kwargs)


def test_encode_pcm_wav_is_in_memory_mono_16khz():
    stream = encode_pcm_wav(np.array([1, -1], dtype=np.int16))

    assert isinstance(stream, io.BytesIO)
    with wave.open(stream, "rb") as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getframerate() == 16_000
        assert wav_file.getsampwidth() == 2
        assert wav_file.readframes(2) == b"\x01\x00\xff\xff"


def test_transcription_uses_korean_whisper_parameters_and_optional_context():
    transcriptions = FakeTranscriptions([SimpleNamespace(text="  물을 준비해 줘.  ")])
    client = make_client(
        transcriptions,
        context_enabled=True,
        context_prompt="식탁 정리",
    )

    result = client.transcribe(np.zeros(320, dtype=np.int16))

    assert result.text == "물을 준비해 줘."
    assert result.latency_seconds >= 0
    request = transcriptions.calls[0]
    assert request["model"] == "whisper-1"
    assert request["language"] == "ko"
    assert request["temperature"] == 0
    assert request["response_format"] == "json"
    assert request["prompt"] == "식탁 정리"
    assert request["file"].name == "speech.wav"


def test_prompt_disabled_preserves_request_shape_without_prompt():
    transcriptions = FakeTranscriptions([SimpleNamespace(text="완료")])
    client = make_client(transcriptions, context_enabled=False)

    client.transcribe(np.zeros(320, dtype=np.int16))

    request = transcriptions.calls[0]
    assert set(request) == {
        "model",
        "file",
        "language",
        "response_format",
        "temperature",
    }
    assert "prompt" not in request


def test_network_error_is_retried_once_and_authentication_error_is_not():
    network_error = APIConnectionError(request=object())
    retryable = FakeTranscriptions([network_error, SimpleNamespace(text="완료")])
    assert make_client(retryable).transcribe(np.ones(10, dtype=np.int16)).text == "완료"
    assert len(retryable.calls) == 2

    authentication_error = AuthenticationError(
        message="invalid key",
        response=httpx.Response(
            status_code=401,
            request=httpx.Request("POST", "https://api.openai.com/v1/audio/transcriptions"),
        ),
        body={"error": {"message": "invalid key"}},
    )
    non_retryable = FakeTranscriptions([authentication_error])
    with pytest.raises(STTError) as caught:
        make_client(non_retryable).transcribe(np.ones(10, dtype=np.int16))
    assert caught.value.category == "authentication"
    assert len(non_retryable.calls) == 1


def test_empty_transcription_is_a_distinct_error():
    transcriptions = FakeTranscriptions([SimpleNamespace(text=" ")])
    with pytest.raises(STTError) as caught:
        make_client(transcriptions).transcribe(np.ones(10, dtype=np.int16))
    assert caught.value.category == "empty_result"


def test_newer_transcription_model_omits_whisper_only_temperature():
    transcriptions = FakeTranscriptions([SimpleNamespace(text="완료")])
    client = make_client(transcriptions, model="gpt-4o-transcribe")

    client.transcribe(np.ones(10, dtype=np.int16))

    assert "temperature" not in transcriptions.calls[0]


def test_billing_limit_is_distinguished_and_not_retried():
    billing_error = RateLimitError(
        message="quota reached",
        response=httpx.Response(
            status_code=429,
            request=httpx.Request("POST", "https://api.openai.com/v1/audio/transcriptions"),
        ),
        body={"error": {"message": "quota reached", "code": "insufficient_quota"}},
    )
    transcriptions = FakeTranscriptions([billing_error])

    with pytest.raises(STTError) as caught:
        make_client(transcriptions).transcribe(np.ones(10, dtype=np.int16))

    assert caught.value.category == "billing"
    assert len(transcriptions.calls) == 1


def test_server_error_is_retried_once():
    server_error = InternalServerError(
        message="temporary server error",
        response=httpx.Response(
            status_code=500,
            request=httpx.Request("POST", "https://api.openai.com/v1/audio/transcriptions"),
        ),
        body={"error": {"message": "temporary server error"}},
    )
    transcriptions = FakeTranscriptions([server_error, SimpleNamespace(text="완료")])

    assert make_client(transcriptions).transcribe(np.ones(10, dtype=np.int16)).text == "완료"
    assert len(transcriptions.calls) == 2



def test_reply_prompt_is_per_request_and_respects_disabled_context():
    transcriptions = FakeTranscriptions([SimpleNamespace(text="완료")] * 3)
    client = make_client(transcriptions, context_enabled=True, context_prompt="일반 명령")
    pcm = np.zeros(320, dtype=np.int16)
    client.transcribe(pcm, context_prompt="식사 인원")
    client.transcribe(pcm)
    disabled_client = make_client(transcriptions, context_enabled=False)
    disabled_client.transcribe(pcm, context_prompt="식사 인원")
    assert [call.get("prompt") for call in transcriptions.calls] == ["식사 인원", "일반 명령", None]
