from types import SimpleNamespace

import httpx
import pytest
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    PermissionDeniedError,
    RateLimitError,
)

from voice_core.command_schema import Intent, IntentAnalysis
from voice_core.llm_client import LLMClient, LLMClientError


SYSTEM_PROMPT = "Return the strict test schema."


def _analysis():
    return IntentAnalysis(
        intent=Intent.STOP,
        people_count=None,
        target_seats=[],
        beverage=None,
        target_ratio=None,
        pour_mode=None,
        confirmation=None,
        ambiguous=False,
        multiple_intents=False,
        negated=False,
        unsupported_parameter=False,
    )


class FakeResponses:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


class FakeOpenAI:
    def __init__(self, responses):
        self.responses = FakeResponses(responses)


def _client(responses, **kwargs):
    fake = FakeOpenAI(responses)
    return (
        LLMClient(
            api_key=None,
            model="gpt-5-mini",
            timeout_seconds=10,
            system_prompt=SYSTEM_PROMPT,
            client=fake,
            **kwargs,
        ),
        fake,
    )


def test_client_uses_responses_parse_with_pydantic_schema():
    response = SimpleNamespace(
        status="completed",
        output_parsed=_analysis(),
        output=[],
    )
    client, fake = _client([response])

    result = client.analyze("멈춰 줘")

    assert result.analysis.intent == Intent.STOP
    assert result.api_call_seconds >= 0
    call = fake.responses.calls[0]
    assert call["model"] == "gpt-5-mini"
    assert call["instructions"].startswith(SYSTEM_PROMPT + "\n")
    assert '"명령 후보": ["STOP"]' in call["instructions"]
    assert call["input"] == "멈춰 줘"
    assert call["text_format"].__name__ == "IntentAnalysis"


def test_client_retries_a_transient_timeout_once_only():
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    response = SimpleNamespace(
        status="completed",
        output_parsed=_analysis(),
        output=[],
    )
    timeout = APITimeoutError(request=request)
    client, fake = _client([timeout, response])

    result = client.analyze("멈춰")

    assert result.analysis.intent == Intent.STOP
    assert len(fake.responses.calls) == 2


def test_client_surfaces_rate_limit_without_retrying():
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    http_response = httpx.Response(429, request=request)
    limit = RateLimitError("sensitive provider detail", response=http_response, body={})
    client, fake = _client([limit, SimpleNamespace()])

    with pytest.raises(LLMClientError) as error:
        client.analyze("멈춰")

    assert error.value.category == "rate_limit"
    assert "sensitive provider detail" not in str(error.value)
    assert len(fake.responses.calls) == 1
    details = error.value.debug_details()
    assert details["http_status_code"] == 429
    assert details["category"] == "rate_limit"
    assert details["api_kind"] == "responses.parse"


@pytest.mark.parametrize(
    ("error_code", "message", "expected_category"),
    [
        ("model_not_found", "Model is not available", "model_access"),
        ("permission_denied", "Not authorized for this operation", "permission"),
    ],
)
def test_permission_errors_are_classified_with_request_metadata_and_not_retried(
    error_code,
    message,
    expected_category,
):
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    response = httpx.Response(
        403,
        headers={"x-request-id": "req_test_403"},
        request=request,
    )
    denied = PermissionDeniedError(
        message="private exception detail",
        response=response,
        body={
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "code": error_code,
            }
        },
    )
    client, fake = _client([denied, SimpleNamespace()])

    with pytest.raises(LLMClientError) as caught:
        client.analyze("3번 자리에 물 반만 따라 줘")

    details = caught.value.debug_details()
    assert caught.value.category == expected_category
    assert details == {
        "http_status_code": 403,
        "error_type": "invalid_request_error",
        "error_code": error_code,
        "api_message": message,
        "request_id": "req_test_403",
        "model": "gpt-5-mini",
        "api_kind": "responses.parse",
        "category": expected_category,
    }
    assert len(fake.responses.calls) == 1


def test_debug_error_details_redact_credentials_and_user_text():
    request_text = "3번 자리에 물 반만 따라 줘"
    body_message = (
        f"Request {request_text} rejected; Authorization: Bearer "
        "top-secret-token and key=sk-proj-verysecretvalue; "
        '"api_key": "arbitrary-sensitive-key"'
    )
    response = httpx.Response(
        403,
        headers={"x-request-id": "req_redaction_1"},
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
    )
    denied = PermissionDeniedError(
        message="private exception detail containing another secret",
        response=response,
        body={
            "error": {
                "message": body_message,
                "type": "permission_error",
                "code": "access_denied",
            }
        },
    )
    client, _ = _client([denied])

    with pytest.raises(LLMClientError) as caught:
        client.analyze(request_text)

    debug_json = str(caught.value.debug_details())
    assert "[redacted request text]" in debug_json
    assert "[redacted]" in debug_json
    assert request_text not in debug_json
    assert "top-secret-token" not in debug_json
    assert "sk-proj-verysecretvalue" not in debug_json
    assert "arbitrary-sensitive-key" not in debug_json
    assert "private exception detail" not in debug_json
    assert "Authorization" not in debug_json
    unsafe_model_details = LLMClientError(
        "permission",
        "safe message",
    ).debug_details(model="sk-proj-model-field-secret")
    assert unsafe_model_details["model"] == "<redacted>"


def test_authentication_error_includes_status_without_retrying():
    response = httpx.Response(
        401,
        headers={"x-request-id": "req_test_401"},
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
    )
    denied = AuthenticationError(
        message="invalid key",
        response=response,
        body={"error": {"message": "invalid key", "type": "authentication_error"}},
    )
    client, fake = _client([denied, SimpleNamespace()])

    with pytest.raises(LLMClientError) as caught:
        client.analyze("멈춰")

    assert caught.value.category == "authentication"
    assert caught.value.debug_details()["http_status_code"] == 401
    assert len(fake.responses.calls) == 1


def test_quota_error_is_distinguished_from_rate_limit_without_retry():
    response = httpx.Response(
        429,
        headers={"x-request-id": "req_test_quota"},
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
    )
    quota_error = RateLimitError(
        message="sensitive quota detail",
        response=response,
        body={
            "error": {
                "message": "You exceeded your current quota",
                "type": "insufficient_quota",
                "code": "insufficient_quota",
            }
        },
    )
    client, fake = _client([quota_error, SimpleNamespace()])

    with pytest.raises(LLMClientError) as caught:
        client.analyze("명령")

    assert caught.value.category == "quota"
    assert caught.value.debug_details()["error_code"] == "insufficient_quota"
    assert len(fake.responses.calls) == 1


def test_exhausted_network_error_is_reported_as_network_error():
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    network_error = APIConnectionError(request=request)
    client, fake = _client([network_error, network_error])

    with pytest.raises(LLMClientError) as caught:
        client.analyze("명령")

    details = caught.value.debug_details()
    assert caught.value.category == "network"
    assert details["http_status_code"] is None
    assert details["model"] == "gpt-5-mini"
    assert details["api_kind"] == "responses.parse"
    assert len(fake.responses.calls) == 2


@pytest.mark.parametrize(
    ("response", "category"),
    [
        (SimpleNamespace(status="incomplete", output_parsed=None, output=[]), "incomplete"),
        (
            SimpleNamespace(
                status="completed",
                output_parsed=None,
                output=[
                    SimpleNamespace(
                        content=[SimpleNamespace(type="refusal", refusal="private")],
                    )
                ],
            ),
            "refusal",
        ),
        (SimpleNamespace(status="completed", output_parsed=None, output=[]), "invalid_response"),
    ],
)
def test_client_distinguishes_incomplete_refusal_and_unparsed_output(
    response,
    category,
):
    client, _ = _client([response])

    with pytest.raises(LLMClientError) as error:
        client.analyze("요청")

    assert error.value.category == category


def test_missing_api_key_and_empty_input_are_explicit():
    with pytest.raises(LLMClientError, match="OPENAI_API_KEY") as missing_key:
        LLMClient(
            api_key=None,
            model="gpt-5-mini",
            timeout_seconds=10,
            system_prompt=SYSTEM_PROMPT,
        )
    assert missing_key.value.category == "missing_api_key"

    client, _ = _client([])
    with pytest.raises(LLMClientError) as empty:
        client.analyze("  ")
    assert empty.value.category == "empty_input"


def test_client_rejects_nonfinite_and_malformed_structured_payload():
    malformed = SimpleNamespace(
        status="completed",
        output_parsed={"intent": "STOP", "target_ratio": float("nan")},
        output=[],
    )
    client, _ = _client([malformed])

    with pytest.raises(LLMClientError) as error:
        client.analyze("멈춰")

    assert error.value.category == "invalid_schema"
