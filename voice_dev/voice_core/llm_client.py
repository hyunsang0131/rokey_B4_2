"""OpenAI Responses API client using Pydantic Structured Outputs."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    ContentFilterFinishReasonError,
    LengthFinishReasonError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
)
from pydantic import ValidationError

from voice_core.command_schema import IntentAnalysis
from voice_core.meal_vocabulary import lexical_evidence


class LLMClientError(RuntimeError):
    """Safe-to-log LLM error category without credentials or raw response text."""

    def __init__(
        self,
        category: str,
        message: str,
        *,
        diagnostics: LLMErrorDiagnostics | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.diagnostics = diagnostics

    def debug_details(
        self,
        *,
        model: str | None = None,
    ) -> dict[str, int | str | None]:
        details = (
            self.diagnostics.as_dict()
            if self.diagnostics is not None
            else {
                "http_status_code": None,
                "error_type": None,
                "error_code": None,
                "api_message": None,
                "request_id": None,
                "model": _safe_model(model),
                "api_kind": "responses.parse",
            }
        )
        details["category"] = self.category
        if details["model"] is None:
            details["model"] = _safe_model(model)
        return details


@dataclass(frozen=True)
class LLMErrorDiagnostics:
    http_status_code: int | None
    error_type: str | None
    error_code: str | None
    api_message: str | None
    request_id: str | None
    model: str | None
    api_kind: str

    def as_dict(self) -> dict[str, int | str | None]:
        return {
            "http_status_code": self.http_status_code,
            "error_type": self.error_type,
            "error_code": self.error_code,
            "api_message": self.api_message,
            "request_id": self.request_id,
            "model": self.model,
            "api_kind": self.api_kind,
        }


_BEARER_PATTERN = re.compile(r"(?i)\bbearer\s+[^\s,;]+")
_AUTH_HEADER_PATTERN = re.compile(
    r"""(?i)["']?(?:authorization|api[_ -]?key)["']?\s*[:=]\s*"""
    r"""["']?(?:bearer\s+)?[^\s,;"']+["']?"""
)
_OPENAI_KEY_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
_SAFE_LABEL_PATTERN = re.compile(r"^[A-Za-z0-9_.:/-]{1,120}$")


def _safe_model(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    if (
        _OPENAI_KEY_PATTERN.search(normalized)
        or _BEARER_PATTERN.search(normalized)
        or _AUTH_HEADER_PATTERN.search(normalized)
    ):
        return "<redacted>"
    return normalized if _SAFE_LABEL_PATTERN.fullmatch(normalized) else "<redacted>"


def _safe_label(value: object) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    if (
        _OPENAI_KEY_PATTERN.search(normalized)
        or _BEARER_PATTERN.search(normalized)
        or _AUTH_HEADER_PATTERN.search(normalized)
    ):
        return None
    return normalized if _SAFE_LABEL_PATTERN.fullmatch(normalized) else None


def _safe_api_message(value: object, request_text: str) -> str | None:
    if not isinstance(value, str):
        return None
    message = " ".join(value.split())
    request_text = " ".join(request_text.split())
    if len(request_text) >= 4:
        message = message.replace(request_text, "[redacted request text]")
    message = _BEARER_PATTERN.sub("Bearer [redacted]", message)
    message = _AUTH_HEADER_PATTERN.sub("credential=[redacted]", message)
    message = _OPENAI_KEY_PATTERN.sub("[redacted API key]", message)
    return message[:400]


def _provider_error_payload(error: APIStatusError) -> Mapping[str, object]:
    body = getattr(error, "body", None)
    if isinstance(body, Mapping):
        payload = body.get("error")
        if isinstance(payload, Mapping):
            return payload
    return {}


@dataclass(frozen=True)
class LLMParseResult:
    analysis: IntentAnalysis
    api_call_seconds: float


class LLMClient:
    """Run a bounded Structured Outputs request with SDK retries disabled."""

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str,
        timeout_seconds: float,
        system_prompt: str,
        client: OpenAI | None = None,
        transient_retries: int = 1,
    ) -> None:
        if not model.strip():
            raise ValueError("LLM model name cannot be empty")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if transient_retries not in {0, 1}:
            raise ValueError("transient_retries must be 0 or 1")
        if not system_prompt.strip():
            raise ValueError("LLM system prompt cannot be empty")
        if client is None and not api_key:
            raise LLMClientError(
                "missing_api_key",
                "OPENAI_API_KEY 환경변수가 설정되지 않았습니다.",
            )
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.system_prompt = system_prompt
        self.transient_retries = transient_retries
        self.client = (
            client
            if client is not None
            else OpenAI(
                api_key=api_key,
                timeout=timeout_seconds,
                max_retries=0,
            )
        )

    def _diagnostics(
        self,
        error: APIStatusError,
        request_text: str,
    ) -> LLMErrorDiagnostics:
        payload = _provider_error_payload(error)
        response = getattr(error, "response", None)
        request_id = getattr(error, "request_id", None)
        if request_id is None and response is not None:
            headers = getattr(response, "headers", {})
            request_id = (
                headers.get("x-request-id")
                if hasattr(headers, "get")
                else None
            )
        status_code = getattr(error, "status_code", None)
        if not isinstance(status_code, int) or not 100 <= status_code <= 599:
            status_code = None
        return LLMErrorDiagnostics(
            http_status_code=status_code,
            error_type=_safe_label(
                payload.get("type") or getattr(error, "type", None)
            ),
            error_code=_safe_label(
                payload.get("code") or getattr(error, "code", None)
            ),
            api_message=_safe_api_message(payload.get("message"), request_text),
            request_id=_safe_label(request_id),
            model=_safe_model(self.model),
            api_kind="responses.parse",
        )

    def _classify_status_error(
        self,
        error: APIStatusError,
        diagnostics: LLMErrorDiagnostics,
        fallback: str,
    ) -> str:
        code = (diagnostics.error_code or "").casefold()
        error_type = (diagnostics.error_type or "").casefold()
        message = (diagnostics.api_message or "").casefold()
        status = diagnostics.http_status_code
        combined = f"{code} {error_type} {message}"

        if any(
            marker in combined
            for marker in (
                "insufficient_quota",
                "billing_hard_limit",
                "quota_exceeded",
            )
        ):
            return "quota"
        if any(
            marker in combined
            for marker in (
                "model_not_found",
                "model_access",
                "model_not_available",
                "unsupported_model",
                "do not have access to model",
            )
        ) or (status == 404 and "model" in combined):
            return "model_access"
        if isinstance(error, AuthenticationError) or status == 401:
            return "authentication"
        if isinstance(error, PermissionDeniedError) or status == 403:
            return "permission"
        if isinstance(error, RateLimitError) or status == 429:
            return "rate_limit"
        if status is not None and status >= 500:
            return "server"
        return fallback

    def _api_error(
        self,
        fallback_category: str,
        error: APIStatusError,
        request_text: str,
    ) -> LLMClientError:
        diagnostics = self._diagnostics(error, request_text)
        category = self._classify_status_error(
            error,
            diagnostics,
            fallback_category,
        )
        messages = {
            "authentication": "OpenAI API 인증에 실패했습니다.",
            "permission": "OpenAI API 사용 권한이 없습니다.",
            "model_access": "OpenAI 모델에 접근할 수 없습니다.",
            "rate_limit": "OpenAI API 요청 한도에 도달했습니다.",
            "quota": "OpenAI API 결제 또는 사용량 할당량을 확인해 주세요.",
            "server": (
                "LLM API 서버 오류가 발생했습니다"
                + (
                    f" (HTTP {diagnostics.http_status_code})."
                    if diagnostics.http_status_code is not None
                    else "."
                )
            ),
            "api_error": (
                "LLM API 오류가 발생했습니다"
                + (
                    f" (HTTP {diagnostics.http_status_code})."
                    if diagnostics.http_status_code is not None
                    else "."
                )
            ),
        }
        return LLMClientError(
            category,
            messages.get(category, "LLM API 요청이 실패했습니다."),
            diagnostics=diagnostics,
        )

    def _transport_error(self, category: str, message: str) -> LLMClientError:
        return LLMClientError(
            category,
            message,
            diagnostics=LLMErrorDiagnostics(
                http_status_code=None,
                error_type=None,
                error_code=None,
                api_message=None,
                request_id=None,
                model=_safe_model(self.model),
                api_kind="responses.parse",
            ),
        )

    @staticmethod
    def _contains_refusal(response: object) -> bool:
        output = getattr(response, "output", ())
        if not isinstance(output, (tuple, list)):
            return False
        for item in output:
            content_items = getattr(item, "content", ())
            if not isinstance(content_items, (tuple, list)):
                continue
            for content in content_items:
                if getattr(content, "type", None) == "refusal":
                    return True
                if getattr(content, "refusal", None):
                    return True
        return False

    @staticmethod
    def _parse_response(response: object) -> IntentAnalysis:
        if getattr(response, "status", None) == "incomplete":
            details = getattr(response, "incomplete_details", None)
            reason = getattr(details, "reason", None)
            raise LLMClientError(
                "incomplete",
                "LLM 응답이 완료되지 않았습니다."
                + (f" 사유: {reason}" if reason else ""),
            )
        if LLMClient._contains_refusal(response):
            raise LLMClientError("refusal", "LLM이 요청을 거절했습니다.")

        parsed = getattr(response, "output_parsed", None)
        if parsed is None:
            raise LLMClientError(
                "invalid_response",
                "LLM 응답에 구조화된 명령 데이터가 없습니다.",
            )
        try:
            if isinstance(parsed, IntentAnalysis):
                return IntentAnalysis.model_validate(parsed.model_dump(mode="python"))
            return IntentAnalysis.model_validate(parsed)
        except (ValidationError, TypeError, ValueError) as exc:
            raise LLMClientError(
                "invalid_schema",
                "LLM 구조화 응답이 명령 스키마 검증에 실패했습니다.",
            ) from exc

    def analyze(self, text: str, *, context: str | None = None) -> LLMParseResult:
        if not text.strip():
            raise LLMClientError("empty_input", "LLM 분석 입력이 비어 있습니다.")
        instructions = self.system_prompt
        evidence = lexical_evidence(text)
        if evidence:
            instructions += ("\n어휘 후보는 참고용이며 해당 의도로 제한하지 않습니다. "
                             "원문을 보고 실제 요청인지 판단합니다.\n"
                             + json.dumps(evidence, ensure_ascii=False))
        if context:
            instructions += "\n현재 앱 문맥: " + context
        started = time.perf_counter()
        for attempt in range(self.transient_retries + 1):
            try:
                response = self.client.responses.parse(
                    model=self.model,
                    instructions=instructions,
                    input=text,
                    text_format=IntentAnalysis,
                )
                analysis = self._parse_response(response)
                return LLMParseResult(
                    analysis=analysis,
                    api_call_seconds=time.perf_counter() - started,
                )
            except LLMClientError:
                raise
            except LengthFinishReasonError as exc:
                raise LLMClientError(
                    "incomplete",
                    "LLM 구조화 응답이 길이 제한으로 완료되지 않았습니다.",
                ) from exc
            except ContentFilterFinishReasonError as exc:
                raise LLMClientError(
                    "refusal",
                    "LLM 응답이 안전 필터에 의해 완료되지 않았습니다.",
                ) from exc
            except AuthenticationError as exc:
                raise self._api_error("authentication", exc, text) from exc
            except PermissionDeniedError as exc:
                raise self._api_error("permission", exc, text) from exc
            except RateLimitError as exc:
                raise self._api_error("rate_limit", exc, text) from exc
            except APITimeoutError as exc:
                if attempt < self.transient_retries:
                    continue
                raise self._transport_error(
                    "timeout",
                    "LLM API 요청 시간이 초과되었습니다.",
                ) from exc
            except APIConnectionError as exc:
                if attempt < self.transient_retries:
                    continue
                raise self._transport_error(
                    "network",
                    "LLM API 네트워크 연결에 실패했습니다.",
                ) from exc
            except APIStatusError as exc:
                if exc.status_code >= 500 and attempt < self.transient_retries:
                    continue
                raise self._api_error("api_error", exc, text) from exc
            except Exception as exc:
                raise LLMClientError(
                    "unexpected",
                    "LLM API 처리 중 예상하지 못한 오류가 발생했습니다.",
                ) from exc

        raise LLMClientError("unexpected", "LLM API 요청이 완료되지 않았습니다.")
