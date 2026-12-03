"""Bounded background worker for blocking LLM intent requests."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass

from voice_core.intent_parser import IntentParseResult, IntentParser
from voice_core.llm_client import LLMClientError


@dataclass(frozen=True)
class LLMRequest:
    request_id: str
    session_id: str
    raw_text: str
    submitted_at: float
    session_started_at: float
    context: str | None = None


@dataclass(frozen=True)
class LLMResponse:
    request_id: str
    session_id: str
    raw_text: str
    result: IntentParseResult | None
    error: LLMClientError | None
    worker_queue_wait_seconds: float
    llm_api_call_seconds: float
    submitted_at: float
    completed_at: float
    session_started_at: float
    source: str = "openai"


class LLMWorker:
    """Keep API calls off the microphone loop and accept one pending request."""

    def __init__(
        self,
        parser: IntentParser,
        *,
        timeout_seconds: float,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.parser = parser
        self.timeout_seconds = timeout_seconds
        self._requests: queue.Queue[LLMRequest | None] = queue.Queue(maxsize=1)
        self.responses: queue.Queue[LLMResponse] = queue.Queue()
        self._closed = False
        self._close_lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="voice-llm-worker")
        self._thread.start()

    def submit(self, request: LLMRequest) -> None:
        if self._closed:
            raise RuntimeError("LLM worker is closed")
        try:
            self._requests.put_nowait(request)
        except queue.Full as exc:
            raise RuntimeError("LLM worker 요청 큐가 이미 사용 중입니다.") from exc

    def _run(self) -> None:
        while True:
            request = self._requests.get()
            if request is None:
                return
            started_at = time.monotonic()
            api_started_at = time.monotonic()
            try:
                result = (
                    self.parser.parse(request.raw_text, context=request.context)
                    if request.context else self.parser.parse(request.raw_text)
                )
                error = None
            except LLMClientError as exc:
                result = None
                error = exc
            except ValueError:
                result = None
                error = LLMClientError(
                    "invalid_input",
                    "LLM Worker가 비어 있거나 잘못된 텍스트를 받았습니다.",
                )
            except Exception:
                result = None
                error = LLMClientError(
                    "unexpected",
                    "LLM Worker에서 예상하지 못한 오류가 발생했습니다.",
                )

            api_call_seconds = time.monotonic() - api_started_at
            self.responses.put(
                LLMResponse(
                    request_id=request.request_id,
                    session_id=request.session_id,
                    raw_text=request.raw_text,
                    result=result,
                    error=error,
                    worker_queue_wait_seconds=started_at - request.submitted_at,
                    llm_api_call_seconds=api_call_seconds,
                    submitted_at=request.submitted_at,
                    completed_at=time.monotonic(),
                    session_started_at=request.session_started_at,
                )
            )

    def close(self) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        shutdown_timeout = self.timeout_seconds * 2 + 2
        try:
            self._requests.put(None, timeout=shutdown_timeout)
        except queue.Full as exc:
            raise TimeoutError("LLM worker 종료 요청 큐가 제한 시간 동안 가득 찼습니다.") from exc
        self._thread.join(timeout=shutdown_timeout)
        if self._thread.is_alive():
            raise TimeoutError("LLM worker가 제한 시간 안에 종료되지 않았습니다.")
