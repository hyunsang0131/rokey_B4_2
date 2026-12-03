import threading
import time
from types import SimpleNamespace

import pytest

from voice_core.command_schema import Intent, IntentAnalysis
from voice_core.llm_worker import LLMRequest, LLMWorker


def _parsed(text):
    return SimpleNamespace(
        normalized_text=text,
        analysis=IntentAnalysis(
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
        ),
        api_call_seconds=0.01,
    )


class ParserStub:
    def __init__(self, behavior=None):
        self.behavior = behavior

    def parse(self, text):
        if self.behavior is not None:
            return self.behavior(text)
        return _parsed(text)


def _request(request_id):
    now = time.monotonic()
    return LLMRequest(request_id, "session-1", "멈춰", now, now - 0.1)


def test_worker_returns_session_request_and_queue_timings():
    worker = LLMWorker(ParserStub(), timeout_seconds=1)
    try:
        worker.submit(_request("request-1"))
        response = worker.responses.get(timeout=1)

        assert response.request_id == "request-1"
        assert response.session_id == "session-1"
        assert response.result.analysis.intent == Intent.STOP
        assert response.error is None
        assert response.worker_queue_wait_seconds >= 0
    finally:
        worker.close()


def test_worker_sanitizes_unexpected_exception_and_keeps_running():
    calls = 0

    def behavior(text):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("private lower-level response")
        return _parsed(text)

    worker = LLMWorker(ParserStub(behavior), timeout_seconds=1)
    try:
        worker.submit(_request("request-1"))
        failed = worker.responses.get(timeout=1)
        assert failed.error.category == "unexpected"
        assert "private lower-level response" not in str(failed.error)

        worker.submit(_request("request-2"))
        succeeded = worker.responses.get(timeout=1)
        assert succeeded.error is None
        assert worker._thread.is_alive()
    finally:
        worker.close()


def test_worker_queue_is_bounded_and_reports_overflow():
    started = threading.Event()
    release = threading.Event()

    def behavior(text):
        started.set()
        assert release.wait(timeout=1)
        return _parsed(text)

    worker = LLMWorker(ParserStub(behavior), timeout_seconds=1)
    try:
        worker.submit(_request("request-1"))
        assert started.wait(timeout=1)
        worker.submit(_request("request-2"))
        with pytest.raises(RuntimeError, match="큐가 이미 사용 중"):
            worker.submit(_request("request-3"))
    finally:
        release.set()
        worker.close()
