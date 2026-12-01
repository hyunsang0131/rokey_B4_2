"""Privacy-conscious JSONL session metrics."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_ALLOWED_FIELDS = {
    "from_state",
    "to_state",
    "wake_detected",
    "speech_duration_seconds",
    "worker_queue_wait_seconds",
    "stt_api_call_seconds",
    "total_processing_seconds",
    "command_text",
    "error_type",
    "audio_overflow",
    "queue_overflow",
    "input_overflow",
    "last_input_overflow",
    "command_id",
    "prompt_enabled",
    "follow_up_wait_seconds",
    "stop_event_type",
    "stop_detection_mode",
    "stop_event_source",
    "stop_candidate_to_event_seconds",
    "stop_operation_context",
    "llm_queue_wait_seconds",
    "llm_api_call_seconds",
    "command_validation_seconds",
    "stt_to_llm_seconds",
    "llm_error_type",
    "llm_model",
    "intent",
    "validation_status",
    "late_llm_response",
    "related_command_id",
    "safety_block_reason",
}


class PerformanceLogger:
    """Append allowlisted metrics without recording raw audio or raw STT input."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def record(
        self,
        event: str,
        session_id: str | None,
        **fields: Any,
    ) -> None:
        unknown = set(fields) - _ALLOWED_FIELDS
        if unknown:
            raise ValueError(f"지원하지 않는 성능 로그 필드입니다: {sorted(unknown)}")
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "session_id": session_id,
            "event": event,
            **fields,
        }
        line = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
        with self._lock, self.path.open("a", encoding="utf-8") as log_file:
            log_file.write(line + "\n")
