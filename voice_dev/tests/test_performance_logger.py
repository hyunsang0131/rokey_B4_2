import json

import pytest

from voice_core.performance_logger import PerformanceLogger


def test_jsonl_records_allowlisted_metrics_without_raw_transcription(tmp_path):
    log_path = tmp_path / "voice" / "events.jsonl"
    logger = PerformanceLogger(log_path)

    logger.record(
        "session_complete",
        "session-1",
        wake_detected=True,
        speech_duration_seconds=1.2,
        worker_queue_wait_seconds=0.04,
        stt_api_call_seconds=0.8,
        command_text="물 반만 따라 줘.",
        audio_overflow=False,
        prompt_enabled=False,
        follow_up_wait_seconds=5.0,
    )

    entry = json.loads(log_path.read_text(encoding="utf-8"))
    assert entry["timestamp"]
    assert entry["session_id"] == "session-1"
    assert entry["command_text"] == "물 반만 따라 줘."
    assert entry["worker_queue_wait_seconds"] == 0.04
    assert entry["stt_api_call_seconds"] == 0.8
    assert entry["prompt_enabled"] is False
    assert entry["follow_up_wait_seconds"] == 5.0
    assert "raw_text" not in entry


def test_logger_rejects_unapproved_fields(tmp_path):
    logger = PerformanceLogger(tmp_path / "events.jsonl")

    with pytest.raises(ValueError, match="지원하지 않는"):
        logger.record("invalid", "session-1", raw_text="호출어 전 사적 대화")


def test_local_stop_metrics_are_allowlisted_without_recognized_text(tmp_path):
    log_path = tmp_path / "events.jsonl"
    logger = PerformanceLogger(log_path)

    logger.record(
        "local_stop_event",
        "session-2",
        stop_event_type="STOP",
        stop_detection_mode="stable",
        stop_candidate_to_event_seconds=0.2,
        stop_operation_context="MOVING",
    )

    entry = json.loads(log_path.read_text(encoding="utf-8"))
    assert entry["stop_event_type"] == "STOP"
    assert entry["stop_candidate_to_event_seconds"] == 0.2
    assert "recognized_text" not in entry


def test_command_link_and_safety_block_reason_are_allowlisted(tmp_path):
    log_path = tmp_path / "events.jsonl"
    logger = PerformanceLogger(log_path)

    logger.record(
        "llm_complete",
        "session-3",
        related_command_id="command-7",
        safety_block_reason="UNTIL_STOP 차단: 종료 인터페이스 미확정",
    )

    entry = json.loads(log_path.read_text(encoding="utf-8"))
    assert entry["related_command_id"] == "command-7"
    assert entry["safety_block_reason"].startswith("UNTIL_STOP 차단")
