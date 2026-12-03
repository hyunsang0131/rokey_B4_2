import pytest
import time

import numpy as np

from main import (
    VoiceApplication,
    _STTRequest,
    _STTResponse,
    _STTWorker,
    _VADProbabilityStats,
)
from voice_core.state_machine import VoiceState, VoiceStateMachine
from voice_core.stt_client import STTError, TranscriptionResult


class FailsOnceClient:
    def __init__(self):
        self.calls = 0

    def transcribe(self, _pcm):
        self.calls += 1
        time.sleep(0.02)
        if self.calls == 1:
            raise RuntimeError("private lower-level details")
        return TranscriptionResult("완료", 0.02)


@pytest.mark.parametrize("expected_error", ["unexpected", "timeout"])
def test_worker_exception_is_reported_and_worker_continues(expected_error, monkeypatch):
    client = FailsOnceClient()
    if expected_error == "timeout":
        original = client.transcribe

        def transcribe(pcm):
            try:
                return original(pcm)
            except RuntimeError as exc:
                raise STTError("timeout", "STT request timed out") from exc

        monkeypatch.setattr(client, "transcribe", transcribe)
    worker = _STTWorker(client, timeout_seconds=1)
    session_started_at = time.monotonic()
    try:
        worker.submit(
            _STTRequest(
                "session-1",
                np.zeros(320, dtype=np.int16),
                time.monotonic() - 0.05,
                session_started_at,
            )
        )
        failed = worker.responses.get(timeout=1)

        assert failed.error is not None
        assert failed.error.category == expected_error
        assert "private lower-level details" not in str(failed.error)
        assert failed.worker_queue_wait_seconds >= 0.04
        assert failed.stt_api_call_seconds >= 0.015
        assert worker._thread.is_alive()

        worker.submit(
            _STTRequest(
                "session-2",
                np.zeros(320, dtype=np.int16),
                time.monotonic(),
                session_started_at,
            )
        )
        succeeded = worker.responses.get(timeout=1)

        assert succeeded.error is None
        assert succeeded.result is not None
        assert succeeded.result.text == "완료"
        assert succeeded.stt_api_call_seconds >= 0.015
        assert worker._thread.is_alive()
    finally:
        worker.close()


class StubAudio:
    def __init__(self):
        self.resumed = False

    def clear_frames(self):
        pass

    def clear_overflow(self):
        pass

    def resume_delivery(self):
        self.resumed = True


class StubVAD:
    sample_cursor = 0

    def reset(self):
        pass


class StubWake:
    def reset(self):
        pass


class RecordingLogger:
    def __init__(self):
        self.entries = []

    def record(self, event, session_id, **fields):
        self.entries.append((event, session_id, fields))


def make_response_handler():
    app = VoiceApplication.__new__(VoiceApplication)
    app.machine = VoiceStateMachine()
    session_id = app.machine.begin_capture()
    app.machine.begin_transcription(session_id)
    app._transition_index = 0
    app.session_started_at = {session_id: time.monotonic() - 0.1}
    app.audio = StubAudio()
    app.logger = RecordingLogger()
    app.config = {"buffer": {"seconds": 3}}
    app.sample_rate = 16_000
    app.vad = StubVAD()
    app.wake = StubWake()
    app.capture_start_sample = None
    app.capture_next_sample = None
    app.capture_frames = []
    app.session_vad_stats = _VADProbabilityStats()
    app.interval_vad_stats = _VADProbabilityStats()
    app.last_vad_state = "idle"
    app.last_vad_reason = "no inference yet"
    app.stop_detector = None
    app.stop_latched = False
    return app, session_id


def test_unexpected_worker_error_resets_transcribing_session():
    app, session_id = make_response_handler()
    response = _STTResponse(
        session_id=session_id,
        result=None,
        error=STTError("unexpected", "STT Worker에서 예상하지 못한 오류가 발생했습니다."),
        worker_queue_wait_seconds=0.01,
        stt_api_call_seconds=0.02,
        completed_at=time.monotonic(),
        session_started_at=time.monotonic() - 0.1,
    )

    app._handle_response(response)

    assert app.machine.state == VoiceState.IDLE
    assert app.machine.session_id is None
    assert app.audio.resumed
    error_entry = next(item for item in app.logger.entries if item[0] == "session_error")
    assert error_entry[2]["error_type"] == "unexpected"


def test_success_log_separates_worker_queue_and_stt_call_durations():
    app, session_id = make_response_handler()
    response = _STTResponse(
        session_id=session_id,
        result=TranscriptionResult("자비스, 물 주세요.", 0.02),
        error=None,
        worker_queue_wait_seconds=0.03,
        stt_api_call_seconds=0.12,
        completed_at=time.monotonic(),
        session_started_at=time.monotonic() - 0.2,
    )

    app._handle_response(response)

    stt_entry = next(item for item in app.logger.entries if item[0] == "stt_complete")
    assert stt_entry[2]["worker_queue_wait_seconds"] == 0.03
    assert stt_entry[2]["stt_api_call_seconds"] == 0.12
    assert "stt_request_seconds" not in stt_entry[2]
    assert "stt_response_seconds" not in stt_entry[2]


def test_opt_in_stt_wav_matches_worker_payload(tmp_path):
    import wave
    import numpy as np
    from main import _STTRequest, _STTWorker
    from voice_core.stt_client import TranscriptionResult

    class Client:
        def transcribe(self, pcm):
            np.testing.assert_array_equal(pcm, samples)
            return TranscriptionResult("test", 0)

    samples = np.arange(320, dtype=np.int16)
    path = tmp_path / "stt.wav"
    worker = _STTWorker(Client(), timeout_seconds=1)
    try:
        worker.submit(_STTRequest("diagnostic", samples, 0, 0, diagnostic_wav=path))
        assert worker.responses.get(timeout=2).error is None
        with wave.open(str(path)) as output:
            assert output.getframerate() == 16000
            assert output.readframes(output.getnframes()) == samples.tobytes()
    finally:
        worker.close()
