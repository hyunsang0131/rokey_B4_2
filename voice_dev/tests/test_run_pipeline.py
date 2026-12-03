from dataclasses import replace
import queue
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import main as main_module
from main import (
    DEFAULT_CONFIG,
    VoiceApplication,
    _STTResponse,
    _StopDebugStats,
    _VADProbabilityStats,
    _load_config,
    build_parser,
)
from voice_core.audio_buffer import AudioRingBuffer
from voice_core.command_schema import (
    Beverage,
    Intent,
    IntentAnalysis,
    PourMode,
    TableRegion,
    ValidationStatus,
)
from voice_core.command_validator import CommandValidator
from voice_core.llm_client import LLMClientError, LLMErrorDiagnostics
from voice_core.llm_worker import LLMResponse
from voice_core.state_machine import (
    VoiceState,
    VoiceStateMachine,
)
from voice_core.stt_client import TranscriptionResult
from voice_core.stop_audio import StopAudioPipeline
from voice_core.stop_detector import (
    OperationState,
    StopDetector,
    StopDetectorError,
    StopEvent,
    StopEventType,
    StopUpdate,
)
from voice_core.vad import SpeechSegment, VADUpdate
from voice_core.wake_detector import ENGLISH_WAKE_PHRASE, WakeDebugResult


class FakeAudio:
    queue_overflow_count = 0
    input_overflow_count = 0

    def __init__(self):
        self.resumed = False
        self.paused = False
        self.input_sample_cursor = 0
        self.queued_frames = 0
        self.overflowed = Event()

    def clear_frames(self):
        self.queued_frames = 0

    def discard_queued_frames(self):
        self.clear_frames()
        return self.input_sample_cursor

    def clear_overflow(self):
        pass

    def pause_delivery(self):
        self.paused = True

    def resume_delivery(self):
        self.resumed = True


class FakeWake:
    def __init__(self, results=None):
        self.results = iter(results or [])
        self.calls = 0
        self.reset_count = 0

    def process_frame_debug(
        self,
        frame,
        detection_mode,
        stability_ms,
        match_mode,
        observation_sample,
    ):
        del frame, detection_mode, stability_ms, match_mode, observation_sample
        self.calls += 1
        result = next(self.results, None)
        if result is not None:
            return result
        return WakeDebugResult(
            result_type="partial",
            recognized_text="",
            normalized_text="",
            matched=False,
            reason="no match",
            wake_phrase=ENGLISH_WAKE_PHRASE,
            match_mode="prefix",
        )

    def enable_word_confidence(self):
        return True

    def reset(self):
        self.reset_count += 1


class FakeVAD:
    def __init__(self, updates_by_call=None):
        self.updates_by_call = updates_by_call or {}
        self.sample_cursor = 0
        self.active_start_sample = None
        self.padding_samples = 3200
        self.maximum_speech_samples = 16_000 * 15
        self.threshold = 0.5
        self.reset_count = 0

    def process_frame(self, frame):
        self.sample_cursor += frame.size
        updates = self.updates_by_call.get(self.sample_cursor, [])
        for update in updates:
            if update.speech_started_sample is not None:
                self.active_start_sample = update.speech_started_sample
            if update.speech_ended is not None:
                self.active_start_sample = None
        return updates

    def reset(self, sample_cursor=None):
        self.active_start_sample = None
        if sample_cursor is not None:
            self.sample_cursor = sample_cursor
        self.reset_count += 1


class FakeWorker:
    def __init__(self):
        self.requests = []

    def submit(self, request):
        self.requests.append(request)


class FakeLLMWorker:
    def __init__(self, fail_submit=False):
        self.requests = []
        self.fail_submit = fail_submit
        self.responses = queue.Queue()

    def submit(self, request):
        if self.fail_submit:
            raise RuntimeError("LLM request queue is full")
        self.requests.append(request)


class FakeLogger:
    def __init__(self):
        self.entries = []

    def record(self, event, session_id, **fields):
        self.entries.append((event, session_id, fields))


def _app(wake_results=None, vad_updates=None):
    app = VoiceApplication.__new__(VoiceApplication)
    app.config = {"buffer": {"seconds": 3}}
    app.sample_rate = 16_000
    app.frame_samples = 320
    app.audio = FakeAudio()
    app.buffer = AudioRingBuffer(16_000, 3)
    app.wake = FakeWake(wake_results)
    app.vad = FakeVAD(vad_updates)
    app.machine = VoiceStateMachine(follow_up_timeout_seconds=5)
    app.worker = FakeWorker()
    app.llm_worker = None
    app.llm_model = None
    app.llm_timeout = 10.0
    app.active_llm_request_id = None
    app.llm_late_response_count = 0
    app.command_validator = None
    app.logger = FakeLogger()
    app.next_sample = 0
    app._audio_sample_cursor = 0
    app.capture_start_sample = None
    app.capture_next_sample = None
    app.capture_frames = []
    app.capture_wake_detected = False
    app.capture_started_at = None
    app.session_started_at = {}
    app.session_vad_stats = _VADProbabilityStats()
    app.interval_vad_stats = _VADProbabilityStats()
    app.last_vad_state = "idle"
    app.last_vad_reason = "no inference yet"
    app._transition_index = 0
    app.debug = False
    app.prompt_enabled = False
    app.kws_detection_mode = "stable"
    app.kws_stability_ms = 300
    app.kws_match_mode = "prefix"
    app.kws_pre_roll_samples = 640
    app.stop_detector = None
    app.stop_audio_pipeline = None
    app.stop_debug_stats = None
    app.stop_operation = "IDLE"
    app.stop_latched = False
    app._voice_release_pending = False
    app.stop_detector_error = None
    app._stop_previous_text = ""
    app.stop_detection_mode = "stable"
    app.stop_stability_ms = 200
    return app


def _wake_event(observed_sample):
    return WakeDebugResult(
        result_type="partial",
        recognized_text="jarvis",
        normalized_text="jarvis",
        matched=True,
        reason="exact prefix",
        new_detection=True,
        wake_phrase=ENGLISH_WAKE_PHRASE,
        candidate_confirmed=True,
        candidate_duration_ms=300,
        detection_latency_ms=300,
        match_mode="prefix",
        prefix_matched=True,
        candidate_observed_sample=observed_sample,
    )


@pytest.mark.parametrize(("language", "phrase", "grammar", "mode"), [
    ("ko", "자비스", None, "stable_or_final"),
    ("en", "jarvis", ["jarvis", "[unk]"], "stable"),
])
def test_run_uses_configured_wake_language_and_vad_defaults(monkeypatch, language, phrase, grammar, mode):
    config = _load_config(DEFAULT_CONFIG)
    config["wake"]["run_language"] = language
    audio = FakeAudio()
    captured = {}

    def fake_audio_settings(settings, device_override):
        assert isinstance(settings, dict)
        assert device_override is None
        return audio, 16_000, 320, "C270 test"

    def fake_stt_worker(client, timeout):
        assert client is not None
        assert timeout == 10.0
        return FakeWorker()

    def fake_performance_logger(path):
        assert str(path).endswith("performance.jsonl")
        return FakeLogger()

    def fake_stt_client(settings, prompt_enabled=None):
        assert isinstance(settings, dict)
        captured["prompt_enabled"] = prompt_enabled
        return object()

    monkeypatch.setattr(main_module, "_audio_settings", fake_audio_settings)
    monkeypatch.setattr(
        main_module,
        "WakeWordDetector",
        lambda *args, **kwargs: captured.setdefault(
            "wake",
            SimpleNamespace(
                args=args,
                kwargs=kwargs,
                enable_word_confidence=lambda: True,
                reset=lambda: None,
            ),
        ),
    )
    monkeypatch.setattr(
        main_module,
        "SileroVAD",
        lambda *args, **kwargs: captured.setdefault(
            "vad",
            SimpleNamespace(sample_cursor=0, args=args, kwargs=kwargs),
        ),
    )
    monkeypatch.setattr(main_module, "_make_stt_client", fake_stt_client)
    monkeypatch.setattr(main_module, "_STTWorker", fake_stt_worker)
    monkeypatch.setattr(main_module, "PerformanceLogger", fake_performance_logger)

    app = VoiceApplication(config, debug=True)

    assert app.llm_enabled is False
    assert app.llm_worker is None
    assert app.wake.kwargs["wake_phrase"] == phrase
    assert app.machine.has_leading_wake("자비스")
    assert not app.machine.has_leading_wake("헬로 로키")
    assert not app.machine.has_leading_wake("프라이데이")
    assert app.wake.kwargs["grammar"] == grammar
    assert app.kws_detection_mode == mode
    assert app.kws_stability_ms == 300
    assert app.kws_match_mode == "prefix"
    assert app.kws_pre_roll_samples == 24_000
    assert app.prompt_enabled is True
    assert captured["prompt_enabled"] is True
    assert app.buffer.capacity_samples == 48_000
    assert captured["vad"].kwargs == {
        "sample_rate": 16_000,
        "threshold": 0.5,
        "silence_duration_ms": 480,
        "minimum_speech_ms": 300,
        "padding_ms": 200,
        "maximum_speech_seconds": 15.0,
    }
    assert app.stop_detector is None


def test_enable_llm_constructs_worker_only_when_opted_in(monkeypatch):
    config = _load_config(DEFAULT_CONFIG)
    captured = {}
    audio = FakeAudio()
    llm_parser = object()
    validator = CommandValidator()
    llm_worker = object()

    monkeypatch.setattr(
        main_module,
        "_audio_settings",
        lambda *_args: (audio, 16_000, 320, "C270 test"),
    )
    monkeypatch.setattr(
        main_module,
        "WakeWordDetector",
        lambda *_args, **_kwargs: SimpleNamespace(
            enable_word_confidence=lambda: True,
            reset=lambda: None,
        ),
    )
    monkeypatch.setattr(
        main_module,
        "SileroVAD",
        lambda *_args, **_kwargs: SimpleNamespace(sample_cursor=0),
    )
    monkeypatch.setattr(
        main_module,
        "_make_intent_parser",
        lambda _config: (llm_parser, "test-model", 8.0),
    )
    monkeypatch.setattr(
        main_module,
        "_make_command_validator",
        lambda _config: validator,
    )

    def fake_llm_worker(parser, *, timeout_seconds):
        captured["llm_parser"] = parser
        captured["llm_timeout"] = timeout_seconds
        return llm_worker

    monkeypatch.setattr(main_module, "LLMWorker", fake_llm_worker)
    monkeypatch.setattr(main_module, "_make_stt_client", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(main_module, "_STTWorker", lambda *_args: FakeWorker())
    monkeypatch.setattr(main_module, "PerformanceLogger", lambda *_args: FakeLogger())

    app = VoiceApplication(config, enable_llm=True)

    assert app.llm_enabled is True
    assert app.llm_parser is llm_parser
    assert app.command_validator is validator
    assert app.llm_worker is llm_worker
    assert captured == {
        "llm_parser": llm_parser,
        "llm_timeout": 8.0,
    }


def test_opt_in_stop_detector_reuses_the_existing_audio_stream(monkeypatch):
    config = _load_config(DEFAULT_CONFIG)
    audio = FakeAudio()
    captured = {"audio_settings_calls": 0}

    def fake_audio_settings(_settings, _device_override):
        captured["audio_settings_calls"] += 1
        return audio, 16_000, 320, "C270 test"

    def fake_stop_detector(*args, **kwargs):
        captured["stop_args"] = args
        captured["stop_kwargs"] = kwargs
        return SimpleNamespace(
            sample_cursor=0,
            sample_rate=16_000,
            grammar_status="unrestricted",
        )

    monkeypatch.setattr(main_module, "_audio_settings", fake_audio_settings)
    monkeypatch.setattr(
        main_module,
        "WakeWordDetector",
        lambda *args, **kwargs: SimpleNamespace(
            enable_word_confidence=lambda: True,
            reset=lambda: None,
        ),
    )
    monkeypatch.setattr(
        main_module,
        "SileroVAD",
        lambda *args, **kwargs: SimpleNamespace(sample_cursor=0),
    )
    monkeypatch.setattr(main_module, "StopDetector", fake_stop_detector)
    monkeypatch.setattr(main_module, "_make_stt_client", lambda *args, **kwargs: object())
    monkeypatch.setattr(main_module, "_STTWorker", lambda *args, **kwargs: FakeWorker())
    monkeypatch.setattr(main_module, "PerformanceLogger", lambda *_args: FakeLogger())

    app = VoiceApplication(
        config,
        debug=True,
        enable_stop_detector=True,
        stop_detection_mode="partial",
        stop_stability_ms=100,
        operation="pouring",
    )

    assert captured["audio_settings_calls"] == 1
    assert app.audio is audio
    assert app.stop_operation == "POURING"
    assert captured["stop_kwargs"]["detection_mode"] == "partial"
    assert captured["stop_kwargs"]["stability_ms"] == 100


def test_stop_detector_can_use_independent_vad_and_selected_model(monkeypatch):
    config = _load_config(DEFAULT_CONFIG)
    audio = FakeAudio()
    vad_instances = []
    captured = {}

    def fake_audio_settings(_settings, _device_override):
        del _settings, _device_override
        return audio, 16_000, 320, "C270 test"

    def reset_vad(**kwargs):
        del kwargs

    def process_vad(frame):
        del frame
        return []

    def fake_vad(*args, **kwargs):
        instance = SimpleNamespace(
            sample_cursor=0,
            args=args,
            kwargs=kwargs,
            reset=reset_vad,
            process_frame=process_vad,
        )
        vad_instances.append(instance)
        return instance

    def fake_stop_detector(model_path, **kwargs):
        captured["model_path"] = model_path
        captured["kwargs"] = kwargs

        def reset_detector(**reset_kwargs):
            del reset_kwargs

        return SimpleNamespace(
            sample_cursor=0,
            sample_rate=16_000,
            grammar_status="active with [unk]",
            reset=reset_detector,
        )

    def fake_wake_detector(*args, **kwargs):
        del args, kwargs
        return SimpleNamespace(
            enable_word_confidence=lambda: True,
            reset=lambda: None,
        )

    def fake_stt_client(*args, **kwargs):
        del args, kwargs
        return object()

    def fake_worker(*args, **kwargs):
        del args, kwargs
        return FakeWorker()

    def fake_logger(*args):
        del args
        return FakeLogger()

    monkeypatch.setattr(main_module, "_audio_settings", fake_audio_settings)
    monkeypatch.setattr(
        main_module,
        "WakeWordDetector",
        fake_wake_detector,
    )
    monkeypatch.setattr(main_module, "SileroVAD", fake_vad)
    monkeypatch.setattr(main_module, "StopDetector", fake_stop_detector)
    monkeypatch.setattr(main_module, "_make_stt_client", fake_stt_client)
    monkeypatch.setattr(main_module, "_STTWorker", fake_worker)
    monkeypatch.setattr(main_module, "PerformanceLogger", fake_logger)

    app = VoiceApplication(
        config,
        enable_stop_detector=True,
        stop_model_language="en",
        stop_vad_enabled=True,
        stop_repeat_count=2,
    )

    assert len(vad_instances) == 2
    assert app.vad is not app.stop_audio_pipeline.vad
    assert captured["model_path"] == config["wake"]["english"]["model_path"]
    assert captured["kwargs"]["model_language"] == "en"
    assert captured["kwargs"]["repeat_count"] == 2
    assert app.stop_audio_pipeline.pre_roll_samples == 8_000


@pytest.mark.parametrize(
    ("configured", "override", "expected"),
    [
        (False, None, False),
        (False, True, True),
        (True, False, False),
    ],
)
def test_stt_client_prompt_setting_uses_yaml_default_and_cli_override(
    monkeypatch,
    configured,
    override,
    expected,
):
    config = _load_config(DEFAULT_CONFIG)
    config["stt"]["context_enabled"] = configured
    captured = {}
    monkeypatch.setattr(main_module, "load_dotenv", lambda _path: None)
    monkeypatch.setattr(main_module, "STTClient", lambda **kwargs: captured.update(kwargs))

    client = main_module._make_stt_client(config, prompt_enabled=override)

    assert client is None
    assert captured["context_enabled"] is expected
    assert captured["model"] == "whisper-1"
    assert captured["context_prompt"] == config["stt"]["context_prompt"].replace(
        "{object_names}", main_module.OBJECT_NAME_HINTS,
    )


def test_run_parser_accepts_debug_option():
    args = build_parser().parse_args(["run", "--debug", "--tts-input-tail-ms", "120"])
    assert args.tts_input_tail_ms == 120

    assert args.command == "run"
    assert args.debug


def test_stop_cli_and_opt_in_run_options_are_available():
    parser = build_parser()
    stop_args = parser.parse_args(
        [
            "stop-test",
            "--debug",
            "--operation",
            "pouring",
            "--stability-ms",
            "0",
            "--detection-mode",
            "partial",
            "--model",
            "en",
            "--vad",
            "--repeat",
            "2",
        ]
    )
    run_args = parser.parse_args(
        [
            "run",
            "--enable-stop-detector",
            "--stop-operation",
            "moving",
            "--stop-stability-ms",
            "100",
            "--stop-detection-mode",
            "final",
            "--stop-model",
            "en",
            "--stop-vad",
            "--stop-repeat",
            "3",
        ]
    )

    assert stop_args.command == "stop-test"
    assert stop_args.operation == "pouring"
    assert stop_args.stability_ms == 0
    assert stop_args.detection_mode == "partial"
    assert stop_args.model == "en"
    assert stop_args.vad_enabled
    assert stop_args.repeat == 2
    assert run_args.enable_stop_detector
    assert run_args.stop_operation == "moving"
    assert run_args.stop_stability_ms == 100
    assert run_args.stop_detection_mode == "final"
    assert run_args.stop_model == "en"
    assert run_args.stop_vad_enabled
    assert run_args.stop_repeat == 3


def test_stop_cli_defaults_preserve_korean_unrestricted_single_mode():
    stop_args = build_parser().parse_args(["stop-test"])
    run_args = build_parser().parse_args(["run", "--enable-stop-detector"])

    assert stop_args.model == "ko"
    assert stop_args.vad_enabled is None
    assert stop_args.repeat == 1
    assert run_args.stop_model == "ko"
    assert run_args.stop_vad_enabled is None
    assert run_args.stop_repeat == 1


@pytest.mark.parametrize(
    ("command", "option", "expected"),
    [
        ("run", "--prompt", True),
        ("run", "--no-prompt", False),
        ("whisper-test", "--prompt", True),
        ("whisper-test", "--no-prompt", False),
    ],
)
def test_prompt_cli_override_is_available_for_run_and_whisper(
    command,
    option,
    expected,
):
    args = build_parser().parse_args([command, option])

    assert args.prompt_enabled is expected


def test_prompt_cli_defaults_to_yaml_setting_for_run_and_whisper():
    parser = build_parser()

    assert parser.parse_args(["run"]).prompt_enabled is None
    assert parser.parse_args(["whisper-test"]).prompt_enabled is None


def test_vad_probability_debug_stats_aggregate_without_per_window_logs():
    stats = _VADProbabilityStats()
    stats.add(
        VADUpdate(
            probability=0.25,
            speech_started_sample=None,
            speech_ended=None,
            active_start_sample=None,
            inference_seconds=0.002,
        )
    )
    stats.add(
        VADUpdate(
            probability=0.75,
            speech_started_sample=None,
            speech_ended=None,
            active_start_sample=None,
            inference_seconds=0.004,
        )
    )

    summary = stats.summary()

    assert "windows=2" in summary
    assert "prob_min=0.250" in summary
    assert "prob_avg=0.500" in summary
    assert "prob_max=0.750" in summary
    assert "prob_current=0.750" in summary
    assert "avg_inference=3.000ms" in summary


def test_stop_debug_stats_aggregate_frames_and_events():
    stats = _StopDebugStats()
    stats.add_audio_frame(
        np.asarray([0, 32767, -32768], dtype=np.int16),
        0,
    )
    stats.add_vad_update(
        VADUpdate(
            probability=0.75,
            speech_started_sample=None,
            speech_ended=None,
            active_start_sample=None,
        )
    )
    stats.add(
        StopUpdate(
            result_type="partial",
            recognized_text="멈춰",
            normalized_text="멈춰",
            candidate_phrase="멈춰",
            candidate_started=True,
            candidate_duration_ms=0.0,
            candidate_cancel_reason=None,
            duplicate_blocked=False,
            event=None,
            reason="candidate held",
            audio_sample_index=320,
            frame_processing_seconds=0.002,
        )
    )
    stats.add(
        StopUpdate(
            result_type="partial",
            recognized_text="멈춰",
            normalized_text="멈춰",
            candidate_phrase="멈춰",
            candidate_started=False,
            candidate_duration_ms=200.0,
            candidate_cancel_reason=None,
            duplicate_blocked=False,
            event=StopEvent(
                event_id="stop-stats",
                event_type=StopEventType.STOP,
                source="local_voice",
                recognized_text="멈춰",
                matched_phrase="멈춰",
                recognition_mode="stable",
                audio_sample_index=640,
                detected_monotonic_time=12.0,
                detection_latency_ms=200.0,
                operation_context="MOVING",
                candidate_started_sample=320,
                speech_end_to_event_seconds=None,
                frame_processing_seconds=0.004,
            ),
            reason="exact phrase accepted",
            audio_sample_index=640,
            frame_processing_seconds=0.004,
        )
    )

    summary = stats.report(1.0, "MOVING", 1, 0)

    assert "frames=2 rate=2.0/s" in summary
    assert "avg_frame_processing=3.000ms" in summary
    assert "candidates=1 cancellations=0" in summary
    assert "events=1" in summary
    assert "queue_overflow=1 input_overflow=0" in summary
    assert "input_frames=1 input_samples=3" in summary
    assert "input_Peak=0.0dBFS" in summary
    assert "saturation=2/3 (66.667%)" in summary
    assert "vad_prob_current=0.750" in summary


def test_no_wake_match_never_starts_capture_or_submits_stt():
    app = _app()
    frames = [np.full(320, index, dtype=np.int16) for index in range(5)]

    for frame in frames:
        app._handle_frame(frame)

    assert app.machine.state == VoiceState.IDLE
    assert app.worker.requests == []
    assert app.wake.calls == len(frames)


def test_ring_preroll_and_live_frames_are_captured_once_before_stt():
    ending = VADUpdate(
        probability=0.1,
        speech_started_sample=None,
        speech_ended=SpeechSegment(
            start_sample=0,
            end_sample=2240,
            valid=True,
            too_long=False,
        ),
        active_start_sample=None,
        decision_reason="800 ms silence reached",
    )
    wake_results = [None] * 3 + [_wake_event(960)]
    app = _app(wake_results, vad_updates={2240: [ending]})
    source_frames = [
        np.full(320, index + 1, dtype=np.int16)
        for index in range(7)
    ]

    for frame in source_frames:
        app._handle_frame(frame)

    assert len(app.worker.requests) == 1
    request = app.worker.requests[0]
    assert app.machine.state == VoiceState.TRANSCRIBING
    assert request.wake_detected
    assert request.pcm.size == 1920
    np.testing.assert_array_equal(
        request.pcm,
        np.concatenate(source_frames)[320:2240],
    )
    assert app.capture_start_sample is None
    assert app.wake.calls == 4
    assert app.audio.paused
    stt_request = next(entry for entry in app.logger.entries if entry[0] == "stt_request")
    assert stt_request[2]["prompt_enabled"] is False


def test_followup_capture_checks_for_repeat_without_requiring_kws():
    app = _app()
    session_id = app.machine.begin_capture()
    app.machine.begin_transcription(session_id)
    app.machine.complete_transcription(
        session_id,
        "jarvis",
        now=10.0,
        wake_detected=True,
    )
    app.session_started_at[session_id] = 9.0
    app.next_sample = 320
    app.buffer.append(np.full(320, 1, dtype=np.int16), 0)
    app.vad.sample_cursor = 320
    started = VADUpdate(
        probability=0.8,
        speech_started_sample=320,
        speech_ended=None,
        active_start_sample=320,
        decision_reason="above threshold",
    )
    ended = VADUpdate(
        probability=0.1,
        speech_started_sample=None,
        speech_ended=SpeechSegment(320, 960, valid=True, too_long=False),
        active_start_sample=None,
        decision_reason="800 ms silence reached",
    )
    app.vad.updates_by_call = {640: [started], 960: [ended]}
    frames = [
        np.full(320, 2, dtype=np.int16),
        np.full(320, 3, dtype=np.int16),
    ]

    for frame in frames:
        app._handle_frame(frame)

    assert app.machine.state == VoiceState.TRANSCRIBING
    assert app.machine.session_id == session_id
    assert app.wake.calls == len(frames)
    assert len(app.worker.requests) == 1
    assert not app.worker.requests[0].wake_detected
    assert app.worker.requests[0].pcm.size == 960


def test_followup_text_is_preserved_and_kws_reactivates_for_next_session(capsys):
    app = _app()
    app.debug = True
    session_id = app.machine.begin_capture()
    app.machine.begin_transcription(session_id)
    app.session_started_at[session_id] = 1.0
    app.vad.sample_cursor = 640

    app._handle_response(
        _STTResponse(
            session_id=session_id,
            result=TranscriptionResult("헬로 루키", 0.1),
            error=None,
            worker_queue_wait_seconds=0.01,
            stt_api_call_seconds=0.1,
            completed_at=2.0,
            session_started_at=1.0,
            wake_detected=False,
        )
    )

    output = capsys.readouterr().out
    assert "[RESULT] 헬로 루키" in output
    assert "[KWS] recognizer reset; rearmed=True" in output
    assert app.machine.state == VoiceState.IDLE
    assert app.wake.reset_count == 1
    assert app.next_sample == 640

    app.wake.results = iter([_wake_event(960)])
    app._handle_frame(np.zeros(320, dtype=np.int16))

    assert app.machine.state == VoiceState.CAPTURING
    assert app.machine.session_id is not None
    assert app.capture_wake_detected
    assert app.wake.calls == 1


def test_followup_timeout_logs_elapsed_time_and_rearms_kws(capsys):
    app = _app([None])
    app.debug = True
    session_id = app.machine.begin_capture()
    app.machine.begin_transcription(session_id)
    app.session_started_at[session_id] = 9.0
    app.machine.complete_transcription(
        session_id,
        "Jarvis.",
        now=10.0,
        wake_detected=True,
    )
    app.vad.sample_cursor = 640

    assert not app._expire_follow_up(now=14.999)
    assert app.machine.state == VoiceState.WAITING_COMMAND
    assert app._expire_follow_up(now=15.0)

    output = capsys.readouterr().out
    assert app.machine.state == VoiceState.IDLE
    assert app.machine.session_id is None
    assert app.machine.last_follow_up_wait_seconds == 5.0
    assert app.wake.reset_count == 1
    assert app.next_sample == 640
    assert "timeout=true elapsed=5.000s" in output
    timeout_entry = next(
        entry for entry in app.logger.entries if entry[0] == "follow_up_timeout"
    )
    assert timeout_entry[2]["follow_up_wait_seconds"] == 5.0

    app.wake.results = iter([_wake_event(960)])
    app._handle_frame(np.zeros(320, dtype=np.int16))

    assert app.machine.state == VoiceState.CAPTURING
    assert app.capture_wake_detected


def test_overflow_aborts_active_session_and_resets_audio_context():
    app = _app()
    session_id = app.machine.begin_capture()
    app.session_started_at[session_id] = 1.0
    app.buffer.append(np.ones(320, dtype=np.int16), 0)
    app.capture_start_sample = 0
    app.capture_next_sample = 320
    app.capture_frames = [np.ones(320, dtype=np.int16)]

    app._abort_for_overflow()

    assert app.machine.state == VoiceState.IDLE
    assert app.machine.session_id is None
    assert app.vad.reset_count == 1
    assert app.wake.reset_count == 1
    assert app.buffer.oldest_sample is None
    assert app.capture_frames == []
    assert app.audio.resumed
    assert any(entry[0] == "audio_overflow" for entry in app.logger.entries)


def test_overflow_resets_stop_recognizer_without_reopening_a_microphone():
    class FakeStopDetector:
        sample_cursor = 960
        reset_count = 0

        def reset(self):
            self.reset_count += 1

    app = _app()
    app.stop_detector = FakeStopDetector()
    app.stop_debug_stats = _StopDebugStats()
    app.machine.begin_capture()

    app._abort_for_overflow()

    assert app.stop_detector.reset_count == 1
    assert app.vad.sample_cursor == 960
    assert app.audio.resumed is False
    assert app.wake.reset_count == 1


@pytest.mark.parametrize("discard", ["queue_overflow", "input_overflow", "release"])
def test_discard_does_not_finalize_pending_stop(discard, capsys):
    app = _app()
    recognizer = Mock()
    recognizer.AcceptWaveform.return_value = False
    recognizer.PartialResult.return_value = '{"partial": ""}'
    recognizer.FinalResult.return_value = '{"text": "멈춰"}'
    app.stop_detector = StopDetector(
        "/unused", recognizer=recognizer, detection_mode="stable"
    )
    app.stop_audio_pipeline = StopAudioPipeline(app.stop_detector)
    frame = np.zeros(320, dtype=np.int16)
    app.stop_audio_pipeline.process_frame(frame, "IDLE", sample_index=0)
    app.audio.queued_frames = 1
    app.audio.input_sample_cursor = 640

    if discard == "release":
        app.stop_latched = True
        app.stop_operation = "STOPPED"
        commands = queue.Queue()
        commands.put("release")
        assert not app._poll_stop_controls(commands)
        assert app.stop_audio_pipeline.sample_cursor == 640
        assert app.stop_detector.sample_cursor == 640
        assert not app._process_stop_frame(frame, sample_index=640)
        assert app.stop_audio_pipeline.sample_cursor == 960
    else:
        setattr(app.audio, f"{discard}_count", 1)
        app._abort_for_overflow()

    recognizer.Reset.assert_called_once()
    recognizer.FinalResult.assert_not_called()
    assert app.audio.queued_frames == 0
    assert not app.stop_latched
    assert app.stop_operation == "IDLE"
    assert "[STOP EVENT]" not in capsys.readouterr().out


def test_vad_final_stop_latches_and_release_rearms_audio(capsys):
    app = _app()
    recognizer = Mock()
    recognizer.AcceptWaveform.return_value = False
    recognizer.PartialResult.return_value = '{"partial": "시"}'
    recognizer.FinalResult.return_value = '{"text": "멈춰"}'
    app.stop_detector = StopDetector(
        "/unused", recognizer=recognizer, detection_mode="stable"
    )
    stop_vad = FakeVAD({
        320: [VADUpdate(0.9, 0, None, 0)],
        640: [VADUpdate(0.1, None, SpeechSegment(0, 640, True, False), None)],
    })
    app.stop_audio_pipeline = StopAudioPipeline(app.stop_detector, vad=stop_vad)
    frame = np.zeros(320, dtype=np.int16)
    app.machine.begin_capture()

    assert not app._process_stop_frame(frame, sample_index=0)
    assert app._process_stop_frame(frame, sample_index=320)
    assert app.stop_latched
    assert app.stop_operation == "STOPPED"
    assert app.machine.session_id is None
    assert not app._process_stop_frame(frame, sample_index=640)
    recognizer.FinalResult.assert_called_once()

    app.audio.input_sample_cursor = 960
    commands = queue.Queue()
    commands.put("release")
    assert not app._poll_stop_controls(commands)
    assert not app.stop_latched
    assert app.stop_operation == "IDLE"
    assert app.stop_audio_pipeline.sample_cursor == stop_vad.sample_cursor == 960
    assert not app._process_stop_frame(frame, sample_index=960)
    assert app.stop_audio_pipeline.sample_cursor == stop_vad.sample_cursor == 1280
    recognizer.FinalResult.assert_called_once()
    assert capsys.readouterr().out.count("[STOP EVENT] type=STOP") == 1


def test_overflow_during_transcription_invalidates_late_stt_response(capsys):
    app = _app()
    session_id = app.machine.begin_capture()
    app.machine.begin_transcription(session_id)
    app.session_started_at[session_id] = 1.0
    app.audio.overflowed = SimpleNamespace(is_set=lambda: True)

    app._abort_for_overflow()
    app._handle_response(
        _STTResponse(
            session_id=session_id,
            result=TranscriptionResult("물 반만 따라 줘.", 0.1),
            error=None,
            worker_queue_wait_seconds=0.01,
            stt_api_call_seconds=0.1,
            completed_at=2.0,
            session_started_at=1.0,
            wake_detected=True,
        )
    )

    output = capsys.readouterr().out
    assert app.machine.state == VoiceState.IDLE
    assert app.machine.session_id is None
    assert "[RESULT]" not in output
    assert not any(entry[0] == "stt_complete" for entry in app.logger.entries)


@pytest.mark.parametrize(
    ("segment", "error_type"),
    [
        (SpeechSegment(0, 320, valid=False, too_long=False), "speech_too_short"),
        (SpeechSegment(0, 320, valid=True, too_long=True), "speech_too_long"),
    ],
)
def test_invalid_or_overlong_segment_is_discarded(segment, error_type):
    app = _app()
    session_id = app.machine.begin_capture()
    app.session_started_at[session_id] = 1.0
    app.capture_start_sample = 0
    app.capture_frames = [np.ones(320, dtype=np.int16)]

    app._submit_transcription(segment)

    assert app.worker.requests == []
    assert app.machine.state == VoiceState.IDLE
    assert app.audio.resumed
    assert any(
        entry[0] == "session_error" and entry[2]["error_type"] == error_type
        for entry in app.logger.entries
    )


def test_stt_without_whisper_wake_phrase_still_returns_command(capsys):
    app = _app()
    app.debug = True
    session_id = app.machine.begin_capture()
    app.machine.begin_transcription(session_id)
    response = _STTResponse(
        session_id=session_id,
        result=TranscriptionResult("물 반만 따라 줘.", 0.12),
        error=None,
        worker_queue_wait_seconds=0.02,
        stt_api_call_seconds=0.12,
        completed_at=2.0,
        session_started_at=1.0,
        speech_ended_at=1.8,
        wake_detected=True,
    )

    app._handle_response(response)

    output = capsys.readouterr().out
    assert "[STT WAKE CHECK] KWS event=True" in output
    assert "Whisper leading wake phrase=absent" in output
    assert "[RESULT] 물 반만 따라 줘." in output
    assert app.machine.state == VoiceState.IDLE
    assert app.audio.resumed
    assert app.logger.entries[-1][0] == "session_complete"


def test_stt_strips_only_the_leading_english_wake_phrase(capsys):
    app = _app()
    app.debug = True
    session_id = app.machine.begin_capture()
    app.machine.begin_transcription(session_id)
    response = _STTResponse(
        session_id=session_id,
        result=TranscriptionResult("Jarvis, 물 반만 따라 줘.", 0.12),
        error=None,
        worker_queue_wait_seconds=0.02,
        stt_api_call_seconds=0.12,
        completed_at=2.0,
        session_started_at=1.0,
        speech_ended_at=1.8,
        wake_detected=True,
    )

    app._handle_response(response)

    output = capsys.readouterr().out
    assert "Whisper leading wake phrase=present" in output
    assert "[RESULT] 물 반만 따라 줘." in output
    assert app.machine.state == VoiceState.IDLE


def test_local_stop_during_transcription_invalidates_late_stt_response(capsys):
    class FakeStopDetector:
        sample_cursor = 640

        def process_frame(self, _frame, operation_context, sample_index):
            assert operation_context == OperationState.MOVING.value
            assert sample_index == 640
            self.sample_cursor = 960
            event = StopEvent(
                event_id="stop-1",
                event_type=StopEventType.STOP,
                source="local_voice",
                recognized_text="멈춰",
                matched_phrase="멈춰",
                recognition_mode="partial",
                audio_sample_index=960,
                detected_monotonic_time=12.0,
                detection_latency_ms=0.0,
                operation_context=operation_context,
                candidate_started_sample=640,
                speech_end_to_event_seconds=None,
                frame_processing_seconds=0.0002,
            )
            return StopUpdate(
                result_type="partial",
                recognized_text="멈춰",
                normalized_text="멈춰",
                candidate_phrase="멈춰",
                candidate_started=True,
                candidate_duration_ms=0.0,
                candidate_cancel_reason=None,
                duplicate_blocked=False,
                event=event,
                reason="exact phrase accepted",
                audio_sample_index=960,
                frame_processing_seconds=0.0002,
            )

        def reset(self):
            pass

    app = _app()
    app.debug = True
    app.stop_detector = FakeStopDetector()
    app.stop_operation = OperationState.MOVING.value
    session_id = app.machine.begin_capture()
    app.machine.begin_transcription(session_id)
    app.session_started_at[session_id] = 10.0
    app.capture_frames = [np.ones(320, dtype=np.int16)]

    event_occurred = app._process_stop_frame(np.zeros(320, dtype=np.int16))
    app._handle_response(
        _STTResponse(
            session_id=session_id,
            result=TranscriptionResult("물 반만 따라 줘.", 0.1),
            error=None,
            worker_queue_wait_seconds=0.01,
            stt_api_call_seconds=0.1,
            completed_at=12.0,
            session_started_at=10.0,
            wake_detected=True,
        )
    )

    output = capsys.readouterr().out
    assert event_occurred
    assert app.stop_latched
    assert app.stop_operation == OperationState.STOPPED.value
    assert app.machine.state == VoiceState.IDLE
    assert app.machine.session_id is None
    assert app.vad.sample_cursor == 960
    assert "[STOP] Invalidated voice session" in output
    assert "[STT] Ignored stale response" in output
    assert "[RESULT]" not in output
    assert not any(entry[0] == "session_complete" for entry in app.logger.entries)


@pytest.mark.parametrize(
    "phase1_state",
    ["IDLE", "CAPTURING", "TRANSCRIBING", "WAITING_COMMAND"],
)
def test_stop_event_is_independent_of_phase1_state(phase1_state):
    app = _app()
    session_id = None
    if phase1_state == "CAPTURING":
        session_id = app.machine.begin_capture()
    elif phase1_state in {"TRANSCRIBING", "WAITING_COMMAND"}:
        session_id = app.machine.begin_capture()
        app.machine.begin_transcription(session_id)
        if phase1_state == "WAITING_COMMAND":
            app.machine.complete_transcription(
                session_id,
                "jarvis",
                wake_detected=True,
            )
    assert app.machine.state.value == phase1_state

    app._handle_stop_event(
        StopEvent(
            event_id=f"stop-{phase1_state.lower()}",
            event_type=StopEventType.STOP,
            source="local_voice",
            recognized_text="멈춰",
            matched_phrase="멈춰",
            recognition_mode="partial",
            audio_sample_index=320,
            detected_monotonic_time=12.0,
            detection_latency_ms=0.0,
            operation_context=OperationState.IDLE.value,
            candidate_started_sample=0,
            speech_end_to_event_seconds=None,
            frame_processing_seconds=0.0001,
        )
    )

    assert app.machine.state == VoiceState.IDLE
    assert app.stop_latched
    if session_id is not None:
        assert app.machine.session_id is None


def test_terminal_release_still_rearms_stop_latched_pipeline():
    class FakeStopDetector:
        sample_cursor = 320
        reset_count = 0

        def reset(self):
            self.reset_count += 1

    app = _app()
    app.stop_detector = FakeStopDetector()
    app.stop_latched = True
    commands = queue.Queue()
    commands.put("release")

    quit_requested = app._poll_stop_controls(commands)

    assert not quit_requested
    assert not app.stop_latched
    assert app.stop_operation == OperationState.IDLE.value
    assert app.stop_detector.reset_count == 1
    assert app.vad.sample_cursor == 320


def _voice_release_app(wake_results, vad_updates, stop_results=None):
    app = _app(wake_results, vad_updates)
    recognizer = Mock()
    recognizer.AcceptWaveform.return_value = False
    recognizer.PartialResult.return_value = '{"partial": ""}'
    if stop_results is not None:
        recognizer.PartialResult.side_effect = stop_results
    app.stop_detector = StopDetector(
        "/unused", recognizer=recognizer, model_language="en", detection_mode="partial"
    )
    app.stop_audio_pipeline = StopAudioPipeline(app.stop_detector)
    app.stop_latched = True
    app.stop_operation = "STOPPED"
    return app


def test_voice_release_discards_whole_utterance_and_requires_fresh_wake(capsys):
    release_end = VADUpdate(0.1, None, SpeechSegment(0, 800, True, False), None)
    command_end = VADUpdate(0.1, None, SpeechSegment(1600, 2240, True, False), None)
    app = _voice_release_app(
        [_wake_event(320), None, _wake_event(1920)],
        {
            320: [VADUpdate(0.9, 0, None, 0)],
            960: [release_end],
            1920: [VADUpdate(0.9, 1600, None, 1600)],
            2240: [command_end],
        },
    )
    app.llm_worker = FakeLLMWorker()
    stop_vad = FakeVAD()
    app.stop_audio_pipeline = StopAudioPipeline(app.stop_detector, vad=stop_vad)
    release_frame = np.ones(320, dtype=np.int16)
    command_frame = np.full(320, 2, dtype=np.int16)

    app._handle_audio_frame(release_frame, 0)
    assert app._voice_release_pending and app.stop_latched
    app._handle_audio_frame(release_frame, 320)
    assert app.machine.session_id is None
    assert app.buffer.oldest_sample is None
    assert app.worker.requests == app.llm_worker.requests == []

    app.audio.input_sample_cursor = 1280
    app.audio.queued_frames = 1
    app._handle_audio_frame(release_frame, 640)
    assert app.stop_operation == "IDLE"
    assert not app.stop_latched
    assert app.wake.calls == 1
    assert app.wake.reset_count == 1
    assert app.audio.queued_frames == 0
    assert app.buffer.oldest_sample is None
    assert app.next_sample == app.vad.sample_cursor == app.stop_audio_pipeline.sample_cursor == 1280
    assert stop_vad.sample_cursor == app.stop_detector.sample_cursor == 1280

    app._handle_audio_frame(command_frame, 1280)
    assert app.machine.state == VoiceState.IDLE
    assert app.worker.requests == app.llm_worker.requests == []
    app._handle_audio_frame(command_frame, 1600)
    assert app.machine.state == VoiceState.CAPTURING
    app._handle_audio_frame(command_frame, 1920)
    assert app.machine.state == VoiceState.TRANSCRIBING
    assert len(app.worker.requests) == 1
    np.testing.assert_array_equal(app.worker.requests[0].pcm, np.full(960, 2))
    assert "Mock release source=voice" in capsys.readouterr().out


def test_stopped_speech_without_wake_never_starts_a_command():
    app = _voice_release_app(
        [],
        {
            320: [VADUpdate(0.9, 0, None, 0)],
            640: [VADUpdate(0.1, None, SpeechSegment(0, 640, True, False), None)],
        },
    )
    frame = np.zeros(320, dtype=np.int16)
    app._handle_audio_frame(frame, 0)
    app._handle_audio_frame(frame, 320)

    assert app.wake.calls == 2
    assert app.stop_latched
    assert app.machine.state == VoiceState.IDLE
    assert app.machine.session_id is None
    assert app.worker.requests == []
    assert app.buffer.oldest_sample is None


@pytest.mark.parametrize("stop_at", [0, 320])
def test_stop_wins_over_wake_or_pending_release(stop_at, capsys):
    partials = ['{"partial": ""}'] * (stop_at // 320) + ['{"partial": "stop stop"}']
    app = _voice_release_app(
        [_wake_event(320)],
        {
            320: [VADUpdate(0.9, 0, None, 0)],
            640: [VADUpdate(0.1, None, SpeechSegment(0, 640, True, False), None)],
        },
        partials,
    )
    frame = np.zeros(320, dtype=np.int16)
    app._handle_audio_frame(frame, 0)
    if stop_at:
        assert app._voice_release_pending
        app._handle_audio_frame(frame, 320)

    assert app.stop_latched
    assert not app._voice_release_pending
    assert app.wake.calls == stop_at // 320
    output = capsys.readouterr().out
    assert "[STOP EVENT] type=STOP" in output
    assert "Mock release source=voice" not in output


def test_voice_release_request_is_discarded_on_audio_gap():
    app = _voice_release_app(
        [_wake_event(320)],
        {
            320: [VADUpdate(0.9, 0, None, 0)],
            960: [VADUpdate(0.1, None, SpeechSegment(640, 960, True, False), None)],
        },
    )
    frame = np.zeros(320, dtype=np.int16)
    app._handle_audio_frame(frame, 0)
    assert app._voice_release_pending

    app._handle_audio_frame(frame, 640)

    assert app.stop_latched
    assert not app._voice_release_pending
    assert app.wake.reset_count == 1


def test_release_discards_latched_audio_and_rearms_kws_at_current_sample(capsys):
    class FakeStopPipeline:
        sample_cursor = 37_120

        def __init__(self):
            self.reset_cursors = []

        def reset(self, sample_cursor=None):
            self.reset_cursors.append(sample_cursor)
            if sample_cursor is not None:
                self.sample_cursor = sample_cursor

    speech_ended = VADUpdate(
        probability=0.1,
        speech_started_sample=None,
        speech_ended=SpeechSegment(
            start_sample=90_240,
            end_sample=90_880,
            valid=True,
            too_long=False,
        ),
        active_start_sample=None,
        decision_reason="silence reached",
    )
    app = _app(
        [_wake_event(90_560)],
        vad_updates={90_880: [speech_ended]},
    )
    app.debug = True
    app.stop_detector = SimpleNamespace(sample_cursor=320)
    app.stop_audio_pipeline = FakeStopPipeline()
    app.stop_latched = True
    app.audio.input_sample_cursor = 90_240
    app.audio.queued_frames = 3
    commands = queue.Queue()
    commands.put("release")

    assert not app._poll_stop_controls(commands)

    assert app.stop_audio_pipeline.reset_cursors == [90_240]
    assert app.vad.sample_cursor == 90_240
    assert app.next_sample == 90_240
    assert app.audio.queued_frames == 0
    assert app.buffer.oldest_sample is None

    app._handle_frame(np.zeros(320, dtype=np.int16))
    app._handle_frame(np.zeros(320, dtype=np.int16))

    assert app.machine.state == VoiceState.TRANSCRIBING
    assert app.buffer.oldest_sample == 90_240
    assert app.vad.sample_cursor == 90_880

    session_id = app.machine.session_id
    assert session_id is not None
    app._handle_response(
        _STTResponse(
            session_id=session_id,
            result=TranscriptionResult("물 반만 따라 줘", 0.1),
            error=None,
            worker_queue_wait_seconds=0.01,
            stt_api_call_seconds=0.1,
            completed_at=2.0,
            session_started_at=1.0,
        )
    )

    assert app.machine.state == VoiceState.IDLE
    output = capsys.readouterr().out
    assert "[RESULT] 물 반만 따라 줘" in output
    assert (
        "[STOP AUDIO] intentional discard while latched: "
        "samples=53120 duration=3.320s"
    ) in output


def test_repeated_release_advances_stop_and_command_audio_cursors():
    class FakeStopPipeline:
        sample_cursor = 320

        def __init__(self):
            self.reset_cursors = []

        def reset(self, sample_cursor=None):
            self.reset_cursors.append(sample_cursor)
            if sample_cursor is not None:
                self.sample_cursor = sample_cursor

    app = _app()
    app.stop_detector = SimpleNamespace(sample_cursor=320)
    app.stop_audio_pipeline = FakeStopPipeline()

    for next_sample in (90_240, 120_000):
        app.stop_latched = True
        app.audio.input_sample_cursor = next_sample
        app.audio.queued_frames = 2
        commands = queue.Queue()
        commands.put("release")

        assert not app._poll_stop_controls(commands)
        assert app.stop_audio_pipeline.sample_cursor == next_sample
        assert app.vad.sample_cursor == next_sample
        assert app.next_sample == next_sample
        assert app.audio.queued_frames == 0

    assert app.stop_audio_pipeline.reset_cursors == [90_240, 120_000]


def test_stop_detector_failure_is_reported_without_disabling_phase1(capsys):
    class FailingStopDetector:
        sample_cursor = 0

        def process_frame(self, *_args, **_kwargs):
            raise StopDetectorError("recognizer error")

    app = _app()
    app.stop_detector = FailingStopDetector()

    event_occurred = app._process_stop_frame(np.zeros(320, dtype=np.int16))
    app._handle_frame(np.zeros(320, dtype=np.int16))

    captured = capsys.readouterr()
    assert not event_occurred
    assert app.stop_detector is None
    assert app.stop_detector_error == "StopDetectorError"
    assert app.wake.calls == 1
    assert "continues without local stop protection" in captured.err
    assert any(entry[0] == "stop_detector_error" for entry in app.logger.entries)


def test_stop_test_cli_does_not_initialize_stt_or_api_client(monkeypatch):
    called = {}
    monkeypatch.setattr(
        main_module,
        "_load_config",
        lambda _path: {"stop": {"model_path": "/model", "operation": "idle"}},
    )
    monkeypatch.setattr(
        main_module,
        "test_stop_detector",
        lambda *args, **kwargs: called.setdefault("test_stop", True),
    )
    monkeypatch.setattr(
        main_module,
        "_make_stt_client",
        lambda *args, **kwargs: pytest.fail("stop-test must not initialize STT"),
    )

    result = main_module.main(["stop-test"])

    assert result == 0
    assert called["test_stop"]


def _intent_analysis(intent: Intent, **overrides) -> IntentAnalysis:
    values = {
        "intent": intent,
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
    values.update(overrides)
    return IntentAnalysis(**values)


def _llm_response(request_id, session_id, analysis, raw_text="네 명 식사 준비해 줘"):
    now = 4.0
    return LLMResponse(
        request_id=request_id,
        session_id=session_id,
        raw_text=raw_text,
        result=SimpleNamespace(
            normalized_text=raw_text,
            analysis=analysis,
            api_call_seconds=0.1,
        ),
        error=None,
        worker_queue_wait_seconds=0.01,
        llm_api_call_seconds=0.1,
        submitted_at=3.0,
        completed_at=now,
        session_started_at=1.0,
    )


def _submit_stt_result_for_llm(app):
    session_id = app.machine.begin_capture()
    app.machine.begin_transcription(session_id)
    app.session_started_at[session_id] = 1.0
    app._handle_response(
        _STTResponse(
            session_id=session_id,
            result=TranscriptionResult("식사를 두 명분 준비해 줘", 0.1),
            error=None,
            worker_queue_wait_seconds=0.01,
            stt_api_call_seconds=0.1,
            completed_at=2.0,
            session_started_at=1.0,
            wake_detected=True,
        )
    )
    return session_id


@pytest.mark.parametrize("pending_response", ["stt", "llm"])
def test_old_responses_stay_stale_after_voice_release(pending_response, capsys):
    app = _voice_release_app(
        [_wake_event(640), _wake_event(1280)],
        {
            640: [VADUpdate(0.9, 320, None, 320)],
            960: [VADUpdate(0.1, None, SpeechSegment(320, 960, True, False), None)],
        },
        ['{"partial": "stop"}', '{"partial": ""}', '{"partial": ""}', '{"partial": ""}'],
    )
    app.stop_latched = False
    app.stop_operation = "MOVING"
    app.llm_worker = FakeLLMWorker()
    app.command_validator = CommandValidator()
    if pending_response == "llm":
        old_session = _submit_stt_result_for_llm(app)
        response = _llm_response(
            app.active_llm_request_id,
            old_session,
            _intent_analysis(Intent.SET_TABLE, people_count=4),
        )
        handle_response = app._handle_llm_response
    else:
        old_session = app.machine.begin_capture()
        app.machine.begin_transcription(old_session)
        response = _STTResponse(
            session_id=old_session,
            result=TranscriptionResult("네 명 식사 준비해 줘", 0.1),
            error=None,
            worker_queue_wait_seconds=0.01,
            stt_api_call_seconds=0.1,
            completed_at=2.0,
            session_started_at=1.0,
        )
        handle_response = app._handle_response
    llm_requests = len(app.llm_worker.requests)
    frame = np.zeros(320, dtype=np.int16)

    app._handle_audio_frame(frame, 0)
    assert app.stop_latched
    assert app.machine.session_id is None
    app._handle_audio_frame(frame, 320)
    app._handle_audio_frame(frame, 640)
    assert not app.stop_latched
    assert app.machine.session_id is None
    app._handle_audio_frame(frame, 960)
    fresh_session = app.machine.session_id
    assert fresh_session is not None and fresh_session != old_session

    handle_response(response)

    assert app.machine.session_id == fresh_session
    assert app.machine.state == VoiceState.CAPTURING
    assert len(app.llm_worker.requests) == llm_requests
    assert app.active_llm_request_id is None
    assert "[VIRTUAL COMMAND]" not in capsys.readouterr().out


def test_stt_response_submits_llm_and_validates_without_robot_execution(capsys):
    app = _app()
    app.llm_worker = FakeLLMWorker()
    app.llm_model = "test-model"
    app.command_validator = CommandValidator()

    session_id = _submit_stt_result_for_llm(app)

    assert app.machine.state == VoiceState.PARSING
    assert app.machine.session_id == session_id
    request = app.llm_worker.requests[0]
    assert request.session_id == session_id
    assert request.raw_text == "식사를 두 명분 준비해 줘"

    app._handle_llm_response(
        _llm_response(
            request.request_id,
            session_id,
            _intent_analysis(Intent.SET_TABLE, people_count=2),
        )
    )

    output = capsys.readouterr().out
    assert app.machine.state == VoiceState.IDLE
    assert "[COMMAND VALIDATION] intent=SET_TABLE status=READY" in output
    assert "[VIRTUAL COMMAND]" in output
    assert "[ROBOT]" not in output
    assert any(entry[0] == "llm_complete" for entry in app.logger.entries)


def test_until_stop_clarification_logs_internal_safety_block(capsys):
    app = _app()
    app.llm_worker = FakeLLMWorker()
    app.llm_model = "test-model"
    app.command_validator = CommandValidator()
    session_id = _submit_stt_result_for_llm(app)

    app._handle_llm_response(
        _llm_response(
            app.active_llm_request_id,
            session_id,
            _intent_analysis(
                Intent.POUR,
                target_seats=[2],
                beverage=Beverage.WATER,
                pour_mode=PourMode.UNTIL_STOP,
            ),
            raw_text="2번 자리에 물 따라 줘",
        )
    )

    output = capsys.readouterr().out
    completion = next(
        fields
        for event, logged_session, fields in app.logger.entries
        if event == "llm_complete" and logged_session == session_id
    )
    assert app.machine.state == VoiceState.IDLE
    assert "safety_block_reason" in completion
    assert completion["safety_block_reason"].startswith("UNTIL_STOP 차단")
    assert "[SAFETY BLOCK]" in output
    assert "[VIRTUAL COMMAND]" not in output


def test_llm_queue_failure_recovers_session_to_idle(capsys):
    app = _app()
    app.llm_worker = FakeLLMWorker(fail_submit=True)
    app.llm_model = "test-model"
    session_id = app.machine.begin_capture()
    app.machine.begin_transcription(session_id)
    app.session_started_at[session_id] = 1.0

    app._handle_response(
        _STTResponse(
            session_id=session_id,
            result=TranscriptionResult("네 명 식사 준비해 줘", 0.1),
            error=None,
            worker_queue_wait_seconds=0.01,
            stt_api_call_seconds=0.1,
            completed_at=2.0,
            session_started_at=1.0,
            wake_detected=True,
        )
    )

    assert app.machine.state == VoiceState.IDLE
    assert app.machine.session_id is None
    assert any(
        entry[0] == "session_error" and entry[2]["error_type"] == "llm_queue"
        for entry in app.logger.entries
    )
    assert "LLM request queue is full" in capsys.readouterr().out


def test_llm_api_error_recovers_session_and_logs_category(capsys):
    app = _app()
    app.debug = True
    app.llm_worker = FakeLLMWorker()
    app.llm_model = "test-model"
    session_id = _submit_stt_result_for_llm(app)
    request = app.llm_worker.requests[0]
    response = _llm_response(
        request.request_id,
        session_id,
        _intent_analysis(Intent.UNKNOWN),
    )
    response = LLMResponse(
        **{
            **response.__dict__,
            "result": None,
            "error": LLMClientError(
                "model_access",
                "OpenAI 모델에 접근할 수 없습니다.",
                diagnostics=LLMErrorDiagnostics(
                    http_status_code=403,
                    error_type="invalid_request_error",
                    error_code="model_not_found",
                    api_message="model unavailable",
                    request_id="req_mock_403",
                    model="test-model",
                    api_kind="responses.parse",
                ),
            ),
        }
    )

    app._handle_llm_response(response)

    assert app.machine.state == VoiceState.IDLE
    assert any(
        entry[0] == "session_error"
        and entry[2]["llm_error_type"] == "model_access"
        for entry in app.logger.entries
    )
    output = capsys.readouterr().out
    assert "LLM model_access" in output
    assert '"http_status_code": 403' in output
    assert '"error_code": "model_not_found"' in output
    assert '"request_id": "req_mock_403"' in output


def test_local_stop_invalidates_pending_llm_response(capsys):
    app = _app()
    app.debug = True
    app.llm_worker = FakeLLMWorker()
    app.llm_model = "test-model"
    app.stop_operation = OperationState.MOVING.value
    session_id = _submit_stt_result_for_llm(app)
    request = app.llm_worker.requests[0]
    pending = _llm_response(
        request.request_id,
        session_id,
        _intent_analysis(Intent.SET_TABLE, people_count=4),
    )

    app._handle_stop_event(
        StopEvent(
            event_id="stop-during-llm",
            event_type=StopEventType.STOP,
            source="local_voice",
            recognized_text="멈춰",
            matched_phrase="멈춰",
            recognition_mode="partial",
            audio_sample_index=640,
            detected_monotonic_time=12.0,
            detection_latency_ms=0.0,
            operation_context=OperationState.MOVING.value,
            candidate_started_sample=320,
            speech_end_to_event_seconds=None,
            frame_processing_seconds=0.0001,
        )
    )
    app._handle_llm_response(pending)

    output = capsys.readouterr().out
    assert app.machine.state == VoiceState.IDLE
    assert app.stop_latched
    assert app.active_llm_request_id is None
    assert app.llm_late_response_count == 1
    assert "[LLM] Ignored stale response" in output
    assert not any(entry[0] == "llm_complete" for entry in app.logger.entries)


@pytest.mark.parametrize(
    ("operation", "expected_status", "expected_latch"),
    [
        (OperationState.IDLE.value, ValidationStatus.REJECT, False),
        (OperationState.POURING.value, ValidationStatus.READY, True),
    ],
)
def test_llm_stop_pour_requires_pouring_operation(
    operation,
    expected_status,
    expected_latch,
    capsys,
):
    app = _app()
    app.llm_worker = FakeLLMWorker()
    app.llm_model = "test-model"
    app.command_validator = CommandValidator()
    app.stop_operation = operation
    session_id = _submit_stt_result_for_llm(app)
    request = app.llm_worker.requests[0]
    app._handle_llm_response(
        _llm_response(
            request.request_id,
            session_id,
            _intent_analysis(Intent.STOP_POUR),
            raw_text="그만 따라줘",
        )
    )

    assert app.stop_latched is expected_latch
    assert app.machine.state == VoiceState.IDLE
    output = capsys.readouterr().out
    if expected_status == ValidationStatus.REJECT:
        assert "[COMMAND VALIDATION] intent=STOP_POUR status=REJECT" in output
    else:
        assert "[STOP EVENT] type=STOP_POUR" in output


def test_run_llm_cli_is_opt_in_and_validator_test_is_api_free(monkeypatch, capsys):
    parser = build_parser()
    assert parser.parse_args(["run"]).enable_llm is None
    assert parser.parse_args(["run", "--enable-llm"]).enable_llm is True
    assert parser.parse_args(["run", "--disable-llm"]).enable_llm is False

    monkeypatch.setattr(
        main_module,
        "LLMClient",
        lambda **kwargs: pytest.fail(
            "validator-test must not initialize LLM API",
            pytrace=bool(kwargs),
        ),
    )
    assert main_module.main(["validator-test"]) == 0
    output = capsys.readouterr().out
    assert "[USER INPUT] 두 명 식사 준비해 줘" in output
    assert "status=READY" in output

    captured = {}

    class FakeApplication:
        def __init__(self, _config, _device_index, **kwargs):
            captured.update(kwargs)

        def run(self):
            captured["run_called"] = True

    monkeypatch.setattr(main_module, "VoiceApplication", FakeApplication)
    assert main_module.main(["run", "--enable-llm"]) == 0
    assert captured["enable_llm"] is True
    assert captured["run_called"] is True


def test_llm_test_preserves_stdin_text_and_logs_raw_vs_normalized(monkeypatch, capsys):
    examples = [
        "1번 자리에 물 따라 줘",
        "2번 자리에 물 따라 줘",
        "3번 자리에 물 반만 따라 줘",
        "4번 자리에 포도주스 따라 줘",
        "4명 식사 준비해 줘",
        "1번과 3번 자리 준비해 줘",
        "30%만 따라 줘",
        "4분의 1만 따라 줘",
        "3번 자리에 물 150% 따라 줘",
        "자비스, 3번 자리에 물 반만 따라 줘",
    ]
    inputs = iter([*examples, "quit"])
    submitted = []

    class SpyParser:
        def parse(self, text):
            submitted.append(text)
            normalized = main_module.normalize_command_text(text)
            return SimpleNamespace(
                normalized_text=normalized,
                analysis=_intent_analysis(Intent.UNKNOWN),
                api_call_seconds=0.01,
            )

    monkeypatch.setattr(
        main_module,
        "_make_intent_parser",
        lambda _config: (SpyParser(), "mock-model", 10.0),
    )
    monkeypatch.setattr(
        main_module,
        "_make_command_validator",
        lambda _config: CommandValidator(),
    )
    monkeypatch.setattr("builtins.input", lambda _prompt: next(inputs))

    main_module.test_llm_text({}, debug=True)

    output = capsys.readouterr().out
    assert submitted == examples
    assert "[LLM INPUT] raw='3번 자리에 물 반만 따라 줘'" in output
    assert "[LLM INPUT] normalized='3번 자리에 물 반만 따라 줘'" in output


def test_stt_and_llm_load_the_same_dotenv_and_api_key_source(monkeypatch):
    config = _load_config(DEFAULT_CONFIG)
    loaded_paths = []
    client_keys = {}
    api_key = "test-key-not-printed"

    monkeypatch.setattr(
        main_module,
        "load_dotenv",
        lambda path: loaded_paths.append(path),
    )

    def fake_getenv(name, default=None):
        if name == "OPENAI_API_KEY":
            return api_key
        return default

    monkeypatch.setattr(main_module.os, "getenv", fake_getenv)
    monkeypatch.setattr(
        main_module,
        "STTClient",
        lambda **kwargs: client_keys.setdefault("stt", kwargs["api_key"]),
    )
    monkeypatch.setattr(
        main_module,
        "LLMClient",
        lambda **kwargs: client_keys.setdefault("llm", kwargs["api_key"]),
    )

    main_module._make_stt_client(config)
    main_module._make_intent_parser(config)

    assert loaded_paths == [
        main_module.PROJECT_ROOT / ".env",
        main_module.PROJECT_ROOT / ".env",
    ]
    assert client_keys == {"stt": api_key, "llm": api_key}


def _dialogue_app(intent, **fields):
    app = _app()
    app.llm_worker = FakeLLMWorker()
    app.command_validator = CommandValidator()
    session_id = _submit_stt_result_for_llm(app)
    app._handle_llm_response(_llm_response(
        app.active_llm_request_id, session_id, _intent_analysis(intent, **fields),
        raw_text={Intent.SET_TABLE: "식사 준비해 줘", Intent.POUR: "물 따라 줘",
                  Intent.CLEAR_TABLE: "식탁 정리해 줘"}[intent],
    ))
    return app


def _capture_dialogue_reply(app, text):
    start = app.next_sample
    app.vad.updates_by_call = {
        start + 320: [VADUpdate(0.9, start, None, start)],
        start + 640: [VADUpdate(0.1, None, SpeechSegment(start, start + 640, True, False), None)],
    }
    previous_calls = app.wake.calls
    for _ in range(2):
        app._handle_frame(np.zeros(320, dtype=np.int16))
    assert app.wake.calls == previous_calls
    request = app.worker.requests[-1]
    assert request.request_id
    assert not request.wake_detected
    return _STTResponse(
        session_id=request.session_id, request_id=request.request_id,
        result=TranscriptionResult(text, 0.1), error=None, worker_queue_wait_seconds=0,
        stt_api_call_seconds=0.1, completed_at=3.0, session_started_at=1.0, wake_detected=False,
    )


def _reply_dialogue(app, text, intent, **fields):
    stt = _capture_dialogue_reply(app, text)
    app._handle_response(stt)
    assert app.machine.state == VoiceState.PARSING
    result = _llm_response(app.active_llm_request_id, stt.session_id,
                           _intent_analysis(intent, **fields), raw_text=text)
    app._handle_llm_response(result)
    return result


def _virtual_commands(output):
    import json

    return [json.loads(line.removeprefix("[VIRTUAL COMMAND] "))
            for line in output.splitlines() if line.startswith("[VIRTUAL COMMAND] ")]


@pytest.mark.parametrize("text, fields", [("두 명", {"people_count": 2}),
                                          ("1번과 2번", {"target_seats": [1, 2]})])
def test_table_dialogue_recaptures_and_preserves_command(text, fields, capsys):
    app = _dialogue_app(Intent.SET_TABLE)
    assert app.machine.state == VoiceState.WAITING_CLARIFICATION
    pending = app.machine.pending_dialogue.command
    _reply_dialogue(app, text, Intent.PROVIDE_INFO, **fields)
    output = capsys.readouterr().out
    cmd, = _virtual_commands(output)
    assert '"event": "ASK_PEOPLE_OR_SEATS"' in output
    assert '"event": "COMMAND_READY"' in output
    assert cmd["raw_text"] == "식사 준비해 줘"
    assert (cmd["command_id"], cmd["session_id"]) == (pending.command_id, pending.session_id)
    assert all(cmd[key] == value for key, value in fields.items())
    assert app.machine.state == VoiceState.IDLE and app.machine.pending_dialogue is None


def test_pour_dialogue_multiturn_and_duplicate_approval(capsys):
    app = _dialogue_app(Intent.POUR, beverage=Beverage.WATER, ambiguous=True)
    pending = app.machine.pending_dialogue.command
    _reply_dialogue(app, "2번", Intent.PROVIDE_INFO, target_seats=[2])
    assert app.machine.pending_dialogue.command.target_seats == (2,)
    _reply_dialogue(app, "반만", Intent.PROVIDE_INFO, target_ratio=0.5)
    assert app.machine.state == VoiceState.WAITING_CONFIRMATION
    approval = _reply_dialogue(app, "네.", Intent.CONFIRM, confirmation=True)
    app._handle_llm_response(approval)
    output = capsys.readouterr().out
    assert all(f'"event": "{event}"' in output for event in ("ASK_SEAT", "ASK_LEVEL", "CONFIRM_POUR"))
    cmd, = _virtual_commands(output)
    assert cmd["command_id"] == cmd["related_command_id"] == pending.command_id
    assert (cmd["session_id"], cmd["beverage"], cmd["target_seats"], cmd["target_ratio"]) == (
        pending.session_id, "WATER", [2], 0.5,
    )
    assert cmd["confirmation"] and not cmd["requires_confirmation"]
    assert app.machine.state == VoiceState.IDLE


@pytest.mark.parametrize("intent, text, value, notice", [
    (Intent.CONFIRM, "네", True, "COMMAND_READY"),
    (Intent.DENY, "아니요", False, "CONFIRMATION_DENIED"),
    (Intent.CANCEL, "취소해 줘", None, "COMMAND_CANCELLED"),
])
def test_clear_table_approval_denial_and_cancel(intent, text, value, notice, capsys):
    app = _dialogue_app(Intent.CLEAR_TABLE)
    _reply_dialogue(app, text, intent, confirmation=value)
    output = capsys.readouterr().out
    assert '"event": "CONFIRM_MEAL_COMPLETE"' in output
    assert f'"event": "{notice}"' in output
    assert len(_virtual_commands(output)) == int(intent == Intent.CONFIRM)
    assert app.machine.state == VoiceState.IDLE and app.machine.pending_dialogue is None


def test_cancel_or_timeout_ends_pending_question(capsys):
    app = _dialogue_app(Intent.SET_TABLE)
    _reply_dialogue(app, "취소", Intent.CANCEL)
    assert app.machine.pending_dialogue is None
    assert '"event": "COMMAND_CANCELLED"' in capsys.readouterr().out
    app = _dialogue_app(Intent.SET_TABLE)
    pending = app.machine.pending_dialogue
    assert not app._expire_dialogue(pending.deadline - 0.01)
    assert app._expire_dialogue(pending.deadline)
    assert app.machine.state == VoiceState.IDLE and app.machine.pending_dialogue is None
    assert '"event": "DIALOGUE_TIMEOUT"' in capsys.readouterr().out


@pytest.mark.parametrize("fields", [{"people_count": 5}, {"target_seats": [1, 5]}])
def test_dialogue_does_not_admit_out_of_range_fields(fields, capsys):
    app = _dialogue_app(Intent.SET_TABLE)
    _reply_dialogue(app, "범위 초과 응답", Intent.PROVIDE_INFO, **fields)
    output = capsys.readouterr().out
    assert '"event": "COMMAND_REJECTED"' in output and not _virtual_commands(output)


def test_dialogue_rejects_other_intents_unasked_fields_and_cross_session(capsys):
    app = _dialogue_app(Intent.POUR, beverage=Beverage.WATER)
    pending = app.machine.pending_dialogue
    _reply_dialogue(app, "식탁 정리해 줘", Intent.CLEAR_TABLE)
    assert app.machine.pending_dialogue == pending
    _reply_dialogue(app, "2번과 오렌지주스", Intent.PROVIDE_INFO,
                    target_seats=[2], beverage=Beverage.WATER)
    assert app.machine.pending_dialogue == pending
    stt = _capture_dialogue_reply(app, "2번")
    app._handle_response(stt)
    request_id = app.active_llm_request_id
    app._handle_llm_response(_llm_response(
        request_id, "other-session", _intent_analysis(Intent.PROVIDE_INFO, target_seats=[2]),
    ))
    assert app.machine.pending_dialogue == pending and app.machine.state == VoiceState.PARSING
    app._handle_llm_response(_llm_response(
        request_id, stt.session_id, _intent_analysis(Intent.PROVIDE_INFO, target_seats=[2]),
    ))
    new_stt = _capture_dialogue_reply(app, "반만")
    app._handle_response(stt)  # Same session, previous STT turn.
    assert app.machine.state == VoiceState.TRANSCRIBING
    app._handle_response(new_stt)
    assert app.machine.state == VoiceState.PARSING
    assert not _virtual_commands(capsys.readouterr().out)


def test_approval_revalidates_current_state_and_requires_literal_affirmation(capsys):
    app = _dialogue_app(Intent.CLEAR_TABLE)
    pending = app.machine.pending_dialogue
    _reply_dialogue(app, "네, 대신 물 따라 줘", Intent.CONFIRM, confirmation=True)
    assert app.machine.pending_dialogue == pending
    app.stop_operation = "MOVING"
    _reply_dialogue(app, "네", Intent.CONFIRM, confirmation=True)
    output = capsys.readouterr().out
    assert '"event": "COMMAND_REJECTED"' in output
    assert not _virtual_commands(output)
    assert app.machine.state == VoiceState.IDLE


@pytest.mark.parametrize("phase", ["waiting", "stt", "llm"])
def test_stop_invalidates_pending_dialogue_and_worker_replies(phase, capsys):
    app = _dialogue_app(Intent.CLEAR_TABLE)
    session = app.machine.session_id
    stt = _capture_dialogue_reply(app, "네") if phase != "waiting" else None
    llm = None
    if phase == "llm":
        app._handle_response(stt)
        llm = _llm_response(app.active_llm_request_id, session,
                            _intent_analysis(Intent.CONFIRM, confirmation=True), raw_text="네")
    app._handle_stop_event(StopEvent(
        event_id="mock", event_type=StopEventType.STOP, source="local_voice",
        recognized_text="stop", matched_phrase="stop", recognition_mode="final",
        audio_sample_index=app.next_sample, detected_monotonic_time=1,
        detection_latency_ms=0, operation_context="IDLE", candidate_started_sample=None,
        speech_end_to_event_seconds=None, frame_processing_seconds=0,
    ))
    assert app.stop_latched
    assert app.machine.session_id is None and app.machine.pending_dialogue is None
    app.llm_enabled = True
    assert app._release_mock_stop(source="terminal")
    if stt is not None:
        app._handle_response(stt)
    if llm is not None:
        app._handle_llm_response(llm)
    assert app.machine.state == VoiceState.IDLE and not _virtual_commands(capsys.readouterr().out)


def test_timed_out_answer_cannot_approve_a_command(capsys):
    app = _dialogue_app(Intent.CLEAR_TABLE)
    stt = _capture_dialogue_reply(app, "네")
    app._handle_response(stt)
    late = _llm_response(app.active_llm_request_id, stt.session_id,
                         _intent_analysis(Intent.CONFIRM, confirmation=True), raw_text="네")
    assert app._expire_dialogue(app.machine.pending_dialogue.deadline)
    app._handle_llm_response(late)
    output = capsys.readouterr().out
    assert '"event": "DIALOGUE_TIMEOUT"' in output and not _virtual_commands(output)
    assert app.machine.state == VoiceState.IDLE


def test_missing_beverage_then_invalid_pour_level_is_rejected(capsys):
    app = _dialogue_app(Intent.POUR, target_seats=[2])
    pending = app.machine.pending_dialogue
    _reply_dialogue(app, "포도주스요", Intent.PROVIDE_INFO, beverage=Beverage.WATER)
    assert app.machine.pending_dialogue == pending
    _reply_dialogue(app, "물이요", Intent.PROVIDE_INFO, beverage=Beverage.WATER)
    _reply_dialogue(app, "150%", Intent.PROVIDE_INFO, target_ratio=1.5)
    output = capsys.readouterr().out
    assert all(f'"event": "{event}"' in output for event in ("ASK_BEVERAGE", "ASK_LEVEL", "COMMAND_REJECTED"))
    assert not _virtual_commands(output) and app.machine.state == VoiceState.IDLE


def test_level_reply_cannot_switch_to_until_stop(capsys):
    app = _dialogue_app(Intent.POUR, target_seats=[2], beverage=Beverage.WATER)
    pending = app.machine.pending_dialogue
    _reply_dialogue(app, "그만하라고 할 때까지", Intent.PROVIDE_INFO, pour_mode=PourMode.UNTIL_STOP)
    assert app.machine.pending_dialogue == pending
    assert not _virtual_commands(capsys.readouterr().out)


def test_specific_seat_clear_is_not_promoted_to_whole_table(capsys):
    app = _dialogue_app(Intent.CLEAR_TABLE, target_seats=[2])
    output = capsys.readouterr().out
    assert '"event": "COMMAND_REJECTED"' in output
    assert not _virtual_commands(output) and app.machine.pending_dialogue is None


@pytest.mark.parametrize("state", ["IDLE", "STOPPED"])
def test_old_wake_text_never_opens_capture_or_voice_release(state):
    from voice_core.wake_detector import WakeWordDetector

    recognizer = Mock()
    recognizer.AcceptWaveform.return_value = False
    recognizer.PartialResult.return_value = '{"partial": "hello rocky"}'
    app = _voice_release_app([], {320: [VADUpdate(0.9, 0, None, 0)]})
    app.wake = WakeWordDetector("/unused", recognizer=recognizer, wake_phrase=ENGLISH_WAKE_PHRASE)
    app.stop_operation = state
    app.stop_latched = state == "STOPPED"
    for start in range(0, 16000, 320):
        app._handle_audio_frame(np.zeros(320, dtype=np.int16), start)
    assert app.machine.state == VoiceState.IDLE
    assert not app.worker.requests and not app._voice_release_pending
    assert app.stop_latched == (state == "STOPPED")


@pytest.mark.parametrize("intent,phrase,fields,expected", [
    (Intent.SET_TABLE, "두 명 식사 준비해 줘", {"people_count": 2}, "status=READY"),
    (Intent.POUR, "2번 자리에 물 반만 따라 줘",
     {"target_seats": [2], "beverage": Beverage.WATER, "target_ratio": .5, "pour_mode": PourMode.TARGET_LEVEL},
     "status=CONFIRM_REQUIRED"),
])
def test_jarvis_continuous_commands_reach_validation(intent, phrase, fields, expected, capsys):
    app = _app()
    app.command_validator = CommandValidator()
    app.llm_worker = FakeLLMWorker()
    session = app.machine.begin_capture()
    app.machine.begin_transcription(session)
    app._handle_response(_STTResponse(
        session_id=session, result=TranscriptionResult(f"자비스, {phrase}", .1), error=None,
        worker_queue_wait_seconds=0, stt_api_call_seconds=.1, completed_at=1, session_started_at=0,
        wake_detected=True,
    ))
    request, = app.llm_worker.requests
    assert request.raw_text == phrase
    app._handle_llm_response(_llm_response(request.request_id, session, _intent_analysis(intent, **fields), phrase))
    output = capsys.readouterr().out
    assert expected in output
    if intent == Intent.SET_TABLE:
        assert _virtual_commands(output)[0]["people_count"] == 2
    else:
        assert app.machine.state == VoiceState.WAITING_CONFIRMATION
        assert app.machine.pending_dialogue.command.target_ratio == .5


def test_wake_timing_uses_unpadded_vad_span_and_kws_candidate():
    from voice_core.state_machine import WakeTiming

    app = _app(
        [None] * 19 + [_wake_event(1280)],
        {
            320: [VADUpdate(.9, 0, None, 0)],
            11520: [VADUpdate(.1, None, SpeechSegment(0, 10880, True, False), None,
                              speech_duration_seconds=.48)],
        },
    )
    for _ in range(36):
        app._handle_frame(np.ones(320, dtype=np.int16))
    request, = app.worker.requests
    assert request.wake_timing == WakeTiming(1280, 6400, 0, 7680, 16000)
    assert request.wake_timing.post_confirmation_ms == 80
    assert request.pcm.size == 10880 - (1280 - app.kws_pre_roll_samples)


def test_real_performance_logger_does_not_abort_overflow_recovery(tmp_path):
    import json
    from voice_core.performance_logger import PerformanceLogger

    app = _voice_release_app([_wake_event(320)], {})
    app.stop_latched = False
    app.stop_operation = "IDLE"
    app.logger = PerformanceLogger(tmp_path / "performance.jsonl")
    session = app.machine.begin_capture()
    app.session_started_at[session] = 0
    app.audio.input_overflow_count = 1
    app.audio.last_input_overflow = (320, 12.5)
    app.audio.overflowed.set()
    app.audio.clear_overflow = app.audio.overflowed.clear
    app._abort_for_overflow()
    assert not app.audio.overflowed.is_set()
    assert app.machine.state == VoiceState.IDLE and app.machine.session_id is None
    app.stop_detector._recognizer.Reset.assert_called()
    event = next(row for row in map(json.loads, app.logger.path.read_text().splitlines())
                 if row["event"] == "audio_overflow")
    assert event["input_overflow"] == 1 and event["last_input_overflow"] == [320, 12.5]
    app._handle_audio_frame(np.zeros(320, dtype=np.int16), 0)
    assert app.machine.state == VoiceState.CAPTURING and app.machine.session_id != session


def test_short_first_command_retries_until_original_deadline(monkeypatch):
    import main

    app = _app()
    session = app.machine.begin_capture()
    app.machine.begin_transcription(session)
    app.machine.complete_transcription(session, "자비스", now=10, wake_detected=True)
    for current_time in (11, 13, 15):
        monkeypatch.setattr(main.time, "monotonic", lambda: current_time)
        start = app.next_sample
        app._handle_frame(np.zeros(320, dtype=np.int16))
        app._start_capture(start, start + 320, False)
        app._submit_transcription(SpeechSegment(start, start + 320, False, False))
        if current_time < 15:
            assert app.machine.state == VoiceState.WAITING_COMMAND
            assert app.machine.session_id == session and app.machine.waiting_deadline == 15
        else:
            assert app.machine.state == VoiceState.IDLE and app.machine.session_id is None
    assert not app.worker.requests


def test_waiting_command_rechecks_audio_for_independent_repeat():
    from voice_core.state_machine import WakeTiming

    app = _app([None] * 25 + [_wake_event(3200)], {
        320: [VADUpdate(.9, 0, None, 0)],
        11520: [VADUpdate(.1, None, SpeechSegment(0, 10880, True, False), None,
                          speech_duration_seconds=.48)],
    })
    session = app.machine.begin_capture()
    app.machine.begin_transcription(session)
    app.machine.complete_transcription(session, "자비스", wake_detected=True, now=1)
    for _ in range(36):
        app._handle_frame(np.zeros(320, dtype=np.int16))
    request, = app.worker.requests
    assert request.wake_detected and request.wake_timing == WakeTiming(3200, 8320, 0, 7680, 16000)
    assert app.machine.waiting_deadline == 6


def test_experimental_stop_beats_pending_command_result_and_rearms_audio():
    app = _app()
    session = app.machine.begin_capture()
    app.machine.begin_transcription(session)
    experiment = Mock()
    experiment.pending = True
    experiment.sample_cursor = 320
    app.stop_detector = app.stop_audio_pipeline = app._korean_stop = experiment
    app.audio.read_queued_frame_with_index = Mock(side_effect=queue.Empty)
    experiment.poll.return_value = None
    assert not app._ready_for_voice_response()
    experiment.pending = False
    experiment.poll.return_value = StopEvent(
        "experimental", StopEventType.STOP, "local_whisper_experimental",
        "정지 정지 정지", "정지 정지 정지", "strict-final", 320, 1.0, 0,
        "IDLE", None, .8, .3,
    )
    assert app._ready_for_voice_response()
    assert app.stop_latched and app.stop_operation == "STOPPED"
    assert app.machine.state == VoiceState.IDLE
    assert app.machine.session_id is None
    assert app.machine.complete_transcription(session, "세 명").status.value == "STALE"
    app.audio.input_sample_cursor = 640
    assert app._release_mock_stop(source="terminal")
    experiment.reset.assert_called_once_with(sample_cursor=640)
    assert app.machine.state == VoiceState.IDLE and not app.stop_latched
    assert app.next_sample == 640
    assert app.wake.calls == 0


def test_experimental_stop_prioritizes_latch_over_queued_release():
    app = _app()
    app._korean_stop = app.stop_detector = Mock(sample_cursor=320)
    commands = queue.Queue()
    commands.put("release")
    app._korean_stop.poll.return_value = StopEvent(
        "stop", StopEventType.STOP, "local_whisper_experimental", "정지 정지 정지",
        "정지 정지 정지", "strict-final", 320, 1, 0, "IDLE", None, 1, .2,
    )
    assert not app._poll_stop_controls(commands)
    assert app.stop_latched and app.stop_operation == "STOPPED"
    app.stop_detector.reset.assert_not_called()
    commands.put("release")
    assert not app._poll_stop_controls(commands)
    assert not app.stop_latched and app.stop_operation == "IDLE"


def test_mock_pour_stop_returns_container_before_accepting_new_task(capsys):
    from voice_core.mock_workflow import MockWorkflow

    app = _app()
    app.stop_detector = Mock(sample_cursor=0)
    app._korean_stop = Mock()
    app.mock_workflow = MockWorkflow()
    task = SimpleNamespace(command_id="first", intent=Intent.POUR, validation_status=ValidationStatus.READY)
    app.stop_operation = app.mock_workflow.start(task, app.stop_operation, app.stop_latched)
    assert app.stop_operation == "POURING"
    assert app.mock_workflow.start(task, app.stop_operation, app.stop_latched) is None
    app._handle_stop_event(StopEvent(
        "stop", StopEventType.STOP_POUR, "local_whisper_experimental",
        "그만 따라", "그만 따라", "strict-final", 0, 1, 0, "POURING", None, .8, .3,
    ))
    assert app.mock_workflow.active is task and not app.stop_latched
    assert app.mock_workflow.returning == "CONTAINER" and app.stop_operation == "MOVING"
    app._korean_stop.reset.assert_called_once_with()
    commands = queue.Queue()
    commands.put("release")
    assert not app._poll_stop_controls(commands)
    assert app.mock_workflow.returning == "CONTAINER"
    commands.put("complete")
    assert not app._poll_stop_controls(commands)
    assert app.mock_workflow.active is None and not app.stop_latched
    new_task = SimpleNamespace(command_id="second", intent=Intent.SET_TABLE,
                               validation_status=ValidationStatus.READY)
    app.stop_operation = app.mock_workflow.start(new_task, app.stop_operation, app.stop_latched)
    assert app.stop_operation == "MOVING"
    commands = queue.Queue()
    commands.put("complete")
    assert not app._poll_stop_controls(commands)
    assert app.stop_operation == "IDLE" and app.mock_workflow.active is None
    text = capsys.readouterr().out
    assert '"event": "POUR_UPRIGHT", "command_id": "first"' in text
    assert '"event": "POUR_ENDED_EARLY", "command_id": "first"' in text
    assert "ARRIVED_CONTAINER" in text
    assert '"event": "COMPLETED", "command_id": "second"' in text


def test_mock_workflow_repeated_stop_home_arrival_rebases_without_resuming():
    from voice_core.mock_workflow import MockWorkflow

    app = _app()
    app.stop_detector = Mock(sample_cursor=0)
    app.mock_workflow = MockWorkflow()
    for index in range(100):
        command = SimpleNamespace(command_id=f"task-{index}", intent=Intent.SET_TABLE,
                                  validation_status=ValidationStatus.READY)
        app.stop_operation = app.mock_workflow.start(command, app.stop_operation, app.stop_latched)
        sample = (index + 1) * 320
        app.audio.input_sample_cursor = sample
        app._handle_stop_event(StopEvent(
            f"stop-{index}", StopEventType.STOP, "local_voice", "stop", "stop",
            "stable", sample, index, 0, "MOVING", None, None, 0,
        ))
        assert not app.stop_latched and app.mock_workflow.active is None
        assert app.mock_workflow.returning == "HOME" and app.stop_operation == "MOVING"
        assert app.mock_workflow.start(command, app.stop_operation, app.stop_latched) is None
        commands = queue.Queue()
        commands.put("complete")
        assert not app._poll_stop_controls(commands)
        assert app.stop_operation == "IDLE" and app.mock_workflow.returning is None
        assert app.next_sample == sample and app.vad.sample_cursor == sample
        assert app.machine.state == VoiceState.IDLE
        assert app.mock_workflow.active is None
    assert app.wake.calls == 0


def test_clarification_started_before_timeout_can_finish_processing():
    app = _dialogue_app(Intent.SET_TABLE)
    original_deadline = app.machine.pending_dialogue.deadline
    stt = _capture_dialogue_reply(app, "세 명")
    pending = app.machine.pending_dialogue
    assert pending.deadline == original_deadline
    assert not app._expire_dialogue(original_deadline)
    app._handle_response(stt)
    assert not app._expire_dialogue(original_deadline)
    assert app._expire_dialogue(pending.inflight_until)


def test_exact_local_clarification_uses_existing_validator_without_api(capsys):
    app = _dialogue_app(Intent.SET_TABLE)
    app.local_clarification = True
    initial_requests = len(app.llm_worker.requests)
    app._handle_response(_capture_dialogue_reply(app, "두 명."))
    result = app.llm_worker.responses.get_nowait()
    assert result.source == "local_clarification"
    assert len(app.llm_worker.requests) == initial_requests
    app._handle_llm_response(result)
    assert _virtual_commands(capsys.readouterr().out)[0]["people_count"] == 2


@pytest.mark.parametrize("text", ["세 명 말고 두 명", "3-명", "네"])
def test_local_clarification_leaves_ambiguous_and_approval_text_to_existing_path(text):
    from voice_core.dialogue import exact_clarification

    pending = _dialogue_app(Intent.SET_TABLE).machine.pending_dialogue
    assert exact_clarification(pending, text) is None
    confirmation = _dialogue_app(Intent.CLEAR_TABLE).machine.pending_dialogue
    assert exact_clarification(confirmation, "3명") is None


def test_quitting_mock_run_reports_unfinished_task_without_completion(capsys):
    from voice_core.mock_workflow import MockWorkflow

    app = _app()
    app.mock_workflow = MockWorkflow()
    task = SimpleNamespace(command_id="pour", intent=Intent.POUR,
                           validation_status=ValidationStatus.READY)
    app.stop_operation = app.mock_workflow.start(task, "IDLE", False)
    controls = queue.Queue()
    controls.put("quit")
    assert app._poll_stop_controls(controls)
    output = capsys.readouterr().out
    assert '"event": "UNFINISHED_AT_EXIT"' in output
    assert '"event": "COMPLETED"' not in output


def test_short_confirmation_keeps_original_deadline_without_approving(capsys):
    app = _dialogue_app(Intent.POUR, target_seats=[2], beverage=Beverage.WATER,
                        target_ratio=.5, pour_mode=PourMode.TARGET_LEVEL)
    pending = app.machine.pending_dialogue
    assert app.machine.state == VoiceState.WAITING_CONFIRMATION
    app.machine.begin_capture()
    app.capture_start_sample = 1046080
    submitted = len(app.worker.requests)
    app._submit_transcription(SpeechSegment(1046080, 1054016, False, False))
    assert app.machine.state == VoiceState.WAITING_CONFIRMATION
    assert app.machine.pending_dialogue == pending
    assert len(app.worker.requests) == submitted
    assert not _virtual_commands(capsys.readouterr().out)
    _reply_dialogue(app, "네", Intent.CONFIRM, confirmation=True)
    assert _virtual_commands(capsys.readouterr().out)[0]["confirmation"] is True


def test_short_dialogue_trace_is_diagnostic_only(capsys):
    app = _dialogue_app(Intent.CLEAR_TABLE)
    app.trace_short_dialogue = True
    app.machine.begin_capture()
    app.capture_start_sample = 1950400
    app._submit_transcription(SpeechSegment(1950400, 1955648, False, False),
                              voiced_duration_seconds=.128)
    output = capsys.readouterr().out
    assert '"disposition": "discarded"' in output
    assert '"capture_start": 1950400' in output
    assert not app.worker.requests and not _virtual_commands(output)
    assert app.machine.state == VoiceState.WAITING_CONFIRMATION


def test_exact_seat_with_noun_skips_only_matching_clarification():
    from voice_core.dialogue import exact_clarification

    app = _dialogue_app(Intent.POUR, beverage=Beverage.WATER)
    pending = app.machine.pending_dialogue
    assert exact_clarification(pending, "2번 자리.").target_seats == [2]
    for text in ("2번자리에 따라줘.", "2번 자리에 따라 줘.", "2번 자리에 따라 주세요", "2번 자리에 따라서"):
        assert exact_clarification(pending, text).target_seats == [2]
    assert exact_clarification(pending, "2번 자리에 따라 주지 마.") is None
    assert exact_clarification(pending, "2번 자리에 물을 따라 줘.").target_seats == [2]
    assert exact_clarification(pending, "2번 자리에 따라 줘, 아니 3번.") is None
    assert exact_clarification(pending, "2번 자리 말고") is None
    assert exact_clarification(pending, "2번 자리 아니요") is None


def test_isolated_short_reply_injects_question_without_submitting_speech():
    app = _app()
    app.config = _load_config(DEFAULT_CONFIG)
    app.mock_test = "short-reply"
    app._init_short_reply_test()
    assert app.machine.state == VoiceState.WAITING_CONFIRMATION
    assert app.machine.pending_dialogue.command.source == "mock_test_injected"
    app.machine.begin_capture()
    app.capture_start_sample = 0
    app._submit_transcription(SpeechSegment(0, 640, True, False))
    assert not app.worker.requests
    assert app.machine.state == VoiceState.WAITING_CONFIRMATION


def test_isolated_tts_stop_probe_requests_only_test_announcement(capsys):
    app = _app()
    app.mock_test = "tts-stop"
    app._speak = Mock()
    commands = queue.Queue()
    commands.put("attempt")
    commands.put("probe")
    assert not app._poll_stop_controls(commands)
    assert "[MOCK TEST ATTEMPT] mode=tts-stop state=IDLE" in capsys.readouterr().out
    app._speak.assert_called_once()
    assert app._speak.call_args.args[1] == "MOCK_TEST_TTS"


def test_ready_command_accepts_another_without_wake_with_new_input_budget(monkeypatch):
    app = _app()
    app.llm_worker = FakeLLMWorker()
    app.llm_model = "test-model"
    app.command_validator = CommandValidator()
    app.machine.continuous_command_seconds = 10
    app.machine.start_command_window(10.0)
    monkeypatch.setattr(main_module.time, "monotonic", lambda: 13.0)

    first_id = _submit_stt_result_for_llm(app)
    request = app.llm_worker.requests[0]
    app._handle_llm_response(_llm_response(
        request.request_id, first_id, _intent_analysis(Intent.SET_TABLE, people_count=2),
    ))
    second_id = app.machine.session_id
    assert second_id is not None and second_id != first_id
    assert app.machine.state == VoiceState.WAITING_COMMAND
    assert app.machine.waiting_deadline == 23.0

    assert app.machine.begin_capture() == second_id
    assert app.machine.begin_transcription(second_id)
    app.session_started_at[second_id] = 13.0
    app._handle_response(_STTResponse(
        session_id=second_id, result=TranscriptionResult("휴지 가져와", 0.1),
        error=None, worker_queue_wait_seconds=0.01, stt_api_call_seconds=0.1,
        completed_at=14.0, session_started_at=13.0, wake_detected=False,
    ))
    second_request = app.llm_worker.requests[1]
    assert second_request.raw_text == "휴지 가져와"
    app._handle_llm_response(_llm_response(
        second_request.request_id, second_id, _intent_analysis(Intent.FETCH_TISSUE),
        raw_text="휴지 가져와",
    ))
    assert app.machine.waiting_deadline == 23.0
    assert app._expire_follow_up(now=23.0)
    assert app.machine.continuous_deadline is None
    assert app.machine.state == VoiceState.IDLE


def test_stop_clears_continuous_window():
    app = _app()
    app.llm_enabled = True
    app.machine.continuous_command_seconds = 10
    app.machine.start_command_window(10.0)
    assert app.machine.wait_for_next_command(11.0) is not None
    app._handle_stop_event(StopEvent(
        event_id="stop", event_type=StopEventType.STOP, source="local_voice",
        recognized_text="stop", matched_phrase="stop", operation_context="IDLE",
        recognition_mode="stable", repeat_count=1, candidate_started_sample=0,
        audio_sample_index=320, detected_monotonic_time=12.0,
        detection_latency_ms=200.0, frame_processing_seconds=0.001,
        speech_end_to_event_seconds=None,
    ))
    assert app.stop_latched
    assert app._release_mock_stop(source="terminal")
    assert app.machine.state == VoiceState.IDLE
    assert app.machine.wait_for_next_command(13.0) is None


def test_tts_echo_and_queued_tail_never_reach_wake_or_capture():
    app = _app()
    app.tts = Mock()
    app.tts.blocked.side_effect = [True, False, False, False]
    app._tts_audio_blocked = False
    app._tts_skip_before = 0
    app._process_stop_frame = Mock(return_value=False)
    echo = np.full(320, 1200, dtype=np.int16)
    clean = np.full(320, 2400, dtype=np.int16)

    app._handle_audio_frame(echo, 0)
    app.audio.input_sample_cursor = 960
    app._handle_audio_frame(echo, 320)
    app._handle_audio_frame(echo, 640)

    assert app.wake.calls == 0
    assert app.buffer.oldest_sample is None
    assert not app.worker.requests
    assert app._process_stop_frame.call_count == 3

    app._handle_audio_frame(clean, 960)
    assert app.wake.calls == 1
    np.testing.assert_array_equal(app.buffer.get_samples(960, 1280), clean)


def test_ready_notice_starts_continuous_budget_only_when_tts_guard_opens(monkeypatch):
    app = _app()
    app.machine.continuous_command_seconds = 10
    app.machine.start_command_window(1.0)
    app.llm_worker = FakeLLMWorker()
    app.llm_model = "test-model"
    app.command_validator = CommandValidator()
    app.tts = Mock()
    app.tts.blocked.return_value = False
    app._tts_skip_before = 0
    app._tts_audio_blocked = False
    monkeypatch.setattr(main_module.time, "monotonic", lambda: 15.0)

    session_id = _submit_stt_result_for_llm(app)
    app._handle_llm_response(_llm_response(
        app.active_llm_request_id, session_id, _intent_analysis(Intent.SET_TABLE, people_count=2),
    ))
    assert app.machine.state == VoiceState.WAITING_COMMAND
    assert app.machine.waiting_deadline is None
    assert not app._expire_follow_up(now=100.0)

    monkeypatch.setattr(main_module.time, "monotonic", lambda: 28.0)
    pcm = np.zeros(320, dtype=np.int16)
    app._handle_audio_frame(pcm, 0)
    app._handle_audio_frame(pcm, 320)
    assert app.machine.waiting_started_at == 28.0
    assert app.machine.waiting_deadline == 38.0


def test_no_command_preserves_mock_work_and_does_not_renew_window(monkeypatch, capsys):
    from voice_core.mock_workflow import MockWorkflow

    app = _app()
    app.machine.continuous_command_seconds = 10
    app.machine.start_command_window(10.0)
    app.llm_worker = FakeLLMWorker()
    app.llm_model = "test-model"
    app.command_validator = CommandValidator()
    app.mock_workflow = MockWorkflow()
    active = SimpleNamespace(command_id="active", intent=Intent.POUR, validation_status=ValidationStatus.READY)
    app.stop_operation = app.mock_workflow.start(active, "IDLE", False)
    monkeypatch.setattr(main_module.time, "monotonic", lambda: 13.0)

    session_id = _submit_stt_result_for_llm(app)
    app._handle_llm_response(_llm_response(
        app.active_llm_request_id, session_id, _intent_analysis(Intent.NO_COMMAND),
        raw_text="컵이 예쁘네요",
    ))
    assert app.stop_operation == "POURING"
    assert app.mock_workflow.active is active
    assert any(event == "llm_complete" and fields["intent"] == "NO_COMMAND"
               for event, _, fields in app.logger.entries)
    assert app.machine.waiting_deadline == 20.0
    assert "[VIRTUAL COMMAND]" not in capsys.readouterr().out


def test_no_command_during_confirmation_keeps_question_and_deadline(capsys):
    app = _dialogue_app(Intent.CLEAR_TABLE)
    pending = app.machine.pending_dialogue
    assert pending is not None
    assert app.machine.state == VoiceState.WAITING_CONFIRMATION
    _reply_dialogue(app, "이 접시는 예쁘네요", Intent.NO_COMMAND)
    assert app.machine.state == VoiceState.WAITING_CONFIRMATION
    assert app.machine.pending_dialogue == pending
    assert "question=CONFIRM_MEAL_COMPLETE" in app.llm_worker.requests[-1].context
    assert _virtual_commands(capsys.readouterr().out) == []


def test_wake_retry_recovers_window_only_after_verified_command(monkeypatch):
    app = _app()
    app.machine.continuous_command_seconds = 10
    app.llm_worker = FakeLLMWorker()
    app.llm_model = "test-model"
    app.command_validator = CommandValidator()
    monkeypatch.setattr(main_module.time, "monotonic", lambda: 15.0)
    session_id = app.machine.begin_capture()
    app.session_started_at[session_id] = 13.0
    assert app.machine.begin_transcription(session_id)
    response = _STTResponse(
        session_id=session_id, result=TranscriptionResult("다비스", 0.1),
        error=None, worker_queue_wait_seconds=0, stt_api_call_seconds=0.1,
        completed_at=14.0, session_started_at=13.0, wake_detected=True,
        wake_timing=main_module.WakeTiming(608320, 613440, 604608, 611776, 16000),
    )
    app._handle_response(response)
    assert app.machine.state == VoiceState.WAITING_COMMAND
    assert app.machine.continuous_deadline is None
    assert app.machine.begin_capture() == session_id
    assert app.machine.begin_transcription(session_id)
    app._handle_response(replace(response, result=TranscriptionResult("휴지 가져다줘", 0.1),
                                 wake_detected=False, wake_timing=None))
    app._handle_llm_response(_llm_response(
        app.active_llm_request_id, session_id, _intent_analysis(Intent.FETCH_TISSUE),
    ))
    assert app.machine.state == VoiceState.WAITING_COMMAND
    assert app.machine.session_id != session_id
    assert app.machine.waiting_deadline == 25.0


def test_overflow_rebases_stop_and_general_to_same_atomic_capture_boundary():
    app = _app()
    app.stop_detector = Mock(sample_cursor=482240)
    app.stop_audio_pipeline = Mock(sample_cursor=482240)
    app.audio.input_sample_cursor = 483200  # callback can advance during reset
    app.audio.recover_overflow = Mock(return_value=482880)
    session_id = app.machine.begin_capture()
    assert app.machine.begin_transcription(session_id)

    app._abort_for_overflow()

    app.audio.recover_overflow.assert_called_once_with()
    app.stop_audio_pipeline.reset.assert_called_once_with(sample_cursor=482880)
    assert app.vad.sample_cursor == app.next_sample == 482880
    assert app.machine.session_id is None
    assert app.machine.state == VoiceState.IDLE


def test_repetitive_stt_cannot_create_clear_table_confirmation(capsys):
    app = _app()
    app.llm_worker = FakeLLMWorker()
    app.command_validator = CommandValidator()
    session_id = app.machine.begin_capture()
    assert app.machine.begin_transcription(session_id)
    app.session_started_at[session_id] = 1.0
    text = "식탁 정리, " * 44 + "식탁 정"
    app._handle_response(_STTResponse(
        session_id=session_id, result=TranscriptionResult(text, 0.1), error=None,
        worker_queue_wait_seconds=0.01, stt_api_call_seconds=0.1,
        completed_at=2.0, session_started_at=1.0, wake_detected=False,
    ))
    assert app.llm_worker.requests == []
    reply = app.llm_worker.responses.get_nowait()
    assert reply.source == "local_transcript_guard"
    assert reply.raw_text == text.strip()
    app._handle_llm_response(reply)
    assert app.machine.pending_dialogue is None
    assert _virtual_commands(capsys.readouterr().out) == []


def test_exact_level_reply_retains_original_command_and_requires_approval():
    app = _dialogue_app(Intent.POUR, beverage=Beverage.WATER, target_seats=[2])
    pending = app.machine.pending_dialogue
    assert pending.question.value == "ASK_LEVEL"
    app.local_clarification = True
    app._handle_response(_capture_dialogue_reply(app, "반만"))
    local_response = app.llm_worker.responses.get_nowait()
    assert local_response.source == "local_clarification"
    app._handle_llm_response(local_response)
    command = app.machine.pending_dialogue.command
    assert command.target_ratio == 0.5
    assert command.target_seats == (2,)
    assert command.command_id == pending.command.command_id
    assert app.machine.state == VoiceState.WAITING_CONFIRMATION


def test_exact_clarification_cannot_infer_ambiguous_or_negated_amount():
    from voice_core.dialogue import exact_clarification

    pending = _dialogue_app(Intent.POUR, beverage=Beverage.WATER, target_seats=[2]).machine.pending_dialogue
    for text in ("반만 따라", "50퍼센트 말고", "50", "조금만", "반 아니요", "네"):
        assert exact_clarification(pending, text) is None
    assert exact_clarification(pending, "50퍼센트").target_ratio == 0.5
    people = _dialogue_app(Intent.SET_TABLE).machine.pending_dialogue
    assert exact_clarification(people, "삼 명").people_count == 3
    assert exact_clarification(people, "다섯 명") is None


def test_command_test_listens_without_wake_and_reports_each_result_without_side_effects(capsys):
    app = _app()
    app.command_test = True
    app.wake = None
    app.llm_worker = FakeLLMWorker()
    app.command_validator = CommandValidator()
    app._speak = Mock()

    for index, (text, intent, expected_status) in enumerate([
        ("휴지 가져다줘", Intent.FETCH_TISSUE, "READY"),
        ("정지", Intent.STOP, "READY"),
        ("그릇 전부 치워 줘", Intent.CLEAR_TABLE, "CONFIRM_REQUIRED"),
        ("그릇이 예쁘네", Intent.NO_COMMAND, "REJECT"),
    ], start=1):
        start = app.next_sample
        app.vad.updates_by_call = {
            start + 320: [VADUpdate(.9, start, None, start)],
            start + 640: [VADUpdate(.1, None, SpeechSegment(start, start + 640, True, False), None)],
        }
        frame = np.full(320, 20, dtype=np.int16)
        app._handle_frame(frame)
        app._handle_frame(frame)
        assert len(app.worker.requests) == index
        request = app.worker.requests[-1]
        assert not request.wake_detected
        app._handle_response(_STTResponse(
            request.session_id, TranscriptionResult(text, .1), None, .01, .1, 2, 1,
            wake_detected=False,
        ))
        app._handle_llm_response(_llm_response(
            app.active_llm_request_id, request.session_id, _intent_analysis(intent), raw_text=text,
        ))
        output = capsys.readouterr().out
        assert f"[STT RAW] {text}" in output
        assert f'"intent": "{intent.value}"' in output
        assert f'"validation_status": "{expected_status}"' in output
        assert "[COMMAND TEST READY]" in output
        assert not _virtual_commands(output)
        assert app.machine.state == VoiceState.IDLE
        assert app.machine.pending_dialogue is None and not app.stop_latched

    app._speak.assert_not_called()


@pytest.mark.parametrize(("text", "candidate", "question"), [
    ("휴쥐 좀 가져다줘", Intent.FETCH_TISSUE, "CONFIRM_COMMAND"),
    ("물 떨어줘", Intent.POUR, "ASK_SEAT"),
    ("2번 그륵 옴겨줘", Intent.MOVE_OBJECT, "ASK_OBJECT"),
    ("그륵 셋팅해줘", Intent.SET_TABLE, "ASK_PEOPLE_OR_SEATS"),
    ("그륵 전부 치워줘", Intent.CLEAR_TABLE, "CONFIRM_MEAL_COMPLETE"),
    ("얼록 닥아줘", Intent.WIPE_TABLE, "ASK_LOCATION"),
    ("2번 그륵 선텍해줘", Intent.SELECT_OBJECT, "ASK_OBJECT"),
    ("2번 그륵 전부 치워줘", None, None),
    ("휴쥐 가져오지 마", None, None),
    ("휴쥐 가져다줘 그리고 얼록 닥아줘", None, None),
    ("포도주스 따라줘", None, None),
])
def test_uncertain_command_only_opens_confirmation_or_clarification(text, candidate, question, capsys):
    app = _app()
    app.confirm_general_commands = True
    app.llm_worker = FakeLLMWorker()
    app.command_validator = CommandValidator()
    session = _submit_stt_result_for_llm(app)
    app._handle_llm_response(_llm_response(
        app.active_llm_request_id, session, _intent_analysis(Intent.UNKNOWN), raw_text=text,
    ))
    pending = app.machine.pending_dialogue
    assert not _virtual_commands(capsys.readouterr().out)
    if candidate is None:
        assert pending is None
    else:
        assert pending.command.intent == candidate
        assert pending.question.value == question
        assert pending.command.object_id is None
        assert pending.command.target_seats == ()
        assert pending.command.target_ratio is None


def test_general_confirmation_rechecks_corrected_bowl_and_waits_for_approval(capsys):
    app = _app()
    app.confirm_general_commands = True
    app.llm_worker = FakeLLMWorker()
    app.command_validator = CommandValidator()
    session = _submit_stt_result_for_llm(app)
    app._handle_llm_response(_llm_response(
        app.active_llm_request_id, session,
        _intent_analysis(Intent.SELECT_OBJECT, object_id="BOWL-1"),
        raw_text="1번 그릇 선택해 줘",
    ))
    assert "그릇 1번" in app.machine.pending_dialogue.command.clarification_question
    _reply_dialogue(app, "아니, 2번 그릇 말한 거야", Intent.DENY, confirmation=False)
    pending = app.machine.pending_dialogue
    assert pending.command.object_id == "BOWL-2"
    assert "그릇 2번" in pending.command.clarification_question
    assert not _virtual_commands(capsys.readouterr().out)

    _reply_dialogue(app, "네, 진행해 주세요", Intent.CONFIRM, confirmation=True)
    commands = _virtual_commands(capsys.readouterr().out)
    assert len(commands) == 1 and commands[0]["object_id"] == "BOWL-2"


@pytest.mark.parametrize(("seat", "text"), [
    (None, "2번 자리에 물 반만 달아줘."),
    (2, "물 절반 따라줘."),
    (2, "50% 따라줘."),
])
def test_recorded_natural_pour_reply_preserves_values_and_requires_approval(seat, text, capsys):
    app = _dialogue_app(Intent.POUR, beverage=Beverage.WATER, target_seats=[seat] if seat else [])
    app.local_clarification = True
    app._handle_response(_capture_dialogue_reply(app, text))
    reply = app.llm_worker.responses.get_nowait()
    assert reply.source == "local_clarification"
    app._handle_llm_response(reply)
    pending = app.machine.pending_dialogue
    assert pending.question.value == "CONFIRM_POUR"
    assert pending.command.target_seats == (2,) and pending.command.target_ratio == .5
    assert not _virtual_commands(capsys.readouterr().out)


def test_natural_meal_completion_answer_only_approves_meal_question(capsys):
    from voice_core.dialogue import exact_clarification

    app = _dialogue_app(Intent.CLEAR_TABLE)
    pending = app.machine.pending_dialogue
    for text in ("아니 아직 다 안 먹었어", "다 먹었어?", "다 먹었어? 다음에 치워", "아직 먹고 있어"):
        assert exact_clarification(pending, text) is None
    assert exact_clarification(_dialogue_app(Intent.POUR, beverage=Beverage.WATER).machine.pending_dialogue,
                               "어, 다 먹었어.") is None
    app.local_clarification = True
    app._handle_response(_capture_dialogue_reply(app, "어, 다 먹었어."))
    reply = app.llm_worker.responses.get_nowait()
    assert reply.source == "local_clarification"
    app._handle_llm_response(reply)
    commands = _virtual_commands(capsys.readouterr().out)
    assert len(commands) == 1 and commands[0]["intent"] == "CLEAR_TABLE"


@pytest.mark.parametrize("text", ["실행해 줘.", "어, 실행해 줘.", "응", "어 해줘.", "응, 해 줘."])
def test_recorded_natural_approval_is_local_and_scoped_to_pending_confirmation(text, capsys):
    app = _app()
    app.confirm_general_commands = True
    app.local_clarification = True
    app.llm_worker = FakeLLMWorker()
    app.command_validator = CommandValidator()
    session = _submit_stt_result_for_llm(app)
    app._handle_llm_response(_llm_response(
        app.active_llm_request_id, session, _intent_analysis(Intent.SELECT_OBJECT, object_id="PLATE-2"),
        raw_text="2번 접시 골라 줘",
    ))
    assert app.machine.pending_dialogue.question.value == "CONFIRM_COMMAND"
    app._handle_response(_capture_dialogue_reply(app, text))
    reply = app.llm_worker.responses.get_nowait()
    assert reply.source == "local_clarification"
    app._handle_llm_response(reply)
    command, = _virtual_commands(capsys.readouterr().out)
    assert command["object_id"] == "PLATE-2" and command["confirmation"] is True


@pytest.mark.parametrize("text", ["응?", "어", "어, 하지 마", "응, 대신 휴지 가져와"])
def test_ambiguous_or_negative_wording_cannot_approve(text, capsys):
    from voice_core.dialogue import exact_clarification

    app = _dialogue_app(Intent.CLEAR_TABLE)
    assert exact_clarification(app.machine.pending_dialogue, text) is None
    _reply_dialogue(app, text, Intent.CONFIRM, confirmation=True)
    assert not _virtual_commands(capsys.readouterr().out)


@pytest.mark.parametrize(("duration", "accepted"), [(.032, False), (.160, True)])
def test_confirmation_capture_accepts_short_voiced_reply(duration, accepted):
    app = _dialogue_app(Intent.CLEAR_TABLE)
    app.confirmation_minimum_speech_seconds = .160
    start = app.next_sample
    app.machine.begin_capture()
    app.capture_start_sample = start
    app.capture_frames = [np.full(8000, 30, dtype=np.int16)]
    count = len(app.worker.requests)
    app._submit_transcription(SpeechSegment(start, start + 8000, False, False),
                              voiced_duration_seconds=duration)
    assert len(app.worker.requests) == count + int(accepted)
    if accepted:
        assert "응" in app.worker.requests[-1].context_prompt
        assert "아니요" in app.worker.requests[-1].context_prompt


@pytest.mark.parametrize(("duration", "accepted"), [(.032, False), (.256, True)])
def test_short_count_reply_has_scoped_minimum_and_prompt(duration, accepted):
    app = _dialogue_app(Intent.SET_TABLE)
    app.clarification_minimum_speech_seconds = .224
    start = app.next_sample
    app.machine.begin_capture()
    app.capture_start_sample = start
    app.capture_frames = [np.full(8000, 30, dtype=np.int16)]
    count = len(app.worker.requests)
    app._submit_transcription(SpeechSegment(start, start + 8000, False, False),
                              voiced_duration_seconds=duration)
    assert len(app.worker.requests) == count + int(accepted)
    if accepted:
        assert "두 명" in app.worker.requests[-1].context_prompt


def test_recorded_homophone_only_supplies_count_and_keeps_final_confirmation(capsys):
    app = _dialogue_app(Intent.SET_TABLE)
    app.confirm_general_commands = True
    app.local_clarification = True
    app._handle_response(_capture_dialogue_reply(app, "투명"))
    reply = app.llm_worker.responses.get_nowait()
    app._handle_llm_response(reply)
    assert app.machine.pending_dialogue.question.value == "CONFIRM_COMMAND"
    assert app.machine.pending_dialogue.command.people_count == 2
    assert not _virtual_commands(capsys.readouterr().out)


def test_meal_request_and_explicit_count_skip_api_and_redundant_confirmation(capsys):
    app = _app()
    app.confirm_general_commands = app.local_clarification = app.skip_redundant_confirmation = True
    app.llm_worker = FakeLLMWorker()
    app.command_validator = CommandValidator()
    session = app.machine.begin_capture()
    app.machine.begin_transcription(session)
    app.session_started_at[session] = 1.0
    app._handle_response(_STTResponse(
        session, TranscriptionResult("식사 준비해줘.", .1), None, .01, .1, 2, 1, wake_detected=False,
    ))
    app._handle_llm_response(app.llm_worker.responses.get_nowait())
    assert app.machine.pending_dialogue.question.value == "ASK_PEOPLE_OR_SEATS"
    assert app.machine.pending_dialogue.command.clarification_question == "몇 명 준비할까요?"

    app._handle_response(_capture_dialogue_reply(app, "2명준비해줘."))
    app._handle_llm_response(app.llm_worker.responses.get_nowait())
    assert not app.llm_worker.requests
    commands = _virtual_commands(capsys.readouterr().out)
    assert len(commands) == 1 and commands[0]["people_count"] == 2
    assert app.machine.pending_dialogue is None


@pytest.mark.parametrize("text", ["50% 따라줘.", "반절."])
def test_explicit_water_level_starts_for_confirmed_seat_without_extra_question(text, capsys):
    app = _dialogue_app(Intent.POUR, beverage=Beverage.WATER)
    app.confirm_general_commands = app.local_clarification = app.skip_redundant_confirmation = True
    for reply in ("한번", text):
        app._handle_response(_capture_dialogue_reply(app, reply))
        app._handle_llm_response(app.llm_worker.responses.get_nowait())
    commands = _virtual_commands(capsys.readouterr().out)
    assert len(commands) == 1
    assert commands[0]["target_seats"] == [1] and commands[0]["target_ratio"] == .5
    assert app.machine.pending_dialogue is None


def test_once_only_normalizes_as_seat_when_followed_by_seat_word():
    from voice_core.dialogue import exact_task_request, normalize_seat_phrase

    assert exact_task_request("한번 자리에 물을 50% 따라줘.").target_seats == [1]
    assert normalize_seat_phrase("한번 물 따라줘") == "한번 물 따라줘"
    assert exact_task_request("한번 물 따라줘") is None


def test_misheard_seat_in_complete_water_request_skips_intent_api(capsys):
    app = _app()
    app.confirm_general_commands = app.skip_redundant_confirmation = True
    app.llm_worker = FakeLLMWorker()
    app.command_validator = CommandValidator()
    session = app.machine.begin_capture()
    app.machine.begin_transcription(session)
    app.session_started_at[session] = 1.0
    app._handle_response(_STTResponse(
        session, TranscriptionResult("2번짜리에 물 반만 따라줘.", .1),
        None, .01, .1, 2, 1, wake_detected=False,
    ))
    app._handle_llm_response(app.llm_worker.responses.get_nowait())

    assert not app.llm_worker.requests
    command, = _virtual_commands(capsys.readouterr().out)
    assert command["target_seats"] == [2] and command["target_ratio"] == .5


@pytest.mark.parametrize(("text", "intent", "object_id", "seats", "region"), [
    ("식싸 준비해 줘", Intent.SET_TABLE, None, [], None),
    ("시탑 정리해 줘", Intent.CLEAR_TABLE, None, [], None),
    ("휴찌 갖다 줘", Intent.FETCH_TISSUE, None, [], None),
    ("식샤 준피헤 줘", Intent.SET_TABLE, None, [], None),
    ("식딱 정니헤 주세요", Intent.CLEAR_TABLE, None, [], None),
    ("휴쥐 가따 줘", Intent.FETCH_TISSUE, None, [], None),
    ("티수 좀 갔다 주세요", Intent.FETCH_TISSUE, None, [], None),
    ("2번 적세 골라 줘", Intent.SELECT_OBJECT, "PLATE-2", [], None),
    ("2번 물껍 골라 줘", Intent.SELECT_OBJECT, "CUP-2", [], None),
    ("2번 적세를 시탑 오른쪽으로 옮겨 줘", Intent.MOVE_OBJECT, "PLATE-2", [], TableRegion.RIGHT),
    ("2번짜리 얼룩 딱아 줘", Intent.WIPE_TABLE, None, [2], None),
])
def test_local_command_recovers_similar_transcripts(text, intent, object_id, seats, region):
    from voice_core.dialogue import exact_task_request

    result = exact_task_request(text)
    assert (result.intent, result.object_id, result.target_seats, result.target_region) == (
        intent, object_id, seats, region,
    )


@pytest.mark.parametrize("text", [
    "이 분 적세를 시탑 오른쪽으로 옮겨 줘", "휴지 가져가 줘", "시탑 정리해서",
    "시탑 정리하지 마", "2번짜리 얼룩 딱아 주고 휴지 갖다 줘",
    "2번짜리에 주스 반만 따라 줘",
    "뭘 줘", "식샤 준피하지 마", "식딱 정니했어요",
    "휴쥐 가따 주지 마", "뮬 딸아 줘 그리고 휴쥐 가따 줘",
])
def test_local_recovery_ignores_ambiguous_or_incomplete_requests(text):
    from voice_core.dialogue import exact_task_request

    assert exact_task_request(text) is None


def test_pronunciation_recovery_preserves_spoken_count_seat_and_level():
    from voice_core.dialogue import exact_task_request

    meal = exact_task_request("세 명 식싸 준비헤 줘")
    assert meal.intent == Intent.SET_TABLE and meal.people_count == 3
    water = exact_task_request("2번 짜리에 뮬 반만 딸아 줘")
    assert water.intent == Intent.POUR and water.target_seats == [2] and water.target_ratio == .5


def test_new_object_names_generate_variants_without_resolving_collisions():
    from voice_core.object_vocabulary import build_object_vocabulary

    names, spoken = build_object_vocabulary({"BAG": {"name": "가방"}, "VASE": {"name": "꽃 병"}})
    assert names["VASE"] == "꽃 병" and spoken["꽃병"] == "VASE"
    assert spoken["까방"] == "BAG"
    _, collision = build_object_vocabulary({"BAG": {"name": "가방"}, "OTHER": {"name": "까방"}})
    assert "카방" not in collision
    assert collision["가방"] == "BAG" and collision["까방"] == "OTHER"


def test_explicit_tissue_request_runs_without_another_question(capsys):
    app = _app()
    app.confirm_general_commands = app.skip_redundant_confirmation = True
    app.llm_worker = FakeLLMWorker()
    app.command_validator = CommandValidator()
    session = app.machine.begin_capture()
    app.machine.begin_transcription(session)
    app.session_started_at[session] = 1.0
    app._handle_response(_STTResponse(
        session, TranscriptionResult("휴지 가져와.", .1), None, .01, .1, 2, 1, wake_detected=False,
    ))
    app._handle_llm_response(app.llm_worker.responses.get_nowait())
    assert not app.llm_worker.requests
    assert app.machine.pending_dialogue is None
    commands = _virtual_commands(capsys.readouterr().out)
    assert len(commands) == 1 and commands[0]["intent"] == "FETCH_TISSUE"


def test_idle_accepts_bare_command_but_stopped_state_does_not():
    app = _app(vad_updates={
        320: [VADUpdate(.9, 0, None, 0)],
        640: [VADUpdate(.1, None, SpeechSegment(0, 640, True, False), None)],
    })
    app.idle_commands = True
    app.llm_enabled = True
    frame = np.full(320, 40, dtype=np.int16)
    app.stop_operation = "STOPPED"
    app.stop_latched = True
    app._handle_audio_frame(frame, 0)
    app._handle_audio_frame(frame, 320)
    assert not app.worker.requests

    assert app._release_mock_stop(source="terminal")
    start = app.next_sample
    app.vad.updates_by_call = {
        start + 320: [VADUpdate(.9, start, None, start)],
        start + 640: [VADUpdate(.1, None, SpeechSegment(start, start + 640, True, False), None)],
    }
    app._handle_audio_frame(frame, start)
    app._handle_audio_frame(frame, start + 320)
    request, = app.worker.requests
    assert not request.wake_detected
    np.testing.assert_array_equal(request.pcm, np.full(640, 40, dtype=np.int16))


def test_idle_command_capture_keeps_wake_detection_after_vad_starts(capsys):
    app = _app([None, _wake_event(320)], {
        320: [VADUpdate(.9, 0, None, 0)],
        640: [VADUpdate(.1, None, SpeechSegment(0, 640, True, False), None)],
    })
    app.idle_commands = True
    app._handle_frame(np.zeros(320, dtype=np.int16))
    app._handle_frame(np.zeros(320, dtype=np.int16))
    request, = app.worker.requests
    assert request.wake_detected and app.wake.calls == 2
    app._handle_response(_STTResponse(
        request.session_id, TranscriptionResult("자비스", .1), None, .01, .1, 2, 1,
        wake_detected=True,
    ))
    assert app.machine.state == VoiceState.WAITING_COMMAND
    assert "네, 말씀하세요" in capsys.readouterr().out


@pytest.mark.parametrize("text", ["정지, 정지, 정지.", "지금 멈춰.", "지금멈춰", "멈춰!"])
def test_exact_stop_transcript_bypasses_llm_after_missing_independent_event(text, capsys):
    app = _app()
    app.llm_worker = FakeLLMWorker()
    app.command_validator = CommandValidator()
    app._korean_stop = Mock()
    session = app.machine.begin_capture()
    app.machine.begin_transcription(session)
    app.session_started_at[session] = 1.0
    app._handle_response(_STTResponse(
        session, TranscriptionResult(text, .1), None, .01, .1, 2, 1,
        wake_detected=False,
    ))
    assert not app.llm_worker.requests
    reply = app.llm_worker.responses.get_nowait()
    assert reply.source == "local_stop_transcript"
    app._handle_llm_response(reply)
    assert app.stop_latched
    assert "source=stt_exact_stop" in capsys.readouterr().out


@pytest.mark.parametrize(("text", "expected"), [
    ("1번 그릇 골라 줘", "BOWL-1"),
    ("한 번 그릇 옮겨 줘", "BOWL-1"),
    ("그릇 2번을 오른쪽으로 옮겨줘", "BOWL-2"),
    ("이 번 그륵을 오른쪽으로 옮겨줘", "BOWL-2"),
    ("2번 접시를 식탁 오른쪽으로 옮겨줘.", "PLATE-2"),
    ("접시 2번을 오른쪽으로 옮겨줘", "PLATE-2"),
    ("이번 접시를 오른쪽으로 옮겨줘", None),
    ("이번 그릇 옮겨 줘", None),
    ("그릇 옮겨 줘", None),
    ("2번 그릇 말고 1번 그릇 골라 줘", None),
])
def test_object_number_is_preserved_only_when_explicit(text, expected):
    from voice_core.dialogue import exact_task_request

    result = exact_task_request(text)
    assert (result.object_id if result is not None else None) == expected


def test_complete_bowl_reply_supplies_object_and_missing_destination(capsys):
    app = _app()
    app.confirm_general_commands = app.local_clarification = app.skip_redundant_confirmation = True
    app.llm_worker = FakeLLMWorker()
    app.command_validator = CommandValidator()
    session = _submit_stt_result_for_llm(app)
    app._handle_llm_response(_llm_response(
        app.active_llm_request_id, session, _intent_analysis(Intent.MOVE_OBJECT),
        raw_text="그릇 옮겨 줘",
    ))
    assert app.machine.pending_dialogue.question.value == "ASK_OBJECT"
    stt = _capture_dialogue_reply(app, "2번 그릇을 식탁 오른쪽으로 옮겨줘.")
    assert "2번 그릇" in app.worker.requests[-1].context_prompt
    app._handle_response(stt)
    reply = app.llm_worker.responses.get_nowait()
    assert reply.source == "local_clarification"
    app._handle_llm_response(reply)
    pending = app.machine.pending_dialogue
    assert pending.question.value == "CONFIRM_COMMAND"
    assert pending.command.object_id == "BOWL-2"
    assert pending.command.target_region.value == "RIGHT"
    assert not _virtual_commands(capsys.readouterr().out)


@pytest.mark.parametrize(("result", "text"), [
    ("cup_missing", "컵이 보이지 않습니다."),
    ("clear_done", "모두 정리했어요"),
    ("clear_failed", "그릇확인이 어렵습니다"),
])
def test_terminal_meal_result_reaches_tts_without_dispatching_work(result, text):
    app = _app()
    app.tts = Mock()
    app.tts.blocked.return_value = False
    app._speak = Mock()
    controls = queue.Queue()
    controls.put(f"announce {result}")

    assert not app._poll_stop_controls(controls)
    speech, notice = app._speak.call_args.args
    assert speech.text == text and notice == "MEAL_RESULT"
    assert app.machine.state == VoiceState.IDLE


def test_meal_result_does_not_replace_pending_question():
    app = _dialogue_app(Intent.CLEAR_TABLE)
    app.tts = Mock()
    app._speak = Mock()
    assert not app.announce_meal_result("clear_done")
    app._speak.assert_not_called()


@pytest.mark.parametrize(("answer", "seat"), [("1번 자리", 1), ("2번 자리요", 2), ("삼 번 자리", 3)])
def test_default_water_delivery_asks_only_for_the_seat(answer, seat, capsys):
    from voice_core.dialogue import exact_task_request

    app = _app()
    app.llm_worker = FakeLLMWorker()
    app.command_validator = CommandValidator(allow_default_pour=True)
    app.local_clarification = True
    session = _submit_stt_result_for_llm(app)
    app._handle_llm_response(_llm_response(
        app.active_llm_request_id, session, exact_task_request("물 따라줘"), raw_text="물 따라줘",
    ))
    assert app.machine.pending_dialogue.question.value == "ASK_SEAT"
    assert "몇 번 자리에 드릴까요?" in capsys.readouterr().out
    reply = _capture_dialogue_reply(app, answer)
    app._handle_response(reply)
    app._handle_llm_response(app.llm_worker.responses.get_nowait())
    payload, = _virtual_commands(capsys.readouterr().out)
    assert payload["intent"] == "POUR"
    assert payload["target_seats"] == [seat]
    assert payload["target_ratio"] is None
    assert payload["pour_mode"] is None


@pytest.mark.parametrize(("answer", "seat"), [
    ("1번", 1), ("두 번 자리요", 2), ("3번 앞으로 갖다줘", 3),
    ("첫번째", 1), ("두 번째 자리요", 2), ("세 번째", 3),
])
def test_tissue_delivery_asks_for_one_seat_and_dispatches_it(answer, seat, capsys):
    from voice_core.dialogue import exact_task_request

    app = _app()
    app.llm_worker = FakeLLMWorker()
    app.command_validator = CommandValidator(tissue_requires_seat=True)
    app.confirm_general_commands = True
    app.skip_redundant_confirmation = False
    app.local_clarification = True
    session = _submit_stt_result_for_llm(app)
    app._handle_llm_response(_llm_response(
        app.active_llm_request_id, session, exact_task_request("휴지 가져와"), raw_text="휴지 가져와",
    ))
    assert app.machine.pending_dialogue.question.value == "ASK_SEAT"
    assert "몇 번 자리에 가져다 드릴까요?" in capsys.readouterr().out
    app._handle_response(_capture_dialogue_reply(app, answer))
    app._handle_llm_response(app.llm_worker.responses.get_nowait())
    payload, = _virtual_commands(capsys.readouterr().out)
    assert payload["intent"] == "FETCH_TISSUE"
    assert payload["target_seats"] == [seat]


def test_disabled_pour_stop_still_allows_general_stop_events():
    app = _app()
    app.allow_pour_stop = False
    assert not app._allows_stop_event(SimpleNamespace(event_type=StopEventType.STOP_POUR))
    assert app._allows_stop_event(SimpleNamespace(event_type=StopEventType.STOP))


def test_unspecified_delivery_asks_for_item_then_confirmed_seat(capsys):
    from voice_core.dialogue import exact_task_request

    app = _app()
    app.llm_worker = FakeLLMWorker()
    app.command_validator = CommandValidator(tissue_requires_seat=True, allow_default_pour=True)
    app.local_clarification = True
    app.skip_redundant_confirmation = True
    session = _submit_stt_result_for_llm(app)
    app._handle_llm_response(_llm_response(
        app.active_llm_request_id, session, exact_task_request("가져다 줘"), raw_text="가져다 줘",
    ))
    assert app.machine.pending_dialogue.question.value == "ASK_OBJECT"
    assert "어떤 물건을 가져다 드릴까요?" in capsys.readouterr().out
    app._handle_response(_capture_dialogue_reply(app, "휴지요"))
    app._handle_llm_response(app.llm_worker.responses.get_nowait())
    assert app.machine.pending_dialogue.question.value == "ASK_SEAT"
    assert not _virtual_commands(capsys.readouterr().out)
    app._handle_response(_capture_dialogue_reply(app, "두번째"))
    app._handle_llm_response(app.llm_worker.responses.get_nowait())
    payload, = _virtual_commands(capsys.readouterr().out)
    assert payload["intent"] == "FETCH_TISSUE"
    assert payload["target_seats"] == [2]
