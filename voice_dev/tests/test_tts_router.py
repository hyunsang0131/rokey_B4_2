import subprocess
import threading
import time
import wave
from dataclasses import replace
from types import SimpleNamespace

import pytest

from test_run_pipeline import _intent_analysis
from voice_core.command_schema import Beverage, Intent, PourMode, TableRegion, ValidationStatus
from voice_core.command_validator import CommandValidator
from voice_core.dialogue import Notice
from voice_core.tts_player import PlaybackEvent, PlaybackRequest
from voice_core.tts_router import QuestionCache, Speech, TTSRouter, pour_question, speech_for


class FakePlayer:
    def __init__(self):
        self.requests = []
        self.history = []
        self.invalidations = []
        self.playing = False
        self.closed = False

    def play(self, name, priority, generation, *, request_id, path):
        self.requests.append(PlaybackRequest(name, priority, generation, request_id, path))
        return True

    def status(self):
        return SimpleNamespace(current=self.requests[-1] if self.playing else None)

    def is_playing(self):
        return self.playing

    def invalidate(self, generation):
        self.invalidations.append(generation)
        self.playing = False

    def events(self, after=0):
        return self.history[after:]

    def event(self, request, kind="finished", at=None):
        self.history.append(PlaybackEvent(len(self.history) + 1, kind, request,
                                          time.monotonic() if at is None else at))

    def shutdown(self):
        self.closed = True


def write_wav(path):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x02\x00" * 32)


def wait_poll(router, check, seconds=2):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        result = router.poll(time.monotonic())
        if check(result):
            return result
        time.sleep(0.005)
    pytest.fail("TTS router did not complete")


def validated(intent, **fields):
    return CommandValidator().validate(_intent_analysis(intent, **fields), raw_text="", session_id="s")


@pytest.mark.parametrize("notice,asset", [
    (Notice.ASK_PEOPLE_OR_SEATS, "ask_people_or_seats"), (Notice.ASK_SEAT, "ask_seat"),
    (Notice.ASK_LEVEL, "ask_level"),
    (Notice.CONFIRM_MEAL_COMPLETE, "confirm_meal_complete"),
    (Notice.COMMAND_CANCELLED, "cancelled"), (Notice.DIALOGUE_TIMEOUT, "timeout"),
    (Notice.CONFIRMATION_DENIED, "clear_hold"),
])
def test_notice_static_mapping(notice, asset):
    assert speech_for(notice, validated(Intent.CLEAR_TABLE)) == Speech(asset)


@pytest.mark.parametrize("intent,fields,task", [
    (Intent.SET_TABLE, {"target_seats": [1, 2]}, "1번, 2번 자리 식사 준비"),
    (Intent.SELECT_OBJECT, {"object_id": "BOWL-2"}, "그릇 2번 선택"),
    (Intent.MOVE_OBJECT, {"object_id": "CUP-1", "target_region": TableRegion.RIGHT},
     "컵 1번을 식탁 오른쪽으로 옮기기"),
    (Intent.WIPE_TABLE, {"target_seats": [2]}, "2번 자리 닦기"),
])
def test_ready_notice_reads_back_validated_command(intent, fields, task):
    assert speech_for(Notice.COMMAND_READY, validated(intent, **fields)) == Speech(
        "command_readback", f"네, {task} 작업을 실행하겠습니다.",
    )


@pytest.mark.parametrize("beverage,object_text,seat,ratio,percent", [
    (Beverage.WATER, "물을", 2, .5, "50"),
    (Beverage.WATER, "물을", 1, .3, "30"),
    (Beverage.WATER, "물을", 2, .7, "70"),
    (Beverage.WATER, "물을", 1, .3333333, "33.33333"),
])
def test_pour_mapping_and_preserves_ratio(beverage, object_text, seat, ratio, percent):
    command = validated(Intent.POUR, beverage=beverage, target_seats=[seat],
                        target_ratio=ratio, pour_mode=PourMode.TARGET_LEVEL)
    assert speech_for(Notice.COMMAND_READY, command) is None
    approved = replace(command, validation_status=ValidationStatus.READY, requires_confirmation=False)
    assert speech_for(Notice.COMMAND_READY, approved) == Speech(
        "command_readback",
        f"네, {seat}번 자리에 {object_text} {percent}퍼센트까지 따르겠습니다.",
    )
    exact = f"{seat}번 자리에 {object_text} {percent}% 수위까지 따를까요?"
    assert command.clarification_question == exact
    assert speech_for(Notice.CONFIRM_POUR, command) == Speech("confirm_pour_exact", exact)
    with pytest.raises(ValueError):
        pour_question(replace(command, target_seats=(1, 2)))


def test_rejection_uses_reason_code_and_ready_does_not_speak_for_control():
    pending = validated(Intent.CLEAR_TABLE)
    assert speech_for(Notice.COMMAND_READY, pending) is None
    approved = replace(pending, validation_status=ValidationStatus.READY, requires_confirmation=False)
    assert speech_for(Notice.COMMAND_READY, approved) == Speech(
        "command_readback", "네, 식탁 정리 작업을 실행하겠습니다.",
    )
    assert speech_for(Notice.COMMAND_READY, validated(Intent.STOP)) is None
    rejected = validated(Intent.SET_TABLE, people_count=5)
    assert speech_for(Notice.COMMAND_REJECTED, rejected).asset == "people_limit"
    unknown = replace(rejected, rejection_code=None, rejection_reason="지원 인원수는 1~4명입니다.")
    assert speech_for(Notice.COMMAND_REJECTED, unknown).asset == "unsupported"
    assert speech_for(Notice.CONFIRMATION_DENIED, rejected).asset == "confirmation_denied"


def test_cache_reuses_valid_wav_and_evicts_old_entries(tmp_path, monkeypatch):
    helper = tmp_path / "helper.py"
    helper.touch()
    cache = QuestionCache(tmp_path / "cache", helper, helper, max_bytes=180)
    calls = []

    def synth(args, **kwargs):
        assert kwargs["timeout"] == 8.0
        calls.append(args[-1])
        write_wav(args[-2])

    monkeypatch.setattr(subprocess, "run", synth)
    path = cache.get("첫 질문")
    assert cache.get("첫 질문") == path
    assert calls == ["첫 질문"]
    path.write_bytes(b"broken")
    assert cache.get("첫 질문") == path
    new_path = cache.get("접시 2번을 12번 자리로 옮길까요?")
    assert calls[-1] == "접시 이번을 12번 자리로 옮길까요?"
    assert cache.get("접시 이번을 12번 자리로 옮길까요?") == new_path
    assert not path.exists() and new_path.exists()


def test_cache_rejects_truncated_or_timed_out_output(tmp_path, monkeypatch):
    helper = tmp_path / "helper.py"
    helper.touch()
    cache = QuestionCache(tmp_path / "cache", helper, helper)

    def truncated(args, **kwargs):
        write_wav(args[-2])
        from pathlib import Path
        path = Path(args[-2])
        path.write_bytes(path.read_bytes()[:-2])

    monkeypatch.setattr(subprocess, "run", truncated)
    with pytest.raises(ValueError):
        cache.get("정확한 질문")
    assert list(cache.directory.iterdir()) == []

    def timeout(args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        cache.get("정확한 질문")


def test_dynamic_async_success_and_failure(tmp_path):
    path = tmp_path / "cached.wav"
    write_wav(path)
    player = FakePlayer()

    def get(text):
        if text == "실패":
            raise ValueError("broken")
        return path

    router = TTSRouter(player, SimpleNamespace(get=get, timeout=5))
    try:
        cue = router.speak(Speech("confirm_pour_exact", "질문"), notice="CONFIRM_POUR", wait_seconds=20)
        wait_poll(router, lambda _: bool(player.requests))
        assert player.requests[-1].request_id == cue.request_id
        assert player.requests[-1].path == path
        player.event(player.requests[-1])
        assert wait_poll(router, lambda outcome: outcome is not None).error is None
        router.speak(Speech("confirm_pour_exact", "실패"), notice="CONFIRM_POUR")
        assert wait_poll(router, lambda outcome: outcome is not None).error == "question synthesis failed"
    finally:
        router.shutdown()
    assert player.closed


def test_stop_discards_inflight_synthesis_and_stale_completion(tmp_path):
    entered, release = threading.Event(), threading.Event()
    player = FakePlayer()

    def get(text):
        entered.set()
        assert release.wait(2)
        return tmp_path / "stale.wav"

    router = TTSRouter(player, SimpleNamespace(get=get, timeout=5))
    try:
        previous = router.speak(Speech("confirm_pour_exact", "old question"), notice="CONFIRM_POUR")
        assert entered.wait(2)
        router.invalidate()
        current = router.speak(Speech("stopped"), notice="MOCK_STOPPED")
        release.set()
        player.event(PlaybackRequest("confirm_pour_exact", 0, previous.generation, previous.request_id))
        assert router.poll(time.monotonic()) is None
        player.event(player.requests[0])
        assert router.poll(time.monotonic()).cue == current
    finally:
        release.set()
        router.shutdown()
    assert [r.name for r in player.requests] == ["stopped"]
    assert player.invalidations[0] == 1


def test_playback_timeout_invalidates_queued_audio():
    player = FakePlayer()
    router = TTSRouter(player, SimpleNamespace(), playback_timeout=2)
    try:
        cue = router.speak(Speech("wake"), notice="WAKE")
        completed = router.poll(time.monotonic() + 3)
        assert completed.cue == cue and "timed out" in completed.error
        assert player.invalidations == [1]
    finally:
        router.shutdown()


@pytest.fixture
def attach_tts():
    routers = []

    def attach(app, *, fallback=False):
        player = FakePlayer()
        app.tts = TTSRouter(player, SimpleNamespace(timeout=8))
        app.tts_text_fallback = fallback
        app._tts_question_id = None
        app._tts_audio_blocked = False
        app._tts_skip_before = 0
        routers.append(app.tts)
        return player

    yield attach
    for router in routers:
        router.shutdown()


@pytest.mark.parametrize(("asset", "outcome", "seconds"), [
    ("home_arrived", "finished", 0.12),
    ("home_arrived", "failed", 0.32),
    ("wake", "finished", 0.32),
])
def test_only_successful_home_announcement_reopens_input_early(asset, outcome, seconds):
    player = FakePlayer()
    router = TTSRouter(player, SimpleNamespace(timeout=8), tail=0.32)
    try:
        router.speak(Speech(asset), notice="test")
        finished_at = time.monotonic()
        player.event(player.requests[-1], kind=outcome, at=finished_at)
        router.poll(finished_at)
        assert router.quiet_until - finished_at == pytest.approx(seconds)
        assert router.blocked(finished_at + seconds - 0.001)
        assert not router.blocked(finished_at + seconds + 0.001)
    finally:
        router.shutdown()


def test_wake_only_waits_for_playback_but_continuous_command_is_preserved(attach_tts):
    from main import _STTResponse
    from test_run_pipeline import FakeLLMWorker, _app
    from voice_core.state_machine import VoiceState
    from voice_core.stt_client import TranscriptionResult

    for text in ("자비스", "자비스, 세 명 식사 준비해 줘"):
        app = _app()
        app.llm_worker = FakeLLMWorker()
        player = attach_tts(app)
        session = app.machine.begin_capture()
        app.machine.begin_transcription(session)
        app._handle_response(_STTResponse(session, TranscriptionResult(text, 0), None,
                                          0, 0, 1, 0, wake_detected=True))
        if text == "자비스":
            assert app.machine.state == VoiceState.WAITING_COMMAND
            assert app.machine.waiting_deadline is None
            assert not app._expire_follow_up(time.monotonic() + 10)
            assert player.requests[0].name == "wake"
            finished = time.monotonic()
            player.event(player.requests[0], at=finished)
            app._poll_tts(finished)
            assert app.machine.waiting_deadline == (finished + app.tts.tail) + 5
        else:
            assert not player.requests
            assert app.llm_worker.requests[0].raw_text == "세 명 식사 준비해 줘"


def _waiting_table(app):
    from test_run_pipeline import FakeLLMWorker, _llm_response, _submit_stt_result_for_llm

    app.llm_worker = FakeLLMWorker()
    app.command_validator = CommandValidator()
    session = _submit_stt_result_for_llm(app)
    app._handle_llm_response(_llm_response(
        app.active_llm_request_id, session, _intent_analysis(Intent.SET_TABLE), "식사 준비해 줘",
    ))
    return session


def test_question_completion_requires_current_session_and_exact_playback_id(attach_tts):
    from test_run_pipeline import _app

    app = _app()
    player = attach_tts(app)
    _waiting_table(app)
    request = player.requests[-1]
    assert request.name == "ask_people_or_seats"
    assert app.machine.pending_dialogue.deadline is None
    assert not app._expire_dialogue(time.monotonic() + 25)
    player.event(replace(request, request_id="old"))
    app._poll_tts()
    assert app.machine.pending_dialogue.deadline is None
    player.event(replace(request, generation_id=-1))
    app._poll_tts()
    assert app.machine.pending_dialogue.deadline is None
    ended = time.monotonic()
    player.event(request, at=ended)
    app._poll_tts(ended + .1)
    assert app.machine.pending_dialogue.deadline == (ended + app.tts.tail) + 20


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("failure", ["failed", "timeout"])
def test_failed_question_falls_back_only_when_explicitly_enabled(attach_tts, fallback, failure):
    from test_run_pipeline import _app
    from voice_core.state_machine import VoiceState

    app = _app()
    player = attach_tts(app, fallback=fallback)
    _waiting_table(app)
    now = time.monotonic()
    if failure == "failed":
        player.event(player.requests[-1], kind="failed")
    else:
        now += 11
    app._poll_tts(now)
    if fallback:
        assert app.machine.pending_dialogue.deadline == pytest.approx(now + app.tts.tail + 20)
        assert app._tts_reply_arm == (app.machine.session_id, app.machine.state, 20)
    else:
        assert app.machine.pending_dialogue is None and app.machine.state is VoiceState.IDLE


def test_retry_reuses_budget_and_does_not_repeat_indefinitely(attach_tts, capsys):
    from test_run_pipeline import _app, _reply_dialogue

    app = _app()
    player = attach_tts(app)
    _waiting_table(app)
    player.event(player.requests[-1], at=time.monotonic() - app.tts.tail - .05)
    app._poll_tts()
    deadline = app.machine.pending_dialogue.deadline
    _reply_dialogue(app, "물 따라 줘", Intent.POUR, beverage=Beverage.WATER)
    assert app.machine.pending_dialogue.replayed and app.machine.pending_dialogue.deadline is None
    cue = app.tts.cue
    assert 0 < cue.wait_seconds < 20
    ended = time.monotonic()
    player.event(player.requests[-1], at=ended)
    app._poll_tts(ended)
    assert app.machine.pending_dialogue.deadline == (ended + app.tts.tail) + cue.wait_seconds
    _reply_dialogue(app, "물 따라 줘", Intent.POUR, beverage=Beverage.WATER)
    assert app.machine.pending_dialogue is None
    assert "[VIRTUAL COMMAND]" not in capsys.readouterr().out
    assert [r.name for r in player.requests] == ["ask_people_or_seats", "ask_people_or_seats", "retry"]


def test_gate_preserves_stop_frames_and_protects_release_and_preroll(attach_tts, monkeypatch):
    import numpy as np
    from test_run_pipeline import _app

    app = _app()
    player = attach_tts(app)
    stop_samples, release_samples = [], []
    monkeypatch.setattr(app, "_process_stop_frame", lambda f, i: stop_samples.append(i) or False)
    monkeypatch.setattr(app, "_handle_stopped_frame", lambda f, i: release_samples.append(i))
    app.stop_latched = True
    app.stop_operation = "STOPPED"
    app._speak(Speech("stopped"), "MOCK_STOPPED")
    pcm = np.ones(320, dtype=np.int16)
    app._handle_audio_frame(pcm, 0)
    player.event(player.requests[-1])
    app._poll_tts()
    app._handle_audio_frame(pcm, 320)  # speaker tail
    app.tts.quiet_until = 0
    app.audio.input_sample_cursor = 1280  # queued input must still reach STOP
    for index in (640, 960, 1280, 1600):
        app._handle_audio_frame(pcm, index)
    assert stop_samples == [0, 320, 640, 960, 1280, 1600]
    assert release_samples == [1600]
    assert app.vad.sample_cursor == app.next_sample == 1600
    assert app.wake.calls == 0 and app.buffer.oldest_sample is None


@pytest.mark.parametrize("source", ["local_voice", "local_whisper_experimental"])
def test_stop_cancels_question_and_late_audio_event_cannot_rearm(attach_tts, source):
    import numpy as np
    from test_run_pipeline import _app
    from voice_core.stop_detector import StopEvent, StopEventType

    app = _app()
    player = attach_tts(app)
    _waiting_table(app)
    question = player.requests[-1]
    event = StopEvent(
        event_id="mock", event_type=StopEventType.STOP, source=source,
        recognized_text="stop", matched_phrase="stop", recognition_mode="stable",
        audio_sample_index=320, detected_monotonic_time=1, detection_latency_ms=0,
        operation_context="IDLE", candidate_started_sample=None, speech_end_to_event_seconds=None,
        frame_processing_seconds=0,
    )

    def process(frame, sample):
        app._handle_stop_event(event)
        return True

    app._process_stop_frame = process
    app._handle_audio_frame(np.zeros(320, dtype=np.int16), 0)
    assert app.stop_latched and app.machine.pending_dialogue is None
    assert player.invalidations == [1]
    assert [r.name for r in player.requests] == ["ask_people_or_seats", "stopped"]
    player.event(question)
    app._poll_tts()
    assert app.tts.cue.notice == "MOCK_STOPPED"
    assert app.machine.waiting_deadline is None


@pytest.mark.parametrize("outcome", ["finished", "failed"])
def test_mock_stop_announces_stopped_before_home_motion(attach_tts, outcome):
    import queue

    from test_run_pipeline import _app
    from voice_core.mock_workflow import MockWorkflow
    from voice_core.stop_detector import StopEvent, StopEventType

    app = _app()
    player = attach_tts(app)
    app.mock_workflow = MockWorkflow()
    app.stop_operation = "MOVING"
    app.mock_workflow.start(validated(Intent.FETCH_TISSUE), "IDLE", False)
    app._handle_stop_event(StopEvent(
        "stop", StopEventType.STOP, "local_whisper_experimental", "정지", "정지",
        "strict-final", 320, time.monotonic(), 0, "MOVING", None, .7, .3,
    ))
    assert app.mock_workflow.active is None
    assert app.stop_operation == "STOPPED"
    assert player.requests[-1].name == "stopped"
    controls = queue.Queue()
    controls.put("complete")
    app._poll_stop_controls(controls)
    assert app.stop_operation == "STOPPED"

    player.playing = True
    player.event(player.requests[-1], kind=outcome)
    app._poll_tts()
    assert app.stop_operation == "STOPPED"
    player.playing = False
    app._poll_tts()
    assert app.stop_operation == "MOVING" and app.mock_workflow.returning == "HOME"


def test_cli_flags_and_initialization_failure(monkeypatch):
    import main

    args = main.build_parser().parse_args(["run", "--enable-tts", "--tts-device", "3"])
    assert args.enable_tts and args.tts_device == "3"
    with pytest.raises(ValueError, match="--enable-stop-detector"):
        main.VoiceApplication({}, enable_tts=True)

    def failure(**kwargs):
        raise ValueError("device does not support 24 kHz")

    monkeypatch.setattr(main.sd, "check_output_settings", failure)
    with pytest.raises(ValueError, match="TTS 초기화 실패.*24 kHz"):
        main.VoiceApplication({}, enable_tts=True, enable_stop_detector=True)


@pytest.mark.parametrize(("scenario", "outcome"), [
    ("table", "finished"), ("pour", "finished"), ("clear_denied", "finished"),
    ("table", "failed"), ("table", "stop"),
])
def test_mock_voice_dialogue_prompts_and_virtual_outcome(scenario, outcome, attach_tts, tmp_path, capsys):
    import json
    import numpy as np

    from main import _STTResponse
    from test_run_pipeline import FakeLLMWorker, _app, _llm_response, _reply_dialogue, _wake_event
    from voice_core.mock_workflow import MockWorkflow
    from voice_core.stt_client import TranscriptionResult
    from voice_core.vad import SpeechSegment, VADUpdate

    app = _app([_wake_event(320)], {
        640: [VADUpdate(0.1, None, SpeechSegment(0, 640, True, False), None)],
    })
    player = attach_tts(app)
    app.mock_workflow = MockWorkflow()
    app.llm_worker = FakeLLMWorker()
    app.command_validator = CommandValidator()
    for start in (0, 320):
        app._handle_audio_frame(np.full(320, 50, dtype=np.int16), start)
    request, = app.worker.requests
    assert request.pcm.size == 640
    session = request.session_id
    text, analysis = {
        "table": ("자비스, 식사 준비해 줘", _intent_analysis(Intent.SET_TABLE)),
        "pour": ("자비스, 물 따라 줘", _intent_analysis(Intent.POUR, beverage=Beverage.WATER)),
        "clear_denied": ("자비스, 식탁 정리해 줘", _intent_analysis(Intent.CLEAR_TABLE)),
    }[scenario]
    app._handle_response(_STTResponse(
        session, TranscriptionResult(text, .1), None, .01, .1, 2, 1, wake_detected=True,
    ))
    app._handle_llm_response(_llm_response(app.active_llm_request_id, session, analysis))
    cached = tmp_path / "exact.wav"
    write_wav(cached)
    synthesized = []

    def synth(text):
        synthesized.append(text)
        return cached

    app.tts.cache.get = synth
    if scenario == "table":
        turns = [("ask_people_or_seats", "두 명", Intent.PROVIDE_INFO, {"people_count": 2})]
        expected = "command_readback"
    else:
        if scenario == "pour":
            turns = [
                ("ask_seat", "2번", Intent.PROVIDE_INFO, {"target_seats": [2]}),
                ("ask_level", "반만", Intent.PROVIDE_INFO, {"target_ratio": .5}),
                ("confirm_pour_exact", "네", Intent.CONFIRM, {"confirmation": True}),
            ]
            expected = "command_readback"
        else:
            turns = [("confirm_meal_complete", "아니요", Intent.DENY, {"confirmation": False})]
            expected = "clear_hold"

    for prompt, text, intent, fields in turns:
        end = time.monotonic() + 2
        while not player.requests or player.requests[-1].name != prompt:
            assert time.monotonic() < end
            app._poll_tts()
            time.sleep(.005)
        assert app.machine.pending_dialogue.deadline is None
        player.event(player.requests[-1])
        app._poll_tts()
        assert app.machine.pending_dialogue.deadline is not None
        _reply_dialogue(app, text, intent, **fields)

    end = time.monotonic() + 2
    while player.requests[-1].name != expected:
        assert time.monotonic() < end
        app._poll_tts()
        time.sleep(.005)
    assert app.stop_operation == "IDLE" and app.mock_workflow.active is None
    assert "[VIRTUAL COMMAND]" not in (before_readback := capsys.readouterr().out)
    readback = player.requests[-1]
    if outcome == "stop":
        from voice_core.stop_detector import StopEvent, StopEventType

        app._handle_stop_event(StopEvent(
            "stop", StopEventType.STOP, "local_whisper_experimental", "정지", "정지",
            "strict-final", 0, time.monotonic(), 0, "IDLE", None, .7, .3,
        ))
        player.event(readback)  # A stale finish cannot start the cancelled task.
    else:
        player.event(readback, kind=outcome)
    app._poll_tts()
    commands = [json.loads(line.removeprefix("[VIRTUAL COMMAND] "))
                for line in (before_readback + capsys.readouterr().out).splitlines()
                if line.startswith("[VIRTUAL COMMAND] ")]
    if outcome != "finished":
        assert not commands and app.mock_workflow.active is None
        assert app._pending_mock_start is None
        return
    assert len(commands) == (0 if scenario == "clear_denied" else 1)
    assert app.stop_operation == {"table": "MOVING", "pour": "POURING", "clear_denied": "IDLE"}[scenario]
    assert bool(app.mock_workflow.active) == (scenario != "clear_denied")
    if scenario == "table":
        assert synthesized == ["네, 2명 준비하겠습니다."]
    if scenario == "pour":
        assert synthesized == [
            "2번 자리에 물을 50% 수위까지 따를까요?",
            "네, 2번 자리에 물을 50퍼센트까지 따르겠습니다.",
        ]
        assert commands[0]["confirmation"] is True


def test_stop_detector_fault_cancels_prompt_and_prevents_further_output(attach_tts):
    from test_run_pipeline import _app

    app = _app()
    player = attach_tts(app)
    _waiting_table(app)
    app._fail_stop_detector(RuntimeError("recognizer failed"))
    assert app.machine.pending_dialogue is None
    assert player.invalidations == [1]
    app._speak(Speech("wake"), "WAKE")
    assert [request.name for request in player.requests] == ["ask_people_or_seats"]


@pytest.mark.parametrize("tail_ms, asset, notice", [(120, "wake", "WAKE"), (900, "retry", "WAKE_RETRY")])
def test_captured_wake_alias_queues_safe_prompt_without_submitting_a_command(
    attach_tts, tail_ms, asset, notice,
):
    from main import _STTResponse
    from test_run_pipeline import FakeLLMWorker, _app
    from voice_core.state_machine import VoiceState, WakeTiming
    from voice_core.stt_client import TranscriptionResult

    app = _app()
    player = attach_tts(app)
    app.llm_worker = FakeLLMWorker()
    session = app.machine.begin_capture()
    app.machine.begin_transcription(session)
    app._handle_response(_STTResponse(
        session, TranscriptionResult("자비있어", 0), None, 0, 0, 1, 0,
        wake_detected=True,
        wake_timing=WakeTiming(10000, 15000, 9000, 15000 + tail_ms * 16, 16000),
    ))
    assert app.machine.state == VoiceState.WAITING_COMMAND
    assert player.requests[-1].name == asset and app.tts.cue.notice == notice
    assert app.machine.waiting_deadline is None
    assert not app.llm_worker.requests
    now = time.monotonic()
    player.event(player.requests[-1], at=now)
    app._poll_tts(now)
    assert app.machine.waiting_deadline == (now + app.tts.tail) + 5


def test_unsupported_notice_and_output_lifecycle_are_reported(attach_tts, capsys):
    from test_run_pipeline import _app

    app = _app()
    player = attach_tts(app)
    app._emit_notice(Notice.COMMAND_REJECTED, validated(Intent.UNKNOWN), "지원하지 않는 요청입니다.")
    request = player.requests[-1]
    assert request.name == "unsupported"
    for kind in ("opening", "started", "finished"):
        player.event(request, kind)
    app._poll_tts()
    output = capsys.readouterr().out
    assert "[TTS REQUEST] notice=COMMAND_REJECTED asset=unsupported" in output
    assert all(f"status={kind} asset=unsupported" in output for kind in ("opening", "started", "finished"))


def test_input_overflow_cancels_active_output_and_drops_stale_prompt(attach_tts, capsys):
    from test_run_pipeline import _app
    from voice_core.state_machine import VoiceState

    app = _app()
    player = attach_tts(app)
    _waiting_table(app)
    request = player.requests[-1]
    player.event(request, "started")
    app.audio.input_overflow_count = 1
    app.audio.last_input_overflow = (3200, 9.5)
    app._abort_for_overflow()
    player.event(request, "cancelled")
    app._poll_tts()
    assert app.machine.state == VoiceState.IDLE
    assert app.machine.pending_dialogue is None and player.invalidations == [1]
    assert app.machine.waiting_deadline is None
    output = capsys.readouterr().out
    assert "queue_overflow=0 input_overflow=1" in output
    assert "reason=audio overflow" in output
    assert "status=cancelled" in output


@pytest.mark.parametrize("verified,asset", [(True, "wake"), (False, "retry")])
def test_followup_repeat_replays_prompt_without_rearming(attach_tts, verified, asset):
    from main import _STTResponse
    from test_run_pipeline import FakeLLMWorker, _app
    from voice_core.state_machine import WakeTiming
    from voice_core.stt_client import TranscriptionResult

    app = _app()
    player = attach_tts(app)
    app.llm_worker = FakeLLMWorker()
    session = app.machine.begin_capture()
    app.machine.begin_transcription(session)
    app.machine.complete_transcription(session, "자비스", wake_detected=True)
    deadline = app.machine.waiting_deadline
    app.machine.begin_capture()
    app.machine.begin_transcription(session)
    app._handle_response(_STTResponse(
        session, TranscriptionResult("샤비쓰", 0), None, 0, 0, 1, 0,
        wake_detected=verified, wake_timing=WakeTiming(3200, 8320, 0, 7680, 16000) if verified else None,
    ))
    assert player.requests[-1].name == asset
    assert app.machine.waiting_deadline == deadline and not app.llm_worker.requests
    player.event(player.requests[-1])
    app._poll_tts()
    assert app.machine.waiting_deadline == deadline


def test_repeat_prompt_is_skipped_if_it_would_be_cut_off(attach_tts):
    from test_run_pipeline import _app

    app = _app()
    player = attach_tts(app)
    session = app.machine.begin_capture()
    app.machine.begin_transcription(session)
    app.machine.complete_transcription(session, "자비스", wake_detected=True)
    deadline = app.machine.waiting_deadline = time.monotonic() + 1.5
    app._speak_within_follow_up("wake", "WAKE_REPEAT", session)
    assert not player.requests
    assert app.machine.waiting_deadline == deadline


def test_reply_budget_restarts_on_clean_frame_after_queue_is_drained(attach_tts, monkeypatch, capsys):
    import numpy as np
    from test_run_pipeline import _app

    app = _app()
    player = attach_tts(app)
    _waiting_table(app)
    now = time.monotonic()
    player.event(player.requests[-1], at=now)
    app._poll_tts(now)
    assert app.machine.pending_dialogue.deadline == (now + app.tts.tail) + 20

    clean_time = now + .4
    monkeypatch.setattr(time, "monotonic", lambda: clean_time)
    app.audio.input_sample_cursor = 640
    app._handle_audio_frame(np.zeros(320, np.int16), 0)
    assert "[VOICE INPUT]" not in capsys.readouterr().out
    app._handle_audio_frame(np.zeros(320, np.int16), 640)
    assert app.machine.pending_dialogue.deadline == clean_time + 20
    assert "[VOICE INPUT] 답변 가능" in capsys.readouterr().out


def test_guard_keeps_first_clean_frame_at_its_sample_index(attach_tts, monkeypatch):
    import numpy as np
    from test_run_pipeline import _app

    app = _app()
    player = attach_tts(app)
    _waiting_table(app)
    now = time.monotonic()
    player.event(player.requests[-1], at=now)
    app._poll_tts(now)
    monkeypatch.setattr(time, "monotonic", lambda: now + 0.4)
    stop_samples = []
    monkeypatch.setattr(app, "_process_stop_frame", lambda frame, index: stop_samples.append(index) or False)
    app.audio.input_sample_cursor = 640
    app._handle_audio_frame(np.ones(320, np.int16), 0)
    app._handle_audio_frame(np.ones(320, np.int16), 320)
    app.audio.input_sample_cursor = 1280
    first = np.full(320, 3, np.int16)
    app._handle_audio_frame(first, 640)
    assert app.buffer.oldest_sample == 640
    np.testing.assert_array_equal(app.buffer.get_samples(640, 960), first)
    assert stop_samples == [0, 320, 640]


def test_short_meal_and_tissue_announcements():
    meal = validated(Intent.SET_TABLE)
    meal = replace(meal, clarification_question="몇 명 준비할까요?")
    assert speech_for(Notice.ASK_PEOPLE_OR_SEATS, meal) == Speech("ask_meal_count", "몇 명 준비할까요?")
    assert speech_for(Notice.COMMAND_READY, validated(Intent.SET_TABLE, people_count=2)).text == "네, 2명 준비하겠습니다."
    assert speech_for(Notice.COMMAND_READY, validated(Intent.FETCH_TISSUE)).text == "네, 휴지 가져오겠습니다."


@pytest.mark.parametrize("asset_name", ["ask_meal_count", "ask_people_or_seats"])
def test_meal_count_question_uses_available_local_audio(tmp_path, asset_name):
    player = FakePlayer()
    player.asset_dir = tmp_path
    write_wav(tmp_path / f"{asset_name}.wav")
    router = TTSRouter(player, SimpleNamespace())
    try:
        router.speak(Speech("ask_meal_count", "몇 명 준비할까요?"), notice="ASK_PEOPLE_OR_SEATS")
        assert player.requests[-1].name == asset_name
    finally:
        router.shutdown()


@pytest.mark.parametrize("intent", [Intent.POUR, Intent.FETCH_TISSUE])
def test_delivery_ready_speech_announces_the_seat(intent):
    validator = CommandValidator(allow_default_pour=True, tissue_requires_seat=True)
    command = validator.validate(
        _intent_analysis(intent, target_seats=[2], beverage=Beverage.WATER if intent == Intent.POUR else None),
        raw_text="2번 자리",
    )
    assert speech_for(Notice.COMMAND_READY, command) == Speech(
        "deliver_to_seat_2", "네, 2번 자리로 가져다드리겠습니다.",
    )
