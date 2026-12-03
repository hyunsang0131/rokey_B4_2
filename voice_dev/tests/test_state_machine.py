import pytest

from voice_core.state_machine import (
    TranscriptionStatus,
    VoiceState,
    VoiceStateMachine,
    strip_leading_wake_phrase,
)


def test_continuous_wake_and_command_returns_to_idle():
    machine = VoiceStateMachine()
    session_id = machine.begin_capture()
    assert machine.begin_transcription(session_id)

    result = machine.complete_transcription(
        session_id,
        "자비스, 물 반만 따라 줘.",
        wake_detected=True,
    )

    assert result.status == TranscriptionStatus.COMMAND
    assert result.command_text == "물 반만 따라 줘."
    assert machine.state == VoiceState.IDLE
    assert [transition.current for transition in machine.transitions] == [
        VoiceState.CAPTURING,
        VoiceState.TRANSCRIBING,
        VoiceState.IDLE,
    ]


def test_wake_only_waits_then_followup_reuses_session():
    machine = VoiceStateMachine(follow_up_timeout_seconds=5)
    session_id = machine.begin_capture()
    machine.begin_transcription(session_id)

    result = machine.complete_transcription(
        session_id,
        "자비스.",
        now=10,
        wake_detected=True,
    )

    assert result.status == TranscriptionStatus.WAITING_COMMAND
    assert machine.state == VoiceState.WAITING_COMMAND
    assert not machine.expire_follow_up(now=14.9)
    assert machine.begin_capture() == session_id
    assert machine.state == VoiceState.CAPTURING


def test_followup_timeout_returns_to_idle_and_discards_session():
    machine = VoiceStateMachine(follow_up_timeout_seconds=5)
    session_id = machine.begin_capture()
    machine.begin_transcription(session_id)
    machine.complete_transcription(
        session_id,
        "자비스",
        now=10,
        wake_detected=True,
    )

    assert not machine.expire_follow_up(now=14.999)
    assert machine.expire_follow_up(now=15)
    assert machine.state == VoiceState.IDLE
    assert machine.session_id is None
    assert machine.last_follow_up_wait_seconds == 5


def test_late_result_cannot_modify_a_new_session():
    machine = VoiceStateMachine()
    old_session = machine.begin_capture()
    machine.fail(old_session, "timeout")
    new_session = machine.begin_capture()
    machine.begin_transcription(new_session)

    result = machine.complete_transcription(old_session, "늦은 응답")

    assert result.status == TranscriptionStatus.STALE
    assert machine.session_id == new_session
    assert machine.state == VoiceState.TRANSCRIBING


def test_wake_prefix_removal_is_literal_and_leading_only():
    assert strip_leading_wake_phrase("자비스, 물.") == "물."
    assert strip_leading_wake_phrase("자비스 – 물.") == "물."
    assert strip_leading_wake_phrase(" 자비스. 물.") == "물."
    assert strip_leading_wake_phrase("Jarvis, 물.") == "물."
    assert strip_leading_wake_phrase("jarvis 물.") == "물."
    assert strip_leading_wake_phrase("자비스야, 물.") is None
    assert strip_leading_wake_phrase("jarvisroad 물.") is None
    assert strip_leading_wake_phrase("그 말은 jarvis다.") is None
    assert strip_leading_wake_phrase("그 말은 자비스다.") is None
    assert strip_leading_wake_phrase("헬로 로키, 물.") is None
    assert strip_leading_wake_phrase("Hello Rocky, 물.") is None
    assert (
        strip_leading_wake_phrase("자비스, 3번 자리에 물 반만 따라 줘")
        == "3번 자리에 물 반만 따라 줘"
    )


@pytest.mark.parametrize(
    ("raw_text", "expected_spelling"),
    [
        ("자비스, 물 주세요.", "자비스"),
        ("Jarvis, 물 주세요.", "Jarvis"),
        ("JARVIS — 물 주세요.", "JARVIS"),
    ],
)
def test_kws_session_strips_supported_leading_spellings(
    raw_text,
    expected_spelling,
):
    machine = VoiceStateMachine()
    session_id = machine.begin_capture()
    machine.begin_transcription(session_id)

    decision = machine.complete_transcription(
        session_id,
        raw_text,
        wake_detected=True,
    )

    assert decision.status == TranscriptionStatus.COMMAND
    assert decision.command_text == "물 주세요."
    assert decision.wake_phrase_removed == expected_spelling


def test_wake_only_variant_enters_waiting_command():
    machine = VoiceStateMachine()
    session_id = machine.begin_capture()
    machine.begin_transcription(session_id)

    decision = machine.complete_transcription(
        session_id,
        "Jarvis.",
        now=10,
        wake_detected=True,
    )

    assert decision.status == TranscriptionStatus.WAITING_COMMAND
    assert decision.wake_phrase_removed == "Jarvis"
    assert machine.state == VoiceState.WAITING_COMMAND


def test_kws_session_strips_korean_wake_only_into_waiting_command():
    machine = VoiceStateMachine()
    session_id = machine.begin_capture()
    machine.begin_transcription(session_id)

    decision = machine.complete_transcription(
        session_id,
        "자비스.",
        now=10,
        wake_detected=True,
    )

    assert decision.status == TranscriptionStatus.WAITING_COMMAND
    assert decision.wake_phrase_removed == "자비스"


def test_wake_spelling_is_preserved_without_kws_event_or_in_sentence_middle():
    no_kws = VoiceStateMachine()
    session_id = no_kws.begin_capture()
    no_kws.begin_transcription(session_id)
    follow_up = no_kws.complete_transcription(
        session_id,
        "자비스",
        wake_detected=False,
    )
    assert follow_up.command_text == "자비스"
    assert follow_up.wake_phrase_removed is None

    with_kws = VoiceStateMachine()
    session_id = with_kws.begin_capture()
    with_kws.begin_transcription(session_id)
    middle = with_kws.complete_transcription(
        session_id,
        "그 말은 자비스라고 했어.",
        wake_detected=True,
    )
    assert middle.command_text == "그 말은 자비스라고 했어."
    assert middle.wake_phrase_removed is None


def test_empty_result_resets_via_error_state():
    machine = VoiceStateMachine()
    session_id = machine.begin_capture()
    machine.begin_transcription(session_id)

    result = machine.complete_transcription(session_id, " ")

    assert result.status == TranscriptionStatus.EMPTY
    assert machine.state == VoiceState.IDLE
    assert [item.current for item in machine.transitions[-2:]] == [
        VoiceState.ERROR,
        VoiceState.IDLE,
    ]


def test_llm_session_moves_through_parsing_and_validation_before_idle():
    machine = VoiceStateMachine()
    session_id = machine.begin_capture()
    machine.begin_transcription(session_id)

    decision = machine.complete_transcription(
        session_id,
        "3번 자리에 물 반만 따라 줘",
        parse_command=True,
    )

    assert decision.command_text == "3번 자리에 물 반만 따라 줘"
    assert machine.state == VoiceState.PARSING
    assert machine.session_id == session_id
    assert machine.begin_validation(session_id)
    assert machine.state == VoiceState.VALIDATING
    assert machine.complete_validation(session_id)
    assert machine.state == VoiceState.IDLE
    assert machine.session_id is None


def test_stale_llm_validation_cannot_change_a_new_session():
    machine = VoiceStateMachine()
    old_session = machine.begin_capture()
    machine.begin_transcription(old_session)
    machine.complete_transcription(
        old_session,
        "네 명 식사 준비해 줘",
        parse_command=True,
    )
    assert machine.fail(old_session, "local_stop")

    new_session = machine.begin_capture()
    machine.begin_transcription(new_session)
    machine.complete_transcription(
        new_session,
        "두 명 식사 준비해 줘",
        parse_command=True,
    )

    assert not machine.begin_validation(old_session)
    assert machine.session_id == new_session
    assert machine.state == VoiceState.PARSING


@pytest.mark.parametrize(
    "text, tail, expected_recovery, expected_command",
    [
        ("자비스", 300, None, None),
        ("자비있어.", 120, "wake_only_alias", None),
        ("자비 있어!", 120, "wake_only_alias", None),
        ("자비있어", 1200, "repeat_command", None),
        ("자비있어, 물 반만 따라 줘", 1400, "repeat_command", None),
        ("낯선 소리", 100, "repeat_command", None),
        ("", 100, "repeat_command", None),
        ("Jarvis, 세 명 식사 준비해 줘", 1200, None, "세 명 식사 준비해 줘"),
        ("자비스, 2번 자리에 물 반만 따라 줘", 1300, None, "2번 자리에 물 반만 따라 줘"),
        ("3번 자리에 물을 반만 따라 줘", 1300, None, "3번 자리에 물을 반만 따라 줘"),
        ("명령 중간에 자비스라고 말했어", 1200, None, "명령 중간에 자비스라고 말했어"),
    ],
)
def test_wake_recovery_preserves_commands_or_asks_again(text, tail, expected_recovery, expected_command):
    from voice_core.state_machine import WakeTiming

    machine = VoiceStateMachine()
    session = machine.begin_capture()
    assert machine.begin_transcription(session)
    result = machine.complete_transcription(
        session, text, wake_detected=True, parse_command=True,
        wake_timing=WakeTiming(10000, 15000, 9000, 15000 + tail * 16, 16000),
    )
    assert result.wake_recovery == expected_recovery
    assert result.command_text == expected_command
    assert result.status == (TranscriptionStatus.WAITING_COMMAND if expected_command is None
                             else TranscriptionStatus.COMMAND)


@pytest.mark.parametrize("timing", [None, "no overlap"])
def test_alias_without_verified_vad_overlap_reasks(timing):
    from voice_core.state_machine import WakeTiming

    machine = VoiceStateMachine()
    session = machine.begin_capture()
    machine.begin_transcription(session)
    observation = WakeTiming(10000, 15000, 16000, 18000, 16000) if timing else None
    assert machine.complete_transcription(
        session, "자비있어", wake_detected=True, wake_timing=observation,
    ).wake_recovery == "repeat_command"


def test_followup_transcript_is_not_treated_as_wake_alias():
    machine = VoiceStateMachine()
    session = machine.begin_capture()
    machine.begin_transcription(session)
    decision = machine.complete_transcription(session, "자비있어", wake_detected=False)
    assert decision.command_text == "자비있어" and decision.wake_recovery is None


@pytest.mark.parametrize("text,timing,expected", [
    ("차비스", (37120, 42240, 34304, 41472), "wake_only_alias"),
    ("사비스", (608320, 613440, 604608, 611776), "wake_only_alias"),
    ("사비스, 식탁 정리해 줘", (608320, 613440, 604608, 611776), "repeat_command"),
    ("하비스", (202560, 207680, 197440, 205632), "wake_only_alias"),
    ("하비스, 물 따라 줘", (202560, 207680, 197440, 205632), "repeat_command"),
    ("차비스", (20000, 26000, 1000, 25000), "repeat_command"),
    ("차비스", (5000, 26000, 1000, 25000), "repeat_command"),
])
def test_observed_jarvis_aliases_need_bounded_voiced_span_and_position(text, timing, expected):
    from voice_core.state_machine import WakeTiming

    machine = VoiceStateMachine()
    session = machine.begin_capture()
    machine.begin_transcription(session)
    result = machine.complete_transcription(
        session, text, wake_detected=True, wake_timing=WakeTiming(*timing, 16000),
    )
    assert result.wake_recovery == expected
    assert result.status == TranscriptionStatus.WAITING_COMMAND


@pytest.mark.parametrize("alias", [
    "자비있어", "자비 있어", "차비스", "하비스", "자비", "차비", "샤비쓰", "사비스",
    "자비쓰", "쟈비스", "쟈비쓰", "샤비스", "자비즈", "차비쓰", "하비쓰",
])
def test_registered_alias_requires_kws_and_whole_short_utterance(alias):
    from voice_core.state_machine import WakeTiming

    timing = WakeTiming(3200, 8320, 0, 7680, 16000)
    for detected in (False, True):
        machine = VoiceStateMachine()
        session = machine.begin_capture()
        machine.begin_transcription(session)
        result = machine.complete_transcription(
            session, f"「{alias}！」", wake_detected=detected, wake_timing=timing,
        )
        assert result.status == (TranscriptionStatus.WAITING_COMMAND if detected
                                 else TranscriptionStatus.COMMAND)
        assert result.wake_recovery == ("wake_only_alias" if detected else None)


@pytest.mark.parametrize("text,expected", [
    ("차비스, 세 명 식사 준비해 줘", "세 명 식사 준비해 줘"),
    ("「자 비 쓰」 2번 자리에 물 반만 따라 줘", "2번 자리에 물 반만 따라 줘"),
    ("「jArViS」 세 명 식사 준비해 줘", "세 명 식사 준비해 줘"),
    ("차비, 세 명 식사 준비해 줘", None),
    ("대화 중에 하비스 라고 말했어", "대화 중에 하비스 라고 말했어"),
])
def test_alias_prefix_recovers_only_with_command_evidence(text, expected):
    from voice_core.state_machine import WakeTiming

    machine = VoiceStateMachine()
    session = machine.begin_capture()
    machine.begin_transcription(session)
    result = machine.complete_transcription(
        session, text, wake_detected=True, parse_command=True,
        wake_timing=WakeTiming(3200, 8320, 0, 32000, 16000),
    )
    assert result.command_text == expected


def test_logged_kws_delay_is_bounded_and_long_early_speech_is_not_discarded():
    from voice_core.state_machine import WakeTiming

    assert WakeTiming(258880, 264000, 247104, 254784, 16000).supports_wake_only_alias
    assert not WakeTiming(44800, 49920, 19456, 50688, 16000).supports_wake_only_alias
    assert not WakeTiming(260000, 265120, 247104, 254784, 16000).supports_wake_only_alias


@pytest.mark.parametrize("detected", [True, False])
def test_repeated_wake_never_extends_existing_deadline(detected):
    from voice_core.state_machine import WakeTiming

    machine = VoiceStateMachine()
    session = machine.begin_capture()
    machine.begin_transcription(session)
    machine.complete_transcription(session, "자비스", now=10, wake_detected=True)
    for now in (11, 13):
        machine.begin_capture()
        machine.begin_transcription(session)
        result = machine.complete_transcription(
            session, "샤비쓰", now=now, wake_detected=detected,
            wake_timing=WakeTiming(3200, 8320, 0, 7680, 16000), parse_command=True,
        )
        assert result.wake_recovery == ("repeat_wake" if detected else "unverified_repeat")
        assert result.command_text is None
        assert machine.waiting_deadline == 15
    assert machine.expire_follow_up(now=15)


def test_embedded_jarvis_with_initial_kws_reasks_without_submitting_preroll():
    machine = VoiceStateMachine()
    session = machine.begin_capture()
    machine.begin_transcription(session)
    result = machine.complete_transcription(
        session, "짚고, 자비스 트래블 슈팅 했던 것들도 약간 메모장에다가 자비스",
        wake_detected=True, parse_command=True,
    )
    assert result.wake_recovery == "repeat_command"
    assert result.command_text is None
    assert machine.state == VoiceState.WAITING_COMMAND


def test_saved_jarvis_alias_transcripts_require_confirmed_timing():
    from voice_core.state_machine import WakeTiming

    for text, samples, recoverable in (
        ("아베스", (113920, 119040, 101888, 108544), False),
        ("짜비스?", (696640, 701760, 694016, 699648), True),
    ):
        for trusted in (True, False):
            machine = VoiceStateMachine()
            session = machine.begin_capture()
            machine.begin_transcription(session)
            decision = machine.complete_transcription(
                session, text, wake_detected=trusted, wake_timing=WakeTiming(*samples, 16000)
            )
            assert (decision.wake_recovery == "wake_only_alias") == (trusted and recoverable)


def test_open_command_window_keeps_command_with_false_wake_match_at_speech_end():
    from voice_core.state_machine import WakeTiming

    machine = VoiceStateMachine()
    session = machine.begin_capture()
    machine.begin_transcription(session)
    machine.complete_transcription(session, "자비스", now=10, wake_detected=True)
    machine.begin_capture()
    machine.begin_transcription(session)

    result = machine.complete_transcription(
        session, "휴지 가져가줘.", now=11, wake_detected=True, parse_command=True,
        wake_timing=WakeTiming(635200, 640320, 622400, 635712, 16000),
    )

    assert result.command_text == "휴지 가져가줘."
    assert machine.state == VoiceState.PARSING


@pytest.mark.parametrize("wake_text", ["헬로 로키", "헬로로키", "Hello Rocky"])
def test_configured_hello_rocky_wake_opens_follow_up_and_strips_combined_command(wake_text):
    machine = VoiceStateMachine(wake_phrases=("헬로 로키", "hello rocky"))
    session = machine.begin_capture()
    machine.begin_transcription(session)
    result = machine.complete_transcription(session, wake_text, now=10, wake_detected=True)
    assert result.status == TranscriptionStatus.WAITING_COMMAND
    assert not machine.has_leading_wake("자비스")

    machine.begin_capture()
    machine.begin_transcription(session)
    result = machine.complete_transcription(
        session, f"{wake_text}, 휴지 가져다줘.", wake_detected=True, parse_command=True,
    )
    assert result.command_text == "휴지 가져다줘."


def test_hello_rocky_observed_alias_recovers_with_verified_wake_timing():
    from voice_core.state_machine import WakeTiming

    machine = VoiceStateMachine(wake_phrases=("헬로 로키", "hello rocky"))
    session = machine.begin_capture()
    machine.begin_transcription(session)
    result = machine.complete_transcription(
        session, "헬로우 루키.", wake_detected=True,
        wake_timing=WakeTiming(3200, 8320, 0, 7680, 16000),
    )
    assert result.status == TranscriptionStatus.WAITING_COMMAND
    assert result.wake_recovery == "wake_only_alias"
