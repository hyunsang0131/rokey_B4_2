import pytest

from voice_core.command_schema import (
    Beverage,
    Intent,
    IntentAnalysis,
    PourMode,
    ValidationStatus,
)
from voice_core.command_validator import CommandValidator
from voice_core.speaker_resolver import (
    SpeakerObservation,
    SpeakerResolver,
)
from voice_core.stop_detector import OperationState


def _analysis(intent=Intent.UNKNOWN, **overrides):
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


def _validate(analysis, *, raw_text="요청 문장", **kwargs):
    return CommandValidator().validate(
        analysis,
        raw_text=raw_text,
        session_id="session-1",
        **kwargs,
    )


@pytest.mark.parametrize(
    ("analysis", "expected_count", "expected_seats"),
    [
        (_analysis(Intent.SET_TABLE, people_count=1), 1, (1,)),
        (_analysis(Intent.SET_TABLE, people_count=2), 2, (1, 2)),
        (_analysis(Intent.SET_TABLE, people_count=3), 3, (1, 2, 3)),
        (_analysis(Intent.SET_TABLE, target_seats=[3]), None, (3,)),
        (_analysis(Intent.SET_TABLE, target_seats=[1, 2]), None, (1, 2)),
    ],
)
def test_set_table_accepts_supported_people_or_explicit_seats(
    analysis,
    expected_count,
    expected_seats,
):
    command = _validate(analysis)

    assert command.validation_status == ValidationStatus.READY
    assert command.people_count == expected_count
    assert command.target_seats == expected_seats


@pytest.mark.parametrize(
    ("overrides", "status"),
    [
        ({}, ValidationStatus.CLARIFY),
        ({"people_count": 4}, ValidationStatus.REJECT),
        ({"people_count": 5}, ValidationStatus.REJECT),
        ({"target_seats": [4]}, ValidationStatus.REJECT),
        ({"target_seats": [7]}, ValidationStatus.REJECT),
        ({"target_seats": [1, 1]}, ValidationStatus.REJECT),
        (
            {"people_count": 1, "target_seats": [1, 2]},
            ValidationStatus.CLARIFY,
        ),
    ],
)
def test_set_table_missing_invalid_and_conflicting_values(overrides, status):
    command = _validate(_analysis(Intent.SET_TABLE, **overrides))

    assert command.validation_status == status


def test_set_table_clarification_uses_natural_korean():
    command = _validate(_analysis(Intent.SET_TABLE))

    assert command.validation_status == ValidationStatus.CLARIFY
    assert command.missing_fields == ("people_count_or_target_seats",)
    assert command.clarification_question == (
        "몇 명 또는 몇 번 자리를 준비할까요?"
    )


def test_pour_with_complete_values_requires_confirmation_by_default():
    command = _validate(
        _analysis(
            Intent.POUR,
            target_seats=[2],
            beverage=Beverage.WATER,
            target_ratio=0.5,
            pour_mode=PourMode.TARGET_LEVEL,
        )
    )

    assert command.validation_status == ValidationStatus.CONFIRM_REQUIRED
    assert command.requires_confirmation
    assert command.clarification_question == "2번 자리에 물을 50% 수위까지 따를까요?"


def test_water_confirmation_uses_correct_korean_object_particle():
    command = _validate(
        _analysis(
            Intent.POUR,
            target_seats=[2],
            beverage=Beverage.WATER,
            target_ratio=0.5,
            pour_mode=PourMode.TARGET_LEVEL,
        )
    )

    assert command.clarification_question == "2번 자리에 물을 50% 수위까지 따를까요?"


@pytest.mark.parametrize(
    ("overrides", "status"),
    [
        ({}, ValidationStatus.CLARIFY),
        ({"target_ratio": 0.0}, ValidationStatus.REJECT),
        ({"target_ratio": -0.1}, ValidationStatus.REJECT),
        ({"target_ratio": 1.5}, ValidationStatus.REJECT),
        ({"target_seats": [3]}, ValidationStatus.REJECT),
        (
            {
                "target_seats": [1, 2],
                "beverage": Beverage.WATER,
                "target_ratio": 0.5,
                "pour_mode": PourMode.TARGET_LEVEL,
            },
            ValidationStatus.REJECT,
        ),
        (
            {
                "target_seats": [2],
                "beverage": Beverage.WATER,
                "target_ratio": 0.1,
                "pour_mode": PourMode.UNTIL_STOP,
            },
            ValidationStatus.REJECT,
        ),
    ],
)
def test_pour_missing_or_unsafe_values_are_not_ready(overrides, status):
    base = {}
    if overrides:
        base.update(
            target_seats=[1],
            beverage=Beverage.WATER,
            target_ratio=0.5,
            pour_mode=PourMode.TARGET_LEVEL,
        )
        base.update(overrides)
    command = _validate(_analysis(Intent.POUR, **base))

    assert command.validation_status == status


def test_until_stop_is_clarified_until_safe_termination_exists():
    command = _validate(
        _analysis(
            Intent.POUR,
            target_seats=[2],
            beverage=Beverage.WATER,
            pour_mode=PourMode.UNTIL_STOP,
        )
    )

    assert command.validation_status == ValidationStatus.CLARIFY
    assert "safe_termination_interface" in command.missing_fields
    assert "몇 퍼센트까지" in command.clarification_question
    assert command.safety_block_reason == (
        "UNTIL_STOP 차단: 안전한 종료 인터페이스가 확정되지 않았습니다."
    )


def test_ambiguous_missing_beverage_gets_specific_question_and_keeps_other_fields():
    command = _validate(
        _analysis(
            Intent.POUR,
            target_seats=[2],
            pour_mode=PourMode.UNTIL_STOP,
            ambiguous=True,
        )
    )

    assert command.validation_status == ValidationStatus.CLARIFY
    assert "beverage" in command.missing_fields
    assert "target_ratio" in command.missing_fields
    assert "safe_termination_interface" in command.missing_fields
    assert command.clarification_question == (
        "2번 자리에 물을 따라 드릴까요? 물이라고 말씀해 주세요."
    )


def test_ambiguous_missing_ratio_gets_specific_question_without_guessing_amount():
    command = _validate(
        _analysis(
            Intent.POUR,
            target_seats=[2],
            beverage=Beverage.WATER,
            pour_mode=PourMode.TARGET_LEVEL,
            ambiguous=True,
        )
    )

    assert command.validation_status == ValidationStatus.CLARIFY
    assert command.target_ratio is None
    assert "target_ratio" in command.missing_fields
    assert command.clarification_question == (
        "2번 자리에 물을 몇 퍼센트까지 따라 드릴까요?"
    )


def test_missing_seat_asks_which_seat_before_any_inference():
    command = _validate(
        _analysis(
            Intent.POUR,
            beverage=Beverage.WATER,
            target_ratio=0.5,
            pour_mode=PourMode.TARGET_LEVEL,
        )
    )

    assert command.validation_status == ValidationStatus.CLARIFY
    assert command.clarification_question == "몇 번 자리에 물을 따라 드릴까요?"


def test_invalid_ratio_is_rejected_even_when_analysis_is_ambiguous():
    command = _validate(
        _analysis(
            Intent.POUR,
            target_seats=[2],
            beverage=Beverage.WATER,
            target_ratio=1.5,
            pour_mode=PourMode.TARGET_LEVEL,
            ambiguous=True,
        )
    )

    assert command.validation_status == ValidationStatus.REJECT


def test_speaker_hint_is_fallback_only_and_requires_configured_trust():
    resolver = SpeakerResolver(confidence_threshold=0.8, maximum_age_seconds=1.0)
    validator = CommandValidator(
        pour_requires_confirmation=False,
        speaker_resolver=resolver,
    )
    analysis = _analysis(
        Intent.POUR,
        beverage=Beverage.WATER,
        target_ratio=0.5,
        pour_mode=PourMode.TARGET_LEVEL,
    )
    observation = SpeakerObservation(1, 0.9, observed_monotonic=10.0)

    inferred = validator.validate(
        analysis,
        raw_text="물 반만 따라 줘",
        speaker_observation=observation,
        now=10.5,
    )
    explicit = validator.validate(
        _analysis(
            Intent.POUR,
            target_seats=[2],
            beverage=Beverage.WATER,
            target_ratio=0.5,
            pour_mode=PourMode.TARGET_LEVEL,
        ),
        raw_text="2번 자리에 물 반만 따라 줘",
        speaker_observation=observation,
        now=10.5,
    )

    assert inferred.target_seats == (1,)
    assert inferred.validation_status == ValidationStatus.READY
    assert explicit.target_seats == (2,)


@pytest.mark.parametrize(
    "observation",
    [
        None,
        SpeakerObservation(3, 0.9, observed_monotonic=1.0, speaker_count=2),
        SpeakerObservation(3, 0.4, observed_monotonic=10.0),
        SpeakerObservation(7, 0.9, observed_monotonic=10.0),
        SpeakerObservation(3, 0.9, observed_monotonic=8.0),
    ],
)
def test_untrusted_or_missing_speaker_data_never_guesses_a_seat(observation):
    validator = CommandValidator(
        speaker_resolver=SpeakerResolver(0.8, maximum_age_seconds=1.0),
    )
    command = validator.validate(
        _analysis(
            Intent.POUR,
            beverage=Beverage.WATER,
            target_ratio=0.5,
            pour_mode=PourMode.TARGET_LEVEL,
        ),
        raw_text="물 반만 따라 줘",
        speaker_observation=observation,
        now=10.0,
    )

    assert command.validation_status == ValidationStatus.CLARIFY
    assert command.target_seats == ()
    assert "target_seat" in command.missing_fields


def test_clear_table_always_requires_meal_completion_confirmation():
    command = _validate(_analysis(Intent.CLEAR_TABLE))

    assert command.validation_status == ValidationStatus.CONFIRM_REQUIRED
    assert command.requires_confirmation
    assert command.clarification_question == "모든 분이 식사를 마치셨나요?"


@pytest.mark.parametrize(
    ("intent", "state", "status"),
    [
        (Intent.SET_TABLE, OperationState.MOVING, ValidationStatus.REJECT),
        (Intent.POUR, OperationState.POURING, ValidationStatus.REJECT),
        (Intent.SET_TABLE, "ERROR", ValidationStatus.REJECT),
        (Intent.STOP, OperationState.IDLE, ValidationStatus.READY),
        (Intent.STOP, OperationState.MOVING, ValidationStatus.READY),
        (Intent.STOP_POUR, OperationState.IDLE, ValidationStatus.REJECT),
        (Intent.STOP_POUR, OperationState.POURING, ValidationStatus.READY),
        (
            Intent.RESUME,
            OperationState.STOPPED,
            ValidationStatus.CONFIRM_REQUIRED,
        ),
        (Intent.RESUME, OperationState.IDLE, ValidationStatus.REJECT),
    ],
)
def test_operation_state_gates_work_and_stop_intents(intent, state, status):
    command = _validate(
        _analysis(intent),
        operation_state=state,
        stop_latched=False,
    )

    assert command.validation_status == status


@pytest.mark.parametrize(
    ("overrides", "status"),
    [
        ({"negated": True}, ValidationStatus.REJECT),
        ({"multiple_intents": True}, ValidationStatus.REJECT),
        ({"ambiguous": True}, ValidationStatus.CLARIFY),
        ({"unsupported_parameter": True}, ValidationStatus.REJECT),
    ],
)
def test_unsafe_ambiguity_and_unsupported_flags_are_not_ready(overrides, status):
    command = _validate(_analysis(Intent.POUR, **overrides))

    assert command.validation_status == status


def test_short_confirmation_is_rejected_without_matching_active_command():
    command = _validate(_analysis(Intent.CONFIRM, confirmation=True))

    assert command.validation_status == ValidationStatus.REJECT
    assert "활성 명령" in command.rejection_reason


def test_confirmation_is_linked_only_to_an_active_command_in_same_session():
    command = _validate(
        _analysis(Intent.CONFIRM, confirmation=True),
        active_dialogue_session_id="session-1",
        active_command_id="command-7",
    )

    assert command.validation_status == ValidationStatus.READY
    assert command.related_command_id == "command-7"


def test_confirmation_from_a_different_session_is_rejected():
    command = _validate(
        _analysis(Intent.CONFIRM, confirmation=True),
        active_dialogue_session_id="other-session",
        active_command_id="command-7",
    )

    assert command.validation_status == ValidationStatus.REJECT
    assert command.related_command_id is None


@pytest.mark.parametrize(
    ("state", "active_command_id", "status"),
    [
        (OperationState.IDLE, None, ValidationStatus.REJECT),
        (OperationState.MOVING, None, ValidationStatus.READY),
        (OperationState.IDLE, "command-7", ValidationStatus.READY),
    ],
)
def test_cancel_requires_an_active_task_or_matching_dialogue(
    state,
    active_command_id,
    status,
):
    kwargs = {}
    if active_command_id is not None:
        kwargs.update(
            active_dialogue_session_id="session-1",
            active_command_id=active_command_id,
        )
    command = _validate(
        _analysis(Intent.CANCEL),
        operation_state=state,
        **kwargs,
    )

    assert command.validation_status == status
    if active_command_id is not None:
        assert command.related_command_id == active_command_id


@pytest.mark.parametrize(
    ("state", "expected_status"),
    [
        (OperationState.IDLE, ValidationStatus.REJECT),
        (OperationState.POURING, ValidationStatus.READY),
    ],
)
def test_negated_pour_is_a_stop_pour_candidate_only_while_pouring(
    state,
    expected_status,
):
    analysis = _analysis(
        Intent.POUR,
        beverage=Beverage.WATER,
        negated=True,
    )
    command = CommandValidator().validate(
        analysis,
        raw_text="물 따르지 마",
        session_id="session-1",
        operation_state=state,
    )

    assert command.validation_status == expected_status
    if expected_status == ValidationStatus.READY:
        assert command.intent == Intent.STOP_POUR
        assert command.negated
        assert command.target_seats == ()


def test_exact_negated_pour_phrase_can_stop_without_creating_a_pour_command():
    validator = CommandValidator()
    exact = validator.validate(
        _analysis(
            Intent.POUR,
            beverage=Beverage.WATER,
            negated=True,
            ambiguous=True,
        ),
        raw_text="물 따르지 마",
        operation_state=OperationState.POURING,
    )
    assert exact.validation_status == ValidationStatus.READY
    assert exact.intent == Intent.STOP_POUR
    assert not exact.ambiguous

    unrelated = (
        (
            "물 따르지 말고 더 따라 줘",
            _analysis(Intent.POUR, beverage=Beverage.WATER, negated=True),
        ),
        (
            "물 따르지 마",
            _analysis(
                Intent.POUR,
                beverage=None,
                negated=True,
            ),
        ),
        (
            "물 따르지 마",
            _analysis(
                Intent.POUR,
                target_seats=[2],
                beverage=Beverage.WATER,
                negated=True,
            ),
        ),
        (
            "멈추지 마",
            _analysis(Intent.STOP, negated=True),
        ),
    )
    for raw_text, analysis in unrelated:
        command = validator.validate(
            analysis,
            raw_text=raw_text,
            operation_state=OperationState.POURING,
        )
        assert command.validation_status == ValidationStatus.REJECT
        assert command.intent != Intent.STOP_POUR


def test_resume_candidate_does_not_clear_stop_latch():
    command = _validate(
        _analysis(Intent.RESUME),
        operation_state=OperationState.STOPPED,
        stop_latched=True,
    )

    assert command.validation_status == ValidationStatus.CONFIRM_REQUIRED
    assert command.intent == Intent.RESUME
    assert command.requires_confirmation
    assert "Voice Node는 정지 latch를 해제하지 않습니다." in (
        command.clarification_question
    )



@pytest.mark.parametrize("text", ["포도주스 따라 줘", "오렌지 쥬스를 따라 줘"])
def test_pour_rejects_unsupported_juice_even_when_model_returns_water(text):
    command = _validate(_analysis(Intent.POUR, beverage=Beverage.WATER, target_seats=[1],
                                  target_ratio=.5, pour_mode=PourMode.TARGET_LEVEL),
                        raw_text=text)
    assert command.validation_status == ValidationStatus.REJECT


def test_default_water_delivery_rejects_fourth_seat():
    result = CommandValidator(allow_default_pour=True).validate(
        _analysis(Intent.POUR, beverage=Beverage.WATER, target_seats=[4]), raw_text="4번 자리에 물 따라줘",
    )
    assert result.validation_status == ValidationStatus.REJECT
    assert result.rejection_code == "SEAT_LIMIT"


def test_operating_stop_policy_disables_only_pour_stop():
    validator = CommandValidator(allow_pour_stop=False)
    for intent, text, fields in [
        (Intent.STOP_POUR, "그만 따라", {}),
        (Intent.POUR, "물 따르지 마", {"beverage": Beverage.WATER, "negated": True}),
    ]:
        result = validator.validate(_analysis(intent, **fields), raw_text=text,
                                    operation_state=OperationState.POURING)
        assert result.validation_status == ValidationStatus.REJECT
    result = validator.validate(_analysis(Intent.STOP), raw_text="정지",
                                operation_state=OperationState.POURING)
    assert result.validation_status == ValidationStatus.READY


def test_tissue_delivery_rejects_invalid_seat():
    for seats in ([4], [1, 2]):
        result = CommandValidator(tissue_requires_seat=True).validate(
            _analysis(Intent.FETCH_TISSUE, target_seats=seats), raw_text="휴지 가져와",
        )
        assert result.validation_status == ValidationStatus.REJECT


def test_delivery_profile_checks_explicit_pour_level_without_a_second_confirmation():
    validator = CommandValidator(allow_default_pour=True, pour_requires_confirmation=True)
    request = _analysis(Intent.POUR, beverage=Beverage.WATER, target_seats=[2],
                        target_ratio=0.5, pour_mode=PourMode.TARGET_LEVEL)
    result = validator.validate(request, raw_text="2번 자리로 물 반만 따라줘")
    assert result.validation_status == ValidationStatus.READY
    assert result.requires_confirmation is False
    assert result.target_ratio == 0.5
    invalid = request.model_copy(update={"target_ratio": 1.5})
    assert validator.validate(invalid, raw_text="2번 자리로 물 150% 따라줘").validation_status == ValidationStatus.REJECT
