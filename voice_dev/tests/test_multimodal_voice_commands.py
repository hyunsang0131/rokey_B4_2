import queue
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from test_run_pipeline import (
    FakeLLMWorker, _app, _intent_analysis, _llm_response, _reply_dialogue,
    _submit_stt_result_for_llm, _virtual_commands,
)
from voice_core.command_schema import Intent, IntentAnalysis, ObjectSelection, TableRegion, ValidationStatus
from voice_core.command_validator import CommandValidator
from voice_core.dialogue import Notice, exact_clarification, exact_task_request, question_for, reply_transcription_prompt
from voice_core.mock_workflow import MockWorkflow
from voice_core.tts_router import Completion, Cue, Speech, speech_for


@pytest.mark.parametrize(("text", "status", "seats", "region"), [
    ("1명준비해줘", ValidationStatus.READY, (1,), None),
    ("2명 준비해 줘", ValidationStatus.READY, (1, 2), None),
    ("3명 준비해 줘", ValidationStatus.READY, (1, 2, 3), None),
    ("식탁 왼쪽 얼룩 닦아 줘", ValidationStatus.READY, (), TableRegion.LEFT),
    ("식탁 오른쪽 얼룩 닦아 줘", ValidationStatus.READY, (), TableRegion.RIGHT),
    ("식탁 중앙 얼룩 닦아 줘", ValidationStatus.READY, (), TableRegion.CENTER),
    ("2번 자리 얼룩 닦아 줘", ValidationStatus.READY, (2,), None),
    ("2번 자리에 물 반만 따라 줘", ValidationStatus.CONFIRM_REQUIRED, (2,), None),
])
def test_meal_voice_requests_validate_with_integration_targets(text, status, seats, region):
    analysis = exact_task_request(text)
    assert analysis is not None
    command = CommandValidator().validate(analysis, raw_text=text)
    assert command.validation_status == status
    assert command.target_seats == seats
    assert command.target_region == region


@pytest.mark.parametrize("intent,fields,question", [
    (Intent.SELECT_OBJECT, {}, Notice.ASK_OBJECT),
    (Intent.MOVE_OBJECT, {"object_id": "BOWL-2"}, Notice.ASK_LOCATION),
    (Intent.WIPE_TABLE, {}, Notice.ASK_LOCATION),
    (Intent.WIPE_TABLE, {"target_seats": [2], "target_region": TableRegion.LEFT}, Notice.ASK_LOCATION),
    (Intent.MOVE_OBJECT, {"object_id": "BOWL-2", "target_seats": [2], "ambiguous": True}, Notice.ASK_OBJECT),
])
def test_missing_or_conflicting_inputs_open_scoped_voice_question(intent, fields, question):
    command = CommandValidator().validate(_intent_analysis(intent, **fields), raw_text="작업")
    assert question_for(command) is question
    assert speech_for(question, command).text == command.clarification_question
    if fields.get("ambiguous"):
        assert not command.target_seats


@pytest.mark.parametrize(("text", "region", "seats"), [
    ("왼쪽", TableRegion.LEFT, []),
    ("오른쪽으로요", TableRegion.RIGHT, []),
    ("식탁 중앙으로 해줘.", TableRegion.CENTER, []),
    ("가운데요", TableRegion.CENTER, []),
    ("2번 자리로", None, [2]),
    ("4번이요", None, [4]),
])
def test_location_reply_resolves_locally_and_preserves_pending_task(text, region, seats, capsys):
    from test_run_pipeline import _capture_dialogue_reply

    app = _app()
    app.confirm_general_commands = app.local_clarification = True
    app.llm_worker = FakeLLMWorker()
    app.command_validator = CommandValidator()
    session = _submit_stt_result_for_llm(app)
    app._handle_llm_response(_llm_response(
        app.active_llm_request_id, session, _intent_analysis(Intent.MOVE_OBJECT, object_id="PLATE-2"),
        raw_text="2번 접시 옮겨 줘",
    ))
    pending = app.machine.pending_dialogue
    prompt = reply_transcription_prompt(pending)
    assert all(option in prompt for option in ("왼쪽", "오른쪽", "중앙", "4번 자리"))
    assert exact_clarification(pending, "왼쪽이나 중앙") is None
    app._handle_response(_capture_dialogue_reply(app, text))
    reply = app.llm_worker.responses.get_nowait()
    assert reply.source == "local_clarification"
    app._handle_llm_response(reply)
    pending = app.machine.pending_dialogue
    assert pending.question == Notice.CONFIRM_COMMAND
    assert pending.command.object_id == "PLATE-2"
    assert pending.command.target_region == region
    assert list(pending.command.target_seats) == seats
    assert not _virtual_commands(capsys.readouterr().out)


def test_resolves_only_explicit_selection_reference_and_preserves_provenance():
    validator = CommandValidator()
    selection = ObjectSelection("BOWL-2", "gesture", "observation-1")
    request = _intent_analysis(Intent.MOVE_OBJECT, use_selected_object=True, target_seats=[3])
    assert question_for(validator.validate(request, raw_text="옮겨")) == Notice.ASK_OBJECT
    command = validator.validate(request, raw_text="옮겨", object_selection=selection)
    assert command.validation_status == ValidationStatus.READY
    assert command.object_id == "BOWL-2" and command.object_selection == selection
    assert validator.validate(request, raw_text="옮겨", stop_latched=True,
                              object_selection=selection).validation_status == ValidationStatus.REJECT


@pytest.mark.parametrize("intent,fields", [
    (Intent.FETCH_TISSUE, {}),
    (Intent.WIPE_TABLE, {"target_region": TableRegion.LEFT}),
    (Intent.WIPE_TABLE, {"target_seats": [2]}),
    (Intent.SELECT_OBJECT, {"object_id": "BOWL-2"}),
    (Intent.MOVE_OBJECT, {"object_id": "BOWL-2", "target_region": TableRegion.RIGHT}),
])
def test_new_commands_start_mock_only_after_validation(intent, fields):
    command = CommandValidator().validate(_intent_analysis(intent, **fields), raw_text="작업")
    workflow = MockWorkflow()
    assert workflow.start(command, "IDLE", False) == "MOVING"
    assert speech_for(Notice.COMMAND_READY, command).asset == "command_readback"
    assert workflow.selection is None
    workflow.finish("COMPLETED")
    assert bool(workflow.selection) == (intent == Intent.SELECT_OBJECT)


def test_mock_move_collects_object_then_position_and_finishes(capsys):
    app = _app()
    app.llm_worker = FakeLLMWorker()
    app.command_validator = CommandValidator()
    app.mock_workflow = MockWorkflow()
    session = _submit_stt_result_for_llm(app)
    app._handle_llm_response(_llm_response(app.active_llm_request_id, session,
                                          _intent_analysis(Intent.MOVE_OBJECT)))
    assert app.machine.pending_dialogue.question == Notice.ASK_OBJECT
    _reply_dialogue(app, "2번 그릇", Intent.PROVIDE_INFO, object_id="BOWL-2")
    assert app.machine.pending_dialogue.question == Notice.ASK_LOCATION
    cue = Cue("readback", None, 0, session, None, Notice.COMMAND_READY.value, None)
    app.tts = SimpleNamespace(generation=0, poll=lambda now: Completion(cue, now))
    app._tts_audio_blocked = True
    app._speak = lambda *args, **kwargs: cue
    _reply_dialogue(app, "오른쪽", Intent.PROVIDE_INFO, target_region=TableRegion.RIGHT)
    assert app.mock_workflow.active is None
    app._poll_tts()
    command, = _virtual_commands(capsys.readouterr().out)
    assert command["object_id"] == "BOWL-2" and command["target_region"] == "RIGHT"
    assert app.stop_operation == "MOVING"
    controls = queue.Queue()
    controls.put("progress")
    controls.put("complete")
    assert not app._poll_stop_controls(controls)
    assert app.stop_operation == "IDLE"
    assert "COMPLETED" in capsys.readouterr().out


def test_openai_schema_requires_new_fields_without_defaults():
    from openai.lib._pydantic import to_strict_json_schema

    schema = to_strict_json_schema(IntentAnalysis)
    for key in ("object_id", "target_region", "use_selected_object"):
        assert key in schema["required"]
        assert "default" not in schema["properties"][key]


@pytest.mark.parametrize("returning", [None, "HOME", "CONTAINER"])
def test_mock_motion_only_listens_for_stop_and_stays_quiet(returning, capsys):
    app = _app()
    app.llm_worker = FakeLLMWorker()
    app.command_validator = CommandValidator()
    app.mock_workflow = MockWorkflow()
    command = app.command_validator.validate(_intent_analysis(Intent.FETCH_TISSUE), raw_text="휴지 줘")
    app.stop_operation = app.mock_workflow.start(command, "IDLE", False)
    app.mock_workflow.returning = returning
    app.mock_workflow.active = None if returning == "HOME" else command
    router = Mock()
    app.tts = router
    app._process_stop_frame = Mock(return_value=False)
    app._handle_frame = Mock()
    frame = np.zeros(320, dtype=np.int16)
    app._handle_audio_frame(frame, 0)
    app._process_stop_frame.assert_called_once_with(frame, 0)
    app._handle_frame.assert_not_called()
    assert app._speak(Speech("busy"), "MOCK_TASK_BUSY") is None
    session = _submit_stt_result_for_llm(app)
    app._handle_llm_response(_llm_response(app.active_llm_request_id, session,
                                          _intent_analysis(Intent.CANCEL)))
    router.speak.assert_not_called()
    assert '"event": "CANCELLED"' not in capsys.readouterr().out
    assert app.mock_workflow.returning == returning and app.stop_operation == "MOVING"
