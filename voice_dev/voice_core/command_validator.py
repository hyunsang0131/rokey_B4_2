"""Deterministic validation and clarification for parsed voice intents."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone

from voice_core.command_schema import (
    Beverage,
    Intent,
    IntentAnalysis,
    InternalCommand,
    ObjectSelection,
    PourMode,
    ValidationStatus,
    target_percent,
)
from voice_core.dialogue import DELIVERY_OBJECT_QUESTION, TISSUE_SEAT_QUESTION, WATER_SEAT_QUESTION, is_unspecified_delivery
from voice_core.meal_vocabulary import UNSUPPORTED_JUICE
from voice_core.speaker_resolver import (
    SpeakerObservation,
    SpeakerResolver,
)
from voice_core.stop_detector import OperationState


_OBJECT_ID = re.compile(r"[A-Z][A-Z0-9]{0,15}-[1-9][0-9]{0,5}")
_OBJECT_TASKS = {Intent.SELECT_OBJECT, Intent.MOVE_OBJECT}
_POSITION_TASKS = {Intent.MOVE_OBJECT, Intent.WIPE_TABLE}
_NEW_TASKS = _OBJECT_TASKS | _POSITION_TASKS | {Intent.FETCH_TISSUE}

_SUPPORTED_SEATS = {1, 2, 3, 4}
_MEAL_SEATS = {1, 2}
_TABLE_SETUP_SEATS = {1, 2, 3}
_NEGATED_POUR_STOP = re.compile(
    r"^물(?:은|는|을|를)?\s+따르지\s*마(?:요|세요)?[.!?。！？]*$"
)


class CommandValidator:
    """Keep model interpretation separate from execution eligibility rules."""

    def __init__(
        self,
        *,
        pour_requires_confirmation: bool = True,
        allow_default_pour: bool = False,
        allow_pour_stop: bool = True,
        tissue_requires_seat: bool = False,
        speaker_resolver: SpeakerResolver | None = None,
    ) -> None:
        self.pour_requires_confirmation = pour_requires_confirmation
        self.allow_default_pour = allow_default_pour
        self.allow_pour_stop = allow_pour_stop
        self.tissue_requires_seat = tissue_requires_seat
        self.speaker_resolver = speaker_resolver or SpeakerResolver()

    def _command(
        self,
        analysis: IntentAnalysis,
        *,
        raw_text: str,
        session_id: str | None,
        source: str,
        status: ValidationStatus,
        target_seats: tuple[int, ...] | None = None,
        intent_override: Intent | None = None,
        ambiguous_override: bool | None = None,
        missing_fields: tuple[str, ...] = (),
        requires_confirmation: bool = False,
        clarification_question: str | None = None,
        rejection_reason: str | None = None,
        rejection_code: str | None = None,
        related_command_id: str | None = None,
        safety_block_reason: str | None = None,
        object_selection: ObjectSelection | None = None,
    ) -> InternalCommand:
        return InternalCommand(
            command_id=uuid.uuid4().hex,
            session_id=session_id,
            source=source,
            timestamp=datetime.now(timezone.utc).isoformat(),
            raw_text=raw_text,
            intent=analysis.intent if intent_override is None else intent_override,
            people_count=analysis.people_count,
            target_seats=(
                tuple(analysis.target_seats)
                if target_seats is None
                else target_seats
            ),
            beverage=analysis.beverage,
            target_ratio=analysis.target_ratio,
            pour_mode=analysis.pour_mode,
            confirmation=analysis.confirmation,
            ambiguous=(
                analysis.ambiguous
                if ambiguous_override is None
                else ambiguous_override
            ),
            multiple_intents=analysis.multiple_intents,
            negated=analysis.negated,
            unsupported_parameter=analysis.unsupported_parameter,
            missing_fields=missing_fields,
            validation_status=status,
            requires_confirmation=requires_confirmation,
            clarification_question=clarification_question,
            rejection_reason=rejection_reason,
            rejection_code=rejection_code,
            related_command_id=related_command_id,
            safety_block_reason=safety_block_reason,
            object_id=object_selection.object_id if object_selection else analysis.object_id,
            use_selected_object=analysis.use_selected_object,
            target_region=analysis.target_region,
            object_selection=object_selection,
        )

    def _reject(
        self,
        analysis: IntentAnalysis,
        *,
        raw_text: str,
        session_id: str | None,
        source: str,
        reason: str,
        code: str | None = None,
    ) -> InternalCommand:
        return self._command(
            analysis,
            raw_text=raw_text,
            session_id=session_id,
            source=source,
            status=ValidationStatus.REJECT,
            rejection_reason=reason,
            rejection_code=code,
        )

    def _clarify(
        self,
        analysis: IntentAnalysis,
        *,
        raw_text: str,
        session_id: str | None,
        source: str,
        missing_fields: tuple[str, ...],
        question: str,
        safety_block_reason: str | None = None,
    ) -> InternalCommand:
        return self._command(
            analysis,
            raw_text=raw_text,
            session_id=session_id,
            source=source,
            status=ValidationStatus.CLARIFY,
            missing_fields=missing_fields,
            clarification_question=question,
            safety_block_reason=safety_block_reason,
        )

    def validate(
        self,
        analysis: IntentAnalysis,
        *,
        raw_text: str,
        session_id: str | None = None,
        source: str = "llm_text",
        operation_state: OperationState | str = OperationState.IDLE,
        stop_latched: bool = False,
        active_dialogue_session_id: str | None = None,
        active_command_id: str | None = None,
        speaker_observation: SpeakerObservation | None = None,
        now: float | None = None,
        object_selection: ObjectSelection | None = None,
    ) -> InternalCommand:
        state_text = (
            operation_state.value
            if isinstance(operation_state, OperationState)
            else str(operation_state).upper()
        )
        valid_states = {state.value for state in OperationState} | {"ERROR"}
        if state_text not in valid_states:
            raise ValueError(f"지원하지 않는 가상 작업 상태입니다: {state_text}")

        if analysis.unsupported_parameter or (
            analysis.intent == Intent.POUR and UNSUPPORTED_JUICE.search(raw_text)
        ):
            return self._reject(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                reason="지원하지 않는 음료, 단위 또는 매개변수가 포함되어 있습니다.",
            )
        if analysis.multiple_intents:
            return self._reject(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                reason="한 문장에 복수 작업이 있어 단일 명령으로 처리할 수 없습니다.",
                code="MULTIPLE_INTENTS",
            )

        if stop_latched and analysis.intent not in {Intent.STOP, Intent.RESUME}:
            return self._reject(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                reason="정지 latch가 활성화되어 일반 명령을 차단했습니다.",
                code="STOPPED",
            )

        if analysis.negated:
            if self.allow_pour_stop and self._is_negated_pour_stop(
                analysis,
                raw_text=raw_text,
                state_text=state_text,
            ):
                return self._command(
                    analysis,
                    raw_text=raw_text,
                    session_id=session_id,
                    source=source,
                    status=ValidationStatus.READY,
                    intent_override=Intent.STOP_POUR,
                    ambiguous_override=False,
                )
            return self._reject(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                reason="부정 표현이 포함되어 실행 후보에서 제외했습니다.",
            )

        if analysis.intent == Intent.UNKNOWN and not is_unspecified_delivery(raw_text):
            if analysis.ambiguous:
                return self._clarify_ambiguous(
                    analysis,
                    raw_text=raw_text,
                    session_id=session_id,
                    source=source,
                )
            return self._reject(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                reason="지원하지 않는 요청입니다.",
            )

        if analysis.intent == Intent.STOP:
            if analysis.ambiguous:
                return self._clarify_ambiguous(
                    analysis,
                    raw_text=raw_text,
                    session_id=session_id,
                    source=source,
                )
            return self._command(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                status=ValidationStatus.READY,
            )
        if analysis.intent == Intent.STOP_POUR:
            if not self.allow_pour_stop:
                return self._reject(
                    analysis, raw_text=raw_text, session_id=session_id, source=source,
                    reason="따르기만 중지하는 음성 명령은 지원하지 않습니다. 전체 정지는 ‘정지’라고 말씀해 주세요.",
                )
            if state_text != OperationState.POURING.value:
                return self._reject(
                    analysis,
                    raw_text=raw_text,
                    session_id=session_id,
                    source=source,
                    reason="STOP_POUR는 POURING 상태에서만 허용됩니다.",
                )
            if analysis.ambiguous:
                return self._clarify_ambiguous(
                    analysis,
                    raw_text=raw_text,
                    session_id=session_id,
                    source=source,
                )
            return self._command(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                status=ValidationStatus.READY,
            )
        if analysis.intent == Intent.RESUME:
            if state_text != OperationState.STOPPED.value:
                return self._reject(
                    analysis,
                    raw_text=raw_text,
                    session_id=session_id,
                    source=source,
                    reason="RESUME 요청은 STOPPED 상태에서만 검토할 수 있습니다.",
                )
            if analysis.ambiguous:
                return self._clarify_ambiguous(
                    analysis,
                    raw_text=raw_text,
                    session_id=session_id,
                    source=source,
                )
            return self._command(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                status=ValidationStatus.CONFIRM_REQUIRED,
                requires_confirmation=True,
                clarification_question=(
                    "재개 요청을 Task Manager에서 승인해야 합니다. "
                    "Voice Node는 정지 latch를 해제하지 않습니다."
                ),
            )
        if analysis.intent in {Intent.CONFIRM, Intent.DENY, Intent.PROVIDE_INFO}:
            if analysis.ambiguous:
                return self._clarify_ambiguous(
                    analysis,
                    raw_text=raw_text,
                    session_id=session_id,
                    source=source,
                )
            if (
                session_id is None
                or active_dialogue_session_id != session_id
                or active_command_id is None
                or not active_command_id.strip()
            ):
                return self._reject(
                    analysis,
                    raw_text=raw_text,
                    session_id=session_id,
                    source=source,
                    reason="응답을 연결할 활성 명령과 동일 세션이 없습니다.",
                )
            return self._command(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                status=ValidationStatus.READY,
                related_command_id=active_command_id,
            )
        if analysis.intent == Intent.CANCEL:
            if analysis.ambiguous:
                return self._clarify_ambiguous(
                    analysis,
                    raw_text=raw_text,
                    session_id=session_id,
                    source=source,
                )
            active_dialogue_matches = (
                session_id is not None
                and active_dialogue_session_id == session_id
                and active_command_id is not None
                and bool(active_command_id.strip())
            )
            if (
                state_text == OperationState.IDLE.value
                and not active_dialogue_matches
            ):
                return self._reject(
                    analysis,
                    raw_text=raw_text,
                    session_id=session_id,
                    source=source,
                    reason="취소할 활성 작업이나 연결된 명령이 없습니다.",
                    code="NO_ACTIVE_TASK",
                )
            return self._command(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                status=ValidationStatus.READY,
                related_command_id=(
                    active_command_id if active_dialogue_matches else None
                ),
            )

        if analysis.ambiguous and analysis.intent not in _NEW_TASKS | {
            Intent.SET_TABLE,
            Intent.CLEAR_TABLE,
            Intent.POUR,
        }:
            return self._clarify_ambiguous(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
            )

        if state_text != OperationState.IDLE.value:
            return self._reject(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                reason=f"{state_text} 상태에서는 새로운 작업 명령을 허용하지 않습니다.",
                code={"MOVING": "BUSY", "POURING": "BUSY", "STOPPED": "STOPPED"}.get(state_text),
            )

        if analysis.intent == Intent.UNKNOWN:
            return self._clarify(
                analysis, raw_text=raw_text, session_id=session_id, source=source,
                missing_fields=("object_id",), question=DELIVERY_OBJECT_QUESTION,
            )
        if analysis.intent in _NEW_TASKS:
            return self._validate_new_task(analysis, raw_text=raw_text, session_id=session_id,
                                           source=source, object_selection=object_selection)
        if analysis.object_id is not None or analysis.use_selected_object or analysis.target_region is not None:
            return self._reject(analysis, raw_text=raw_text, session_id=session_id, source=source,
                                reason="이 작업에는 객체 또는 식탁 구역을 지정할 수 없습니다.")

        if analysis.intent == Intent.SET_TABLE:
            return self._validate_set_table(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
            )
        if analysis.intent == Intent.CLEAR_TABLE:
            if analysis.target_seats:
                return self._reject(
                    analysis, raw_text=raw_text, session_id=session_id, source=source,
                    reason="개별 자리 정리는 지원하지 않습니다.",
                )
            if analysis.ambiguous:
                return self._clarify_ambiguous(
                    analysis,
                    raw_text=raw_text,
                    session_id=session_id,
                    source=source,
                )
            return self._command(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                status=ValidationStatus.CONFIRM_REQUIRED,
                missing_fields=("meal_completion_confirmation",),
                requires_confirmation=True,
                clarification_question="모든 분이 식사를 마치셨나요?",
            )
        if analysis.intent == Intent.POUR:
            return self._validate_pour(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                speaker_observation=speaker_observation,
                now=now,
            )
        return self._reject(
            analysis,
            raw_text=raw_text,
            session_id=session_id,
            source=source,
            reason="이 Intent의 검증 규칙이 정의되어 있지 않습니다.",
        )

    def _validate_new_task(self, analysis, *, raw_text, session_id, source, object_selection):
        fields = dict(raw_text=raw_text, session_id=session_id, source=source)
        intent = analysis.intent
        tissue_with_seat = intent == Intent.FETCH_TISSUE and self.tissue_requires_seat
        if (any(v is not None for v in (analysis.people_count, analysis.beverage,
                                        analysis.target_ratio, analysis.pour_mode, analysis.confirmation))
                or (intent not in _OBJECT_TASKS and (analysis.object_id is not None or analysis.use_selected_object))
                or (intent not in _POSITION_TASKS and analysis.target_region is not None)
                or (intent not in _POSITION_TASKS and not tissue_with_seat and analysis.target_seats)
                or (analysis.use_selected_object and (intent != Intent.MOVE_OBJECT or analysis.object_id is not None))):
            return self._reject(analysis, **fields, reason="작업에 맞지 않거나 충돌하는 매개변수입니다.")
        if tissue_with_seat:
            if len(analysis.target_seats) > 1:
                return self._reject(analysis, **fields, reason="한 번에 한 자리만 말씀해 주세요.", code="SINGLE_SEAT")
            if any(seat not in (1, 2, 3) for seat in analysis.target_seats):
                return self._reject(analysis, **fields, reason="휴지는 1번부터 3번 자리까지 가져다드릴 수 있어요.",
                                    code="SEAT_LIMIT")
            if not analysis.target_seats or analysis.ambiguous:
                analysis = analysis.model_copy(update={"target_seats": []})
                return self._clarify(analysis, **fields, missing_fields=("target_seat",),
                                     question=TISSUE_SEAT_QUESTION)
        selection = object_selection if analysis.use_selected_object else None
        object_id = selection.object_id if selection else analysis.object_id
        if object_id is not None and _OBJECT_ID.fullmatch(object_id) is None:
            return self._clarify(analysis, **fields, missing_fields=("object_id",),
                                 question=DELIVERY_OBJECT_QUESTION)
        if intent in _OBJECT_TASKS and (object_id is None or analysis.ambiguous):
            if intent == Intent.MOVE_OBJECT and object_id is not None and analysis.ambiguous:
                analysis = analysis.model_copy(update={"target_seats": [], "target_region": None})
            return self._clarify(analysis, **fields, missing_fields=("object_id",),
                                 question=DELIVERY_OBJECT_QUESTION)
        supported_seats = _MEAL_SEATS if intent == Intent.WIPE_TABLE else _SUPPORTED_SEATS
        if intent in _POSITION_TASKS and (
            len(analysis.target_seats) + bool(analysis.target_region) != 1
            or any(seat not in supported_seats for seat in analysis.target_seats)
            or analysis.ambiguous
        ):
            seats = "1번 또는 2번 자리" if intent == Intent.WIPE_TABLE else "몇 번 자리"
            return self._clarify(analysis, **fields, missing_fields=("target_location",),
                                 question=f"{seats}, 또는 식탁의 왼쪽, 오른쪽, 중앙 중 어디인가요?")
        if analysis.ambiguous:
            return self._reject(analysis, **fields, reason="어떤 작업인지 구체적으로 말씀해 주세요.")
        return self._command(analysis, **fields, status=ValidationStatus.READY,
                             object_selection=selection)

    @staticmethod
    def _is_negated_pour_stop(
        analysis: IntentAnalysis,
        *,
        raw_text: str,
        state_text: str,
    ) -> bool:
        if (
            state_text != OperationState.POURING.value
            or analysis.intent not in {Intent.POUR, Intent.STOP_POUR}
            or analysis.beverage != Beverage.WATER
            or analysis.people_count is not None
            or analysis.target_seats
            or analysis.target_ratio is not None
        ):
            return False
        return _NEGATED_POUR_STOP.fullmatch(raw_text.strip()) is not None

    def _clarify_ambiguous(
        self,
        analysis: IntentAnalysis,
        *,
        raw_text: str,
        session_id: str | None,
        source: str,
    ) -> InternalCommand:
        return self._clarify(
            analysis,
            raw_text=raw_text,
            session_id=session_id,
            source=source,
            missing_fields=("intent_detail",),
            question="요청하신 작업을 조금 더 구체적으로 말씀해 주세요.",
        )

    def _validate_set_table(
        self,
        analysis: IntentAnalysis,
        *,
        raw_text: str,
        session_id: str | None,
        source: str,
    ) -> InternalCommand:
        if analysis.people_count is not None and not 1 <= analysis.people_count <= len(_TABLE_SETUP_SEATS):
            return self._reject(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                reason="식사는 한 명부터 세 명까지 준비할 수 있어요.",
                code="PEOPLE_LIMIT",
            )
        if any(seat not in _TABLE_SETUP_SEATS for seat in analysis.target_seats):
            return self._reject(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                reason="식사 자리는 1번부터 3번까지 사용할 수 있어요.",
                code="SEAT_LIMIT",
            )
        if len(set(analysis.target_seats)) != len(analysis.target_seats):
            return self._reject(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                reason="자리 목록에 중복 번호가 있습니다.",
            )
        if analysis.people_count is None and not analysis.target_seats:
            return self._clarify(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                missing_fields=("people_count_or_target_seats",),
                question="몇 명 또는 몇 번 자리를 준비할까요?",
            )
        if (
            analysis.people_count is not None
            and analysis.target_seats
            and analysis.people_count != len(analysis.target_seats)
        ):
            return self._clarify(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                missing_fields=("people_count_or_target_seats",),
                question=(
                    "말씀하신 인원수와 자리 수가 달라요. "
                    "인원수와 자리를 다시 확인해 주시겠어요?"
                ),
            )
        if analysis.ambiguous:
            return self._clarify_ambiguous(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
            )
        return self._command(
            analysis,
            raw_text=raw_text,
            session_id=session_id,
            source=source,
            status=ValidationStatus.READY,
            target_seats=tuple(analysis.target_seats or range(1, (analysis.people_count or 0) + 1)),
        )

    def _validate_pour(
        self,
        analysis: IntentAnalysis,
        *,
        raw_text: str,
        session_id: str | None,
        source: str,
        speaker_observation: SpeakerObservation | None,
        now: float | None,
    ) -> InternalCommand:
        if analysis.people_count is not None:
            return self._reject(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                reason="POUR 명령에는 인원수가 적용되지 않습니다.",
            )

        target_seats = tuple(analysis.target_seats)
        default_pour = self.allow_default_pour and analysis.pour_mode is None and analysis.target_ratio is None
        pour_seats = {1, 2, 3} if self.allow_default_pour else _MEAL_SEATS
        if len(target_seats) > 1:
            return self._reject(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                reason="한 번의 POUR 명령은 자리 한 곳만 대상으로 합니다.",
                code="SINGLE_SEAT",
            )
        if any(seat not in pour_seats for seat in target_seats):
            return self._reject(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                reason=("물을 따를 수 있는 자리는 1번부터 3번까지예요." if self.allow_default_pour
                        else "물을 따를 수 있는 자리는 1번과 2번이에요."),
                code="SEAT_LIMIT",
            )
        if len(set(target_seats)) != len(target_seats):
            return self._reject(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                reason="자리 목록에 중복 번호가 있습니다.",
            )

        if not target_seats and not default_pour:
            resolution = self.speaker_resolver.resolve(speaker_observation, now=now)
            if resolution.seat_number in pour_seats:
                target_seats = (resolution.seat_number,)

        missing: list[str] = []
        safety_block_reason = None
        if analysis.beverage is None:
            missing.append("beverage")
        if not target_seats:
            missing.append("target_seat")
        if analysis.pour_mode is None and not default_pour:
            missing.append("pour_mode")
            if analysis.target_ratio is None:
                missing.append("target_ratio")
        if analysis.pour_mode == PourMode.TARGET_LEVEL:
            if analysis.target_ratio is None:
                missing.append("target_ratio")
            elif not 0.0 < analysis.target_ratio <= 1.0:
                return self._reject(
                    analysis,
                    raw_text=raw_text,
                    session_id=session_id,
                    source=source,
                    reason="목표 수위 비율은 0 초과 1 이하만 허용됩니다.",
                )
        elif analysis.pour_mode == PourMode.UNTIL_STOP:
            if analysis.target_ratio is not None:
                return self._reject(
                    analysis,
                    raw_text=raw_text,
                    session_id=session_id,
                    source=source,
                    reason="UNTIL_STOP과 목표 수위는 동시에 지정할 수 없습니다.",
                )
            if analysis.target_ratio is None:
                missing.append("target_ratio")
            missing.append("safe_termination_interface")
            safety_block_reason = (
                "UNTIL_STOP 차단: 안전한 종료 인터페이스가 확정되지 않았습니다."
            )
        elif analysis.target_ratio is not None:
            return self._reject(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                reason="따르기 방식 없이 목표 수위만 지정할 수 없습니다.",
            )

        if missing:
            fields = tuple(dict.fromkeys(missing))
            question = (
                WATER_SEAT_QUESTION if default_pour and fields == ("target_seat",)
                else self._pour_clarification_question(fields, target_seats=target_seats)
            )
            return self._clarify(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
                missing_fields=fields,
                question=question,
                safety_block_reason=safety_block_reason,
            )

        if analysis.ambiguous:
            return self._clarify_ambiguous(
                analysis,
                raw_text=raw_text,
                session_id=session_id,
                source=source,
            )

        confirm = self.pour_requires_confirmation and not self.allow_default_pour
        status = (
            ValidationStatus.CONFIRM_REQUIRED
            if confirm
            else ValidationStatus.READY
        )
        question = None
        if confirm:
            assert analysis.beverage is not None
            assert analysis.pour_mode == PourMode.TARGET_LEVEL
            assert analysis.target_ratio is not None
            ratio_percent = target_percent(analysis.target_ratio)
            question = (
                f"{target_seats[0]}번 자리에 물을 "
                f"{ratio_percent}% 수위까지 따를까요?"
            )
        return self._command(
            analysis,
            raw_text=raw_text,
            session_id=session_id,
            source=source,
            status=status,
            target_seats=target_seats,
            requires_confirmation=confirm,
            clarification_question=question,
        )

    @staticmethod
    def _pour_clarification_question(
        missing_fields: tuple[str, ...],
        *,
        target_seats: tuple[int, ...],
    ) -> str:
        seat_prefix = f"{target_seats[0]}번 자리에 " if target_seats else ""
        if "beverage" in missing_fields:
            return f"{seat_prefix}물을 따라 드릴까요? 물이라고 말씀해 주세요."
        if "target_seat" in missing_fields:
            return f"몇 번 자리에 물을 따라 드릴까요?"
        if "target_ratio" in missing_fields or "pour_mode" in missing_fields:
            return f"{seat_prefix}물을 몇 퍼센트까지 따라 드릴까요?"
        return "따르기 요청을 조금 더 구체적으로 말씀해 주세요."
