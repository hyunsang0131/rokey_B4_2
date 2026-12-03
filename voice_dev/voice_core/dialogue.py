"""Deterministic question selection and scoped updates for a pending command."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

from voice_core.command_schema import (
    Beverage, Intent, IntentAnalysis, InternalCommand, PourMode, TableRegion, ValidationStatus,
)
from voice_core.meal_pronunciation import delivery_item_reply, normalize_meal_transcript
from voice_core.meal_vocabulary import UNSUPPORTED_JUICE
from voice_core.object_vocabulary import OBJECT_KIND_PATTERN, OBJECT_NAMES, spoken_object_code
from voice_core.stop_detector import normalize_stop_text


class Notice(str, Enum):
    ASK_PEOPLE_OR_SEATS = "ASK_PEOPLE_OR_SEATS"
    ASK_OBJECT = "ASK_OBJECT"
    ASK_LOCATION = "ASK_LOCATION"
    ASK_SEAT = "ASK_SEAT"
    ASK_BEVERAGE = "ASK_BEVERAGE"
    ASK_LEVEL = "ASK_LEVEL"
    CONFIRM_COMMAND = "CONFIRM_COMMAND"
    CONFIRM_POUR = "CONFIRM_POUR"
    CONFIRM_MEAL_COMPLETE = "CONFIRM_MEAL_COMPLETE"
    COMMAND_READY = "COMMAND_READY"
    COMMAND_REJECTED = "COMMAND_REJECTED"
    COMMAND_CANCELLED = "COMMAND_CANCELLED"
    CONFIRMATION_DENIED = "CONFIRMATION_DENIED"
    DIALOGUE_TIMEOUT = "DIALOGUE_TIMEOUT"


@dataclass(frozen=True)
class PendingDialogue:
    command: InternalCommand
    question: Notice
    deadline: float | None
    replayed: bool = False
    inflight_until: float | None = field(default=None, compare=False)


_REPLY_TRANSCRIPTION_PROMPTS = {
    Notice.ASK_PEOPLE_OR_SEATS: (
        "식사 준비 인원이나 자리 번호에 대한 짧은 한국어 답변. "
        "한 명, 두 명, 세 명. 1번 자리, 2번 자리, 3번 자리."
    ),
    Notice.ASK_OBJECT: "물건 이름과 번호에 대한 답변. " + ", ".join(
        example for name in OBJECT_NAMES.values() for example in (f"1번 {name}", f"2번 {name}")
    ),
    Notice.ASK_LOCATION: (
        "식탁 위치에 대한 짧은 한국어 답변. 왼쪽, 오른쪽, 중앙, 가운데. "
        "1번 자리, 2번 자리, 3번 자리, 4번 자리."
    ),
    Notice.ASK_SEAT: "전달받을 자리. 1번, 2번, 3번 또는 첫 번째, 두 번째, 세 번째.",
}

_CONFIRMATION_TRANSCRIPTION_PROMPT = (
    "확인 질문에 대한 짧은 한국어 답변. 네, 응, 어 해 줘, 아니, 아니요, 하지 마."
)

_REPLY_FIELDS = {
    Notice.ASK_PEOPLE_OR_SEATS: {"people_count", "target_seats"},
    Notice.ASK_OBJECT: {"object_id", "use_selected_object"},
    Notice.ASK_LOCATION: {"target_seats", "target_region"},
    Notice.ASK_SEAT: {"target_seats"},
    Notice.ASK_BEVERAGE: {"beverage"},
    Notice.ASK_LEVEL: {"target_ratio", "pour_mode"},
}


def reply_transcription_prompt(pending: PendingDialogue) -> str | None:
    if pending.question == Notice.ASK_OBJECT and pending.command.intent == Intent.UNKNOWN:
        return "가져다 줄 물건에 대한 답변. 물, 물이요, 휴지, 휴지요, 티슈."
    if pending.command.validation_status == ValidationStatus.CONFIRM_REQUIRED:
        if pending.question == Notice.CONFIRM_MEAL_COMPLETE:
            return _CONFIRMATION_TRANSCRIPTION_PROMPT + " 다 먹었어, 아직 안 먹었어."
        return _CONFIRMATION_TRANSCRIPTION_PROMPT
    if pending.question == Notice.ASK_LOCATION and pending.command.intent == Intent.WIPE_TABLE:
        return "얼룩 위치에 대한 답변. 왼쪽, 오른쪽, 중앙, 가운데, 1번 자리, 2번 자리."
    return _REPLY_TRANSCRIPTION_PROMPTS.get(pending.question)


def question_for(command: InternalCommand) -> Notice | None:
    if command.safety_block_reason:
        return None
    if command.validation_status == ValidationStatus.CONFIRM_REQUIRED:
        return {Intent.CLEAR_TABLE: Notice.CONFIRM_MEAL_COMPLETE,
                Intent.POUR: Notice.CONFIRM_POUR}.get(command.intent, Notice.CONFIRM_COMMAND)
    if command.validation_status == ValidationStatus.CLARIFY:
        missing = command.missing_fields
        if "object_id" in missing:
            return Notice.ASK_OBJECT
        if "target_location" in missing:
            return Notice.ASK_LOCATION
        if "people_count_or_target_seats" in missing:
            return Notice.ASK_PEOPLE_OR_SEATS
        if "beverage" in missing:
            return Notice.ASK_BEVERAGE
        if "target_seat" in missing:
            return Notice.ASK_SEAT
        if "target_ratio" in missing or "pour_mode" in missing:
            return Notice.ASK_LEVEL
    return None


def clean_reply(reply: IntentAnalysis) -> bool:
    return not (reply.ambiguous or reply.multiple_intents or reply.negated or reply.unsupported_parameter)


def _meal_complete_reply(text: str) -> bool:
    return re.fullmatch(
        r"(?:(?:네|예|어)\s+)?(?:(?:모두|다)\s+)?(?:다\s+먹었(?:어|어요|습니다)|"
        r"식사(?:를)?\s+마쳤(?:어|어요|습니다))",
        normalize_stop_text(text),
    ) is not None


def _explicit_approval(text: str, question: Notice | None) -> bool:
    if text.rstrip().endswith(("?", "？")):
        return False
    normalized = normalize_stop_text(text)
    return (
        normalized in {"네", "예", "응", "네 맞아요", "네 맞습니다"}
        or re.fullmatch(
            r"(?:(?:네|예|응|어)\s*)?(?:(?:실행|진행)해(?:\s*(?:줘|주세요))?|해\s*(?:줘|주세요))",
            normalized,
        ) is not None
        or (question == Notice.CONFIRM_MEAL_COMPLETE and _meal_complete_reply(text))
    )


def approval_reply(reply: IntentAnalysis, text: str, *, question: Notice | None = None) -> bool:
    return (
        clean_reply(reply)
        and reply.intent == Intent.CONFIRM
        and reply.confirmation is True
        and _explicit_approval(text, question)
        and not reply.target_seats and not reply.use_selected_object
        and reply.object_id is None and reply.target_region is None
        and all(value is None for value in (
            reply.people_count, reply.beverage, reply.target_ratio, reply.pour_mode
        ))
    )


def command_analysis(command: InternalCommand) -> IntentAnalysis:
    return IntentAnalysis(
        intent=command.intent,
        people_count=command.people_count,
        target_seats=list(command.target_seats),
        beverage=command.beverage,
        target_ratio=command.target_ratio,
        pour_mode=command.pour_mode,
        confirmation=None,
        ambiguous=False,
        multiple_intents=command.multiple_intents,
        negated=command.negated,
        unsupported_parameter=command.unsupported_parameter,
        object_id=None if command.use_selected_object else command.object_id,
        use_selected_object=command.use_selected_object,
        target_region=command.target_region,
    )


def merge_reply(pending: PendingDialogue, reply: IntentAnalysis, text: str = "") -> IntentAnalysis | None:
    if pending.command.intent == Intent.POUR and UNSUPPORTED_JUICE.search(text):
        return None
    if not clean_reply(reply) or reply.intent != Intent.PROVIDE_INFO or reply.confirmation is not None:
        return None
    supplied = {key: value for key, value in (
        ("people_count", reply.people_count), ("target_seats", reply.target_seats or None),
        ("beverage", reply.beverage), ("target_ratio", reply.target_ratio),
        ("pour_mode", reply.pour_mode),
        ("object_id", reply.object_id), ("target_region", reply.target_region),
        ("use_selected_object", reply.use_selected_object or None),
    ) if value is not None}
    allowed = _REPLY_FIELDS.get(pending.question, set())
    if pending.question == Notice.ASK_SEAT and reply.target_ratio is not None:
        exact = exact_clarification(pending, text)
        if (exact is not None and exact.target_ratio == reply.target_ratio
                and exact.target_seats == reply.target_seats and reply.pour_mode == PourMode.TARGET_LEVEL):
            allowed = allowed | {"target_ratio", "pour_mode"}
    if pending.question == Notice.ASK_OBJECT and supplied.keys() & {"target_seats", "target_region"}:
        exact = exact_clarification(pending, text)
        if exact is not None and reply == exact:
            allowed = allowed | {"target_seats", "target_region"}
    if not supplied or supplied.keys() - allowed:
        return None

    command = pending.command
    if pending.question == Notice.ASK_OBJECT:
        if ("object_id" in supplied) == ("use_selected_object" in supplied):
            return None
        supplied.setdefault("object_id", None)
        supplied.setdefault("use_selected_object", False)
    if pending.question == Notice.ASK_LOCATION:
        if len(supplied) != 1:
            return None
        supplied.setdefault("target_seats", [])
        supplied.setdefault("target_region", None)
    if pending.question == Notice.ASK_LEVEL:
        if reply.target_ratio is None or reply.pour_mode not in (None, PourMode.TARGET_LEVEL):
            return None
        if command.pour_mode not in (None, PourMode.TARGET_LEVEL):
            return None
        supplied["pour_mode"] = PourMode.TARGET_LEVEL
    if pending.question == Notice.ASK_PEOPLE_OR_SEATS and command.target_seats and command.people_count is not None:
        # Both fields were explicitly questioned because they disagree. Validate
        # the corrected values against each other before committing them.
        count = supplied.get("people_count", command.people_count)
        seats = supplied.get("target_seats", command.target_seats)
        if count != len(seats):
            return None
    return command_analysis(command).model_copy(update=supplied)


MEAL_COUNT_QUESTION = "몇 명 준비할까요?"
WATER_SEAT_QUESTION = "몇 번 자리에 드릴까요?"
TISSUE_SEAT_QUESTION = "몇 번 자리에 가져다 드릴까요?"
DELIVERY_OBJECT_QUESTION = "어떤 물건을 가져다 드릴까요?"

_LEVEL = r"(?:절반|반절|반)(?:만)?|[0-9]{1,3}\s*(?:%|퍼센트)(?:만)?"


def _level_ratio(text: str) -> float:
    percentage = re.match(r"[0-9]+", text)
    return int(percentage[0]) / 100 if percentage else 0.5


def normalize_seat_phrase(text: str) -> str:
    return re.sub(r"(?<![가-힣])한\s*번(?=\s*자리)", "1번", text)


_KOREAN_NUMBERS = {"한": 1, "일": 1, "두": 2, "이": 2, "세": 3, "삼": 3, "네": 4, "사": 4}
_OBJECT_NUMBER = r"[1-9][0-9]{0,5}|[한일두이세삼네사]"
_TABLE_WORD = r"(?:식탁|시탑)"
_OBJECT_REFERENCE = re.compile(
    rf"(?:(?!이번)(?P<before>{_OBJECT_NUMBER})\s*번\s*(?P<kind_after>{OBJECT_KIND_PATTERN})|"
    rf"(?P<kind_before>{OBJECT_KIND_PATTERN})\s*(?!이번)(?P<after>{_OBJECT_NUMBER})\s*번)(?:을|를)?",
)
_OBJECT_CORRECTION = re.compile(
    rf"아니(?:요)?\s+([1-9][0-9]{{0,5}})\s*번(?:\s*({OBJECT_KIND_PATTERN}))?"
    r"(?:\s*(?:말한\s*거야|말한\s*거예요|으로))?",
)
_OBJECT_SELECT = re.compile(r"(?:골라|선택해)\s*(?:줘|주세요)")
_OBJECT_MOVE = re.compile(
    rf"(?:(?:{_TABLE_WORD}\s*)?(?P<region>왼쪽|오른쪽|가운데|중앙)(?:으?로)?\s*|"
    r"(?P<seat>[1-4])\s*번\s*[자짜]리(?:로|에)\s*)?"
    r"(?:옮겨|옴겨|놓아)\s*(?:줘|주세요)",
)
_REGIONS = {
    "왼쪽": TableRegion.LEFT,
    "오른쪽": TableRegion.RIGHT,
    "가운데": TableRegion.CENTER,
    "중앙": TableRegion.CENTER,
}
_LOCATION_SUFFIX = r"(?:(?:으?로|에)(?:\s*(?:요|해\s*(?:줘|주세요)))?|이?요|이야|이에요)?"
_LOCATION_REGION_REPLY = re.compile(
    rf"(?:{_TABLE_WORD}(?:의)?\s*)?({'|'.join(_REGIONS)})\s*{_LOCATION_SUFFIX}"
)
_LOCATION_SEAT_REPLY = re.compile(rf"([1-4])\s*번\s*(?:자리)?\s*{_LOCATION_SUFFIX}")
_MEAL_REQUEST = re.compile(r"식[사싸]\s*준비해\s*(?:줘요?|주세요|줄래요?)")
_MEAL_COUNT_REQUEST = re.compile(
    r"([한두세네일이삼사]|[1-9][0-9]{0,5})\s*명(?:분)?\s*(?:식[사싸]\s*)?준비해\s*(?:줘요?|주세요|줄래요?)"
)
_CLEAR_REQUEST = re.compile(rf"{_TABLE_WORD}(?:을)?\s*정리해\s*(?:줘요?|주세요|줄래요?)")
_WIPE_REQUEST = re.compile(
    rf"(?:{_TABLE_WORD}(?:의)?\s*)?"
    rf"(?:(?P<seat>[1-4])\s*번\s*[자짜]리(?:의)?\s*|(?P<region>{'|'.join(_REGIONS)})\s*)?"
    r"얼룩(?:을)?\s*[닦딱]아\s*(?:줘|주세요)",
)
_TISSUE_REQUEST = re.compile(
    r"(?:휴[지찌]|티슈)(?:를)?\s*(?:좀\s*)?"
    r"(?:가져와(?:\s*(?:줘요?|주세요|줄래요?))?|(?:가져다|갖다)\s*(?:줘요?|주세요|줄래요?)|줘요?|주세요|줄래요?)",
)
_WATER_REQUEST = re.compile(
    r"물(?:을|\s*한\s*잔)?\s*(?:좀\s*)?(?:줘요?|주세요|줄래요?|부탁해요?)"
)
_DELIVERY_ORDINALS = {"첫": 1, "두": 2, "세": 3}
_DELIVERY_SEAT_REPLY = re.compile(
    r"(?:([일이삼한두세1-4])\s*번|([첫두세])\s*번\s*째)(?:\s*자리)?(?:\s*(?:이?요|앞(?:에|으로)?|에|으로|로))?"
    r"(?:\s*(?:가져다|갖다|갔다|전달해)\s*(?:줘요?|주세요))?"
)
_POUR_REQUEST = re.compile(
    rf"(?:([1-4])\s*번\s*[자짜]리에\s*)?물을?\s*(?:좀\s*)?(?:({_LEVEL})\s*)?따라\s*(?:줘요?|주세요|줄래요?)",
)
_MEAL_COUNT_REPLY = re.compile(r"([한두세네일이삼사1-4])\s*명(?:분)?(?:\s*(?:식사\s*)?준비해\s*(?:줘요?|주세요|줄래요?))?")
_SEAT_REPLY = re.compile(r"([1-4])\s*번(?:\s*자리)?")
_POUR_SEAT_REPLY = re.compile(r"([1-4])\s*번\s*자리에\s*(?:(?:물을?\s*)?따라\s*(?:줘|주세요)|따라서)")
_POUR_SEAT_AND_LEVEL_REPLY = re.compile(
    rf"([1-4])\s*번\s*자리에\s*(?:물을?\s*)?({_LEVEL})\s*(?:따라|달아)\s*(?:줘|주세요)",
)
_POUR_LEVEL_REPLY = re.compile(rf"(?:물을?\s*)?({_LEVEL})\s*(?:따라|달아)\s*(?:줘|주세요)")
_WATER_REPLIES = {"물", "물이요", "물요", "물로 해 주세요"}


def _analysis(
    intent: Intent, *, people_count: int | None = None, seat: int | None = None,
    object_id: str | None = None, region: TableRegion | None = None,
    beverage: Beverage | None = None, ratio: float | None = None,
    confirmation: bool | None = None,
) -> IntentAnalysis:
    return IntentAnalysis(
        intent=intent, people_count=people_count, target_seats=[seat] if seat is not None else [],
        object_id=object_id, target_region=region, beverage=beverage, target_ratio=ratio,
        pour_mode=PourMode.TARGET_LEVEL if ratio is not None else None,
        confirmation=confirmation, ambiguous=False, multiple_intents=False,
        negated=False, unsupported_parameter=False,
    )


def _object_reference(text: str) -> tuple[str, str] | None:
    match = _OBJECT_REFERENCE.match(text)
    if match is None:
        return None
    number = match["before"] or match["after"]
    kind = match["kind_before"] or match["kind_after"]
    code = spoken_object_code(kind)
    return f"{code}-{_KOREAN_NUMBERS.get(number, number)}", text[match.end():].strip()


def _object_task(object_id: str, remainder: str) -> IntentAnalysis | None:
    if _OBJECT_SELECT.fullmatch(remainder):
        return _analysis(Intent.SELECT_OBJECT, object_id=object_id)
    if move := _OBJECT_MOVE.fullmatch(remainder):
        return _analysis(
            Intent.MOVE_OBJECT,
            object_id=object_id,
            seat=int(move["seat"]) if move["seat"] else None,
            region=_REGIONS.get(move["region"]),
        )
    return None


def is_unspecified_delivery(text: str) -> bool:
    return re.fullmatch(
        r"(?:좀\s*)?(?:가져와(?:\s*(?:줘요?|주세요))?|(?:가져다|갖다)\s*(?:줘요?|주세요|주실래요))",
        normalize_stop_text(text),
    ) is not None


def exact_task_request(text: str) -> IntentAnalysis | None:
    """Resolve common complete wordings using only values present in speech."""
    text = normalize_seat_phrase(normalize_meal_transcript(text).strip().removesuffix("."))
    if reference := _object_reference(text):
        return _object_task(*reference)
    if _MEAL_REQUEST.fullmatch(text):
        return _analysis(Intent.SET_TABLE)
    if match := _MEAL_COUNT_REQUEST.fullmatch(text):
        number = match[1]
        return _analysis(Intent.SET_TABLE, people_count=int(number) if number.isascii() else _KOREAN_NUMBERS[number])
    if _CLEAR_REQUEST.fullmatch(text):
        return _analysis(Intent.CLEAR_TABLE)
    if match := _WIPE_REQUEST.fullmatch(text):
        return _analysis(
            Intent.WIPE_TABLE, seat=int(match["seat"]) if match["seat"] else None,
            region=_REGIONS.get(match["region"]),
        )
    if is_unspecified_delivery(text):
        return _analysis(Intent.UNKNOWN)
    if _TISSUE_REQUEST.fullmatch(text):
        return _analysis(Intent.FETCH_TISSUE)
    if _WATER_REQUEST.fullmatch(text):
        return _analysis(Intent.POUR, beverage=Beverage.WATER)
    if match := _POUR_REQUEST.fullmatch(text):
        return _analysis(
            Intent.POUR, beverage=Beverage.WATER,
            seat=int(match[1]) if match[1] else None,
            ratio=_level_ratio(match[2]) if match[2] else None,
        )
    return None


def _object_reply(command: InternalCommand, text: str) -> IntentAnalysis | None:
    reference = _object_reference(text)
    if reference is None:
        return None
    object_id, remainder = reference
    if not remainder:
        return _analysis(Intent.PROVIDE_INFO, object_id=object_id)
    task = _object_task(object_id, remainder)
    if task is None or task.intent != command.intent:
        return None
    previous_location = (command.target_seats, command.target_region)
    reply_location = (tuple(task.target_seats), task.target_region)
    if (previous_location == ((), None) or reply_location == ((), None)
            or previous_location == reply_location):
        return task.model_copy(update={"intent": Intent.PROVIDE_INFO})
    return None


def _seat_reply(command: InternalCommand, text: str) -> IntentAnalysis | None:
    if match := _SEAT_REPLY.fullmatch(text):
        return _analysis(Intent.PROVIDE_INFO, seat=int(match[1]))
    if command.clarification_question in {WATER_SEAT_QUESTION, TISSUE_SEAT_QUESTION}:
        if match := _DELIVERY_SEAT_REPLY.fullmatch(text):
            number, ordinal = match.groups()
            seat = (_DELIVERY_ORDINALS[ordinal] if ordinal
                    else int(number) if number.isascii() else _KOREAN_NUMBERS[number])
            return _analysis(Intent.PROVIDE_INFO, seat=seat)
    if command.intent != Intent.POUR:
        return None
    if match := _POUR_SEAT_REPLY.fullmatch(text):
        return _analysis(Intent.PROVIDE_INFO, seat=int(match[1]))
    if re.fullmatch(r"한\s*번", text):
        return _analysis(Intent.PROVIDE_INFO, seat=1)
    if command.beverage == Beverage.WATER and command.target_ratio is None:
        if match := _POUR_SEAT_AND_LEVEL_REPLY.fullmatch(text):
            return _analysis(Intent.PROVIDE_INFO, seat=int(match[1]), ratio=_level_ratio(match[2]))
    return None


def exact_clarification(pending: PendingDialogue, text: str) -> IntentAnalysis | None:
    """Extract explicit, unambiguous information for the active question."""
    command = pending.command
    question = pending.question
    if command.validation_status == ValidationStatus.CONFIRM_REQUIRED:
        if _explicit_approval(text, question):
            return _analysis(Intent.CONFIRM, confirmation=True)
        return None
    if command.validation_status != ValidationStatus.CLARIFY:
        return None

    text = normalize_seat_phrase(text.strip().removesuffix("."))
    if question == Notice.ASK_OBJECT:
        if command.intent == Intent.UNKNOWN and command.clarification_question == DELIVERY_OBJECT_QUESTION:
            text = delivery_item_reply(text)
            if text in {"휴지", "휴지요", "휴지예요", "티슈", "티슈요"}:
                return _analysis(Intent.FETCH_TISSUE)
            if text in _WATER_REPLIES:
                return _analysis(Intent.POUR, beverage=Beverage.WATER)
            item = exact_task_request(text)
            return item if item is not None and item.intent in {Intent.FETCH_TISSUE, Intent.POUR} else None
        return _object_reply(command, text)
    if question == Notice.ASK_LOCATION:
        if match := _LOCATION_REGION_REPLY.fullmatch(text):
            return _analysis(Intent.PROVIDE_INFO, region=_REGIONS[match[1]])
        if match := _LOCATION_SEAT_REPLY.fullmatch(text):
            return _analysis(Intent.PROVIDE_INFO, seat=int(match[1]))
    if question == Notice.ASK_PEOPLE_OR_SEATS:
        text = normalize_meal_transcript(text)
        if text == "투명":
            return _analysis(Intent.PROVIDE_INFO, people_count=2)
        if match := _MEAL_COUNT_REPLY.fullmatch(text):
            number = match[1]
            count = int(number) if number.isascii() else _KOREAN_NUMBERS[number]
            return _analysis(Intent.PROVIDE_INFO, people_count=count)
        if match := _SEAT_REPLY.fullmatch(text):
            return _analysis(Intent.PROVIDE_INFO, seat=int(match[1]))
    if question == Notice.ASK_SEAT:
        return _seat_reply(command, text)
    if question == Notice.ASK_BEVERAGE and text in _WATER_REPLIES:
        return _analysis(Intent.PROVIDE_INFO, beverage=Beverage.WATER)
    if question == Notice.ASK_LEVEL and command.intent == Intent.POUR and command.beverage == Beverage.WATER:
        if re.fullmatch(_LEVEL, text):
            return _analysis(Intent.PROVIDE_INFO, ratio=_level_ratio(text))
        if match := _POUR_LEVEL_REPLY.fullmatch(text):
            return _analysis(Intent.PROVIDE_INFO, ratio=_level_ratio(match[1]))
    return None


def corrected_object_id(command: InternalCommand, text: str) -> str | None:
    if command.intent not in {Intent.SELECT_OBJECT, Intent.MOVE_OBJECT} or not command.object_id:
        return None
    text = normalize_stop_text(text)
    match = _OBJECT_CORRECTION.fullmatch(text)
    code = command.object_id.split("-", 1)[0]
    if match is None or code not in OBJECT_NAMES or (match[2] and spoken_object_code(match[2]) != code):
        return None
    return f"{code}-{match[1]}"
