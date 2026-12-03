"""Repair likely speech-to-text errors in complete meal requests."""

import re

_MEAL = r"식\s*[사싸샤]"
_PREPARE = r"준\s*[비삐피]\s*[해헤]"
_TABLE = r"(?:식\s*[탁딱따]|시\s*[탁탑]|식\s*탁크)"
_CLEAR = r"정\s*[리니이]\s*[해헤]"
_WATER = r"[물뮬믈]"
_TISSUE = r"(?:휴\s*[지찌쥐]|휘\s*지|티\s*[슈수쑤])"
_POUR = r"(?:따라|딸아|따라아)"
_END = r"(?:줘요?|주세요|줄래요?)"
_COUNT = r"(?:\d+|[한두세네일이삼사])\s*명(?:분)?\s*"
_SEAT = r"\d+\s*번\s*(?:자|짜)리\s*에\s*"
_LEVEL = r"(?:반(?:만|절)?|절반|가득|조금만|적당히|\d+(?:\.\d+)?\s*(?:%|퍼센트)|\d+\s*분의\s*\d+)\s*"

_REQUESTS = (
    (re.compile(rf"(?P<count>{_COUNT})?(?:{_MEAL})\s*(?:를\s*)?{_PREPARE}\s*(?P<end>{_END})"),
     "{count}식사 준비해 {end}"),
    (re.compile(rf"(?P<count>{_COUNT}){_PREPARE}\s*(?P<end>{_END})"), "{count}준비해 {end}"),
    (re.compile(rf"{_TABLE}(?:을)?\s*{_CLEAR}\s*(?P<end>{_END})"), "식탁 정리해 {end}"),
    (re.compile(rf"(?P<seat>{_SEAT})?{_WATER}(?:을)?\s*(?P<some>좀\s*)?(?P<level>{_LEVEL})?{_POUR}\s*(?P<end>{_END})"),
     "{seat}물 {some}{level}따라 {end}"),
    (re.compile(rf"{_WATER}(?:을)?\s*(?P<some>좀\s*)?(?P<end>{_END})"), "물 {some}{end}"),
    (re.compile(rf"{_TISSUE}(?:를)?\s*(?P<some>좀\s*)?(?P<verb>가져와|가져다|갖다|갔다|가따)?\s*(?P<end>{_END})"),
     "휴지 {some}{verb} {end}"),
    (re.compile(rf"{_TISSUE}(?:를)?\s*(?P<some>좀\s*)?가져와"), "휴지 {some}가져와"),
)
_BLOCKERS = re.compile(r"말고|않|아니|하지\s*마|지\s*마|지\s*말|그리고|다음에|라면|라고|만약|취소|정지|멈춰")
_MEAL_TERMS = re.compile(rf"{_MEAL}|{_TABLE}|{_TISSUE}|(?<![가-힣]){_WATER}(?![가-힣])|{_WATER}을|{_WATER}\s*{_POUR}")
_REPORT = re.compile(r"(?:했|줬|였|었|았)(?:어요|어|습니다|다)$")


def is_nonrequest_meal_transcript(text: str) -> bool:
    clean = text.strip().rstrip(".!?。！？").strip()
    return bool(_MEAL_TERMS.search(clean) and (_BLOCKERS.search(clean) or _REPORT.search(clean)))


def normalize_meal_transcript(text: str) -> str:
    """Canonicalize only one full request and keep spoken counts, seats and levels."""
    stripped = text.strip().rstrip(".!?。！？").strip()
    if _BLOCKERS.search(stripped):
        return text
    for pattern, template in _REQUESTS:
        if match := pattern.fullmatch(stripped):
            parts = match.groupdict(default="")
            if parts.get("verb") in ("갔다", "가따"):
                parts["verb"] = "갖다"
            return " ".join(template.format(**parts).split())
    return text


def delivery_item_reply(text: str) -> str:
    """Recognize a similar object name while an object question is pending."""
    if re.fullmatch(rf"{_TISSUE}\s*(?:요|예요)?", text):
        return "휴지"
    if re.fullmatch(r"(?:물|뮬)\s*(?:이?요)?", text):
        return "물"
    return text
