"""Meal vocabulary used as evidence for classification, never as a command."""

import re

from voice_core.command_schema import Intent

UNSUPPORTED_JUICE = re.compile(r"(?:포도|오렌지)\s*(?:주스|쥬스)")

ACTION_TERMS = {
    Intent.SELECT_OBJECT: ("고르", "골라", "선택", "집어"),
    Intent.MOVE_OBJECT: ("옮겨", "옮기", "이동"),
    Intent.SET_TABLE: ("식사 준비", "준비", "세팅", "차려", "상차림", "상 차림"),
    Intent.POUR: ("따라", "따르", "따를"),
    Intent.STOP_POUR: ("그만 따라", "따르기 중단"),
    Intent.FETCH_TISSUE: ("휴지", "티슈"),
    Intent.WIPE_TABLE: ("닦", "얼룩"),
    Intent.CLEAR_TABLE: ("치워", "치우", "정리"),
    Intent.STOP: ("정지", "멈춰", "멈추", "중지"),
    Intent.RESUME: ("해제", "재개"),
    Intent.CANCEL: ("취소", "그만해"),
}

TERM_PATTERNS = {
    "객체": r"그릇|접시|컵|물건|휴지|티슈|\b[A-Za-z][A-Za-z0-9]*-\d+\b",
    "음료": r"(?<![가-힣])물(?=$|[^가-힣]|[을은이도])",
    "숫자": r"\d+(?:\.\d+)?|(?:한|두|세|네|다섯|여섯|일곱|여덟|아홉|열|일|이|삼|사|오)(?=\s*(?:명|번|자리|퍼센트|분의))",
    "위치": r"자리|식탁|테이블|가운데|중앙|저기|여기",
    "방향": r"왼쪽|오른쪽|가운데|중앙",
    "수위": r"수위|절반|반만|(?<![가-힣])반(?![가-힣])|[-+]?\d+(?:\.\d+)?\s*(?:%|퍼센트)|\d+\s*분의\s*\d+|퍼센트|가득|조금만|적당히",
    "긍정": r"(?<![가-힣])(?:네(?!\s*명)|예|맞아요|좋아요|진행해\s*주세요)(?![가-힣])",
    "부정": r"아니요|아니에요|지\s*마|하지\s*않|안\s+(?:해|돼|따라|옮겨)",
}

# Only explicit report/quotation and negative endings. Ambiguous grammar stays
# with the model and validator, including the existing negated POUR exception.
_REPORT_END = re.compile(
    r"(?:(?:했|됐|였|랐|겼|았|었|췄|웠|왔)(?:어|어요|습니다|다)|"
    r"라고\s*(?:했어|말했어|말했어요|말했지|했어요))$"
)
_REQUEST_BEFORE_REPORT = re.compile(r"(?:줘|주세요|줄래요|부탁해요?)\s*[,.;!?]")
_NEGATIVE_END = re.compile(r"지\s*(?:마(?:요|세요)?|말아\s*(?:줘|주세요))$")


def lexical_evidence(text: str) -> dict[str, list[str]]:
    evidence = {
        label: list(dict.fromkeys(re.findall(pattern, text, re.IGNORECASE)))[:8]
        for label, pattern in TERM_PATTERNS.items()
    }
    matches = {intent.value: [term for term in terms if term in text]
               for intent, terms in ACTION_TERMS.items()}
    actions = [intent for intent, terms in matches.items() if terms]
    # A fetch verb is useful evidence even if STT lost the object. It cannot
    # establish that the intended object was tissue.
    fetch_terms = re.findall(r"가져(?:다|가|와|오)?", text)
    if actions or fetch_terms:
        evidence["동작"] = list(dict.fromkeys([term for terms in matches.values() for term in terms] + fetch_terms))
    if actions:
        evidence["명령 후보"] = actions
    return {label: values for label, values in evidence.items() if values}


def is_repeated_transcript(text: str) -> bool:
    """Block whole-output repetition loops without rewriting any words."""
    words = re.findall(r"[^\W_]+", text.casefold())
    for width in range(1, len(words) // 4 + 1):
        count, remainder = divmod(len(words), width)
        if remainder == 0 and words == words[:width] * count:
            return True
        if count >= 6:
            expected = words[:width] * count + words[:remainder]
            if words[:-1] == expected[:-1] and expected[-1].startswith(words[-1]):
                return True
    return False


def is_explicit_report(text: str) -> bool:
    return bool(_REPORT_END.search(text.rstrip(" .!?。！？"))
                and not _REQUEST_BEFORE_REPORT.search(text))


def is_negative_request(text: str) -> bool:
    return bool(_NEGATIVE_END.search(text.rstrip(" .!?。！？")))


# Recovery is limited to speech-shaped requests with a single domain match.
_RECOVERY_PATTERNS = {
    Intent.FETCH_TISSUE: r"(?:휴지|휴쥐|티슈|티수)\s*(?:를|좀|한\s*장)?\s*(?:가져|갖다|줘|주세요|줄래|부탁)",
    Intent.SET_TABLE: r"(?:그릇|그륵|자리|식사|상차림).*(?:세팅|셋팅|차려|준비)",
    Intent.CLEAR_TABLE: r"(?:식탁|그릇|그륵|식기)\s*(?:위|을|를|은|는)?\s*(?:전체|전부|모두|다)\s*(?:정리|치워|치우|거둬)",
    Intent.POUR: r"(?:^|\s)물(?:을|로|은|만)?\s.*(?:따라|딸아|떠라|떨어|채워)",
    Intent.WIPE_TABLE: r"(?:얼룩|얼록|식탁|자리|흘린).*(?:닦|닥아|닦아)",
    Intent.SELECT_OBJECT: r"(?:그릇|그륵).*(?:골라|고르|선택|선텍)",
    Intent.MOVE_OBJECT: r"(?:그릇|그륵|고른).*(?:옮겨|옴겨|옮기|이동)",
}


def uncertain_action_candidate(text: str) -> Intent | None:
    text = text.rstrip(" .!?。！？")
    if (
        len(text) > 80 or not re.search(r"(?:줘|주세요|줄래(?:요)?|부탁해(?:요)?)$", text)
        or re.search(r"말고|않|하지\s*마|그리고|다음에|라면|라고|만약|취소|정지|멈춰", text)
        or is_explicit_report(text) or is_negative_request(text) or UNSUPPORTED_JUICE.search(text)
    ):
        return None
    matches = [intent for intent, pattern in _RECOVERY_PATTERNS.items() if re.search(pattern, text)]
    if len(matches) != 1:
        return None
    candidate = matches[0]
    if candidate == Intent.CLEAR_TABLE and re.search(
        r"[0-9]|선택한|고른|한\s*개|하나|일부", text,
    ):
        return None
    return candidate
