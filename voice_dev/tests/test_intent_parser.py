from types import SimpleNamespace

import pytest

from voice_core.command_schema import Intent, IntentAnalysis
from voice_core.intent_parser import IntentParser


class FakeLLMClient:
    def __init__(self):
        self.inputs = []

    def analyze(self, text):
        self.inputs.append(text)
        return SimpleNamespace(
            analysis=IntentAnalysis(
                intent=Intent.STOP,
                people_count=None,
                target_seats=[],
                beverage=None,
                target_ratio=None,
                pour_mode=None,
                confirmation=None,
                ambiguous=False,
                multiple_intents=False,
                negated=False,
                unsupported_parameter=False,
            ),
            api_call_seconds=0.2,
        )


def test_intent_parser_normalizes_unicode_and_whitespace_only():
    client = FakeLLMClient()
    result = IntentParser(client).parse("  멈춰\t줘  ")

    assert result.normalized_text == "멈춰 줘"
    assert client.inputs == ["멈춰 줘"]
    assert result.analysis.intent == Intent.STOP
    assert result.api_call_seconds == 0.2


@pytest.mark.parametrize(
    "text",
    [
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
        "0.5만 따라 줘",
        "-10%만 따라 줘",
    ],
)
def test_intent_parser_preserves_numbers_percentages_and_fractions(text):
    client = FakeLLMClient()

    result = IntentParser(client).parse(text)

    assert result.normalized_text == text
    assert client.inputs == [text]


@pytest.mark.parametrize("text", ["아까 물을 따랐어요", "정지라고 말했어요", "식탁을 정리했어요"])
def test_report_does_not_become_a_command_if_model_misclassifies(text):
    assert IntentParser(FakeLLMClient()).parse(text).analysis.intent == Intent.NO_COMMAND


def test_explicit_negative_remains_negative_if_model_omits_flag():
    assert IntentParser(FakeLLMClient()).parse("멈추지 마").analysis.negated


def test_lexical_hints_are_evidence_of_fields_and_possible_action():
    from voice_core.meal_vocabulary import lexical_evidence

    hints = lexical_evidence("2번 자리 오른쪽으로 그릇 BOWL-2 옮겨, 물은 50%만 따라")
    assert hints["객체"] == ["그릇", "BOWL-2"]
    assert hints["방향"] == ["오른쪽"]
    assert hints["수위"] == ["50%"]
    assert hints["명령 후보"] == ["MOVE_OBJECT", "POUR"]
    assert lexical_evidence("네 명") == {"숫자": ["네"]}


@pytest.mark.parametrize("text", [
    "식탁 정리해 줘", "정지 정지 정지", "식탁 정리, 식탁 정리, 하지 마",
    "컵을 옮겨 줘. 컵을 옮기는 건 내일 하자",
])
def test_repetition_guard_does_not_rewrite_commands_or_negation(text):
    from voice_core.meal_vocabulary import is_repeated_transcript

    assert not is_repeated_transcript(text)


def test_fetch_verb_and_unknown_percent_are_hints_without_inferred_fields():
    from voice_core.meal_vocabulary import lexical_evidence

    assert lexical_evidence("가져다 줘.") == {"동작": ["가져다"]}
    assert lexical_evidence("퍼센트 그릇을 옮겨줘")["수위"] == ["퍼센트"]
    assert "숫자" not in lexical_evidence("퍼센트 그릇을 옮겨줘")
