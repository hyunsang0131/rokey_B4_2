import json

import pytest
from pydantic import ValidationError

from voice_core.command_schema import (
    Intent,
    IntentAnalysis,
    PourMode,
)


def _payload(**overrides):
    payload = {
        "intent": "POUR",
        "people_count": None,
        "target_seats": [3],
        "beverage": "WATER",
        "target_ratio": 0.5,
        "pour_mode": "TARGET_LEVEL",
        "confirmation": None,
        "ambiguous": False,
        "multiple_intents": False,
        "negated": False,
        "unsupported_parameter": False,
    }
    payload.update(overrides)
    return payload


def test_structured_schema_requires_every_field_and_forbids_extras():
    schema = IntentAnalysis.model_json_schema()

    assert set(schema["required"]) == set(schema["properties"])
    assert schema["additionalProperties"] is False
    assert IntentAnalysis.model_validate_json(
        json.dumps(_payload(target_ratio=1))
    ).target_ratio == 1.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"extra_field": "not allowed"},
        {"people_count": True},
        {"target_seats": ["3"]},
        {"target_ratio": float("nan")},
        {"target_ratio": float("inf")},
        {"intent": "DRIVE_ROBOT"},
        {"pour_mode": "FREE_POUR"},
    ],
)
def test_schema_rejects_extra_wrong_typed_and_nonfinite_data(overrides):
    with pytest.raises(ValidationError):
        IntentAnalysis.model_validate_json(json.dumps(_payload(**overrides)))


def test_python_command_model_uses_typed_enums():
    analysis = IntentAnalysis(
        intent=Intent.SET_TABLE,
        people_count=2,
        target_seats=[],
        beverage=None,
        target_ratio=None,
        pour_mode=None,
        confirmation=None,
        ambiguous=False,
        multiple_intents=False,
        negated=False,
        unsupported_parameter=False,
    )

    assert analysis.intent == Intent.SET_TABLE
    assert analysis.pour_mode is None
