"""Structured intent and internal command models for Phase 3."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class Intent(str, Enum):
    SELECT_OBJECT = "SELECT_OBJECT"
    MOVE_OBJECT = "MOVE_OBJECT"
    FETCH_TISSUE = "FETCH_TISSUE"
    WIPE_TABLE = "WIPE_TABLE"
    SET_TABLE = "SET_TABLE"
    CLEAR_TABLE = "CLEAR_TABLE"
    POUR = "POUR"
    STOP = "STOP"
    STOP_POUR = "STOP_POUR"
    RESUME = "RESUME"
    CANCEL = "CANCEL"
    CONFIRM = "CONFIRM"
    DENY = "DENY"
    PROVIDE_INFO = "PROVIDE_INFO"
    NO_COMMAND = "NO_COMMAND"
    UNKNOWN = "UNKNOWN"


class TableRegion(str, Enum):
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    CENTER = "CENTER"


@dataclass(frozen=True)
class ObjectSelection:
    object_id: str
    source: str
    selection_id: str


class Beverage(str, Enum):
    WATER = "WATER"


class PourMode(str, Enum):
    TARGET_LEVEL = "TARGET_LEVEL"
    UNTIL_STOP = "UNTIL_STOP"


def target_percent(ratio: float) -> str:
    """Shift the shortest round-trip decimal without rounding the approved value."""
    percent = format(Decimal(str(ratio)).scaleb(2), "f")
    return percent.rstrip("0").rstrip(".") if "." in percent else percent


class ValidationStatus(str, Enum):
    READY = "READY"
    CLARIFY = "CLARIFY"
    CONFIRM_REQUIRED = "CONFIRM_REQUIRED"
    REJECT = "REJECT"


def _require_structured_properties(schema: dict) -> None:
    # The API contract requires explicit values. Defaults preserve older
    # in-process callers and diagnostic JSON with no object fields.
    schema["required"] = list(schema["properties"])
    for field in schema["properties"].values():
        field.pop("default", None)


class IntentAnalysis(BaseModel):
    """Strict model output. Nullable fields remain required in JSON Schema."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        json_schema_extra=_require_structured_properties,
    )

    intent: Intent
    people_count: int | None
    target_seats: list[int]
    beverage: Beverage | None
    target_ratio: float | None
    pour_mode: PourMode | None
    confirmation: bool | None
    ambiguous: bool
    multiple_intents: bool
    negated: bool
    unsupported_parameter: bool
    object_id: str | None = None
    use_selected_object: bool = Field(default_factory=lambda: False)
    target_region: TableRegion | None = None


@dataclass(frozen=True)
class InternalCommand:
    """Validated intent plus Python-generated provenance and disposition."""

    command_id: str
    session_id: str | None
    source: str
    timestamp: str
    raw_text: str
    intent: Intent
    people_count: int | None
    target_seats: tuple[int, ...]
    beverage: Beverage | None
    target_ratio: float | None
    pour_mode: PourMode | None
    confirmation: bool | None
    ambiguous: bool
    multiple_intents: bool
    negated: bool
    unsupported_parameter: bool
    missing_fields: tuple[str, ...]
    validation_status: ValidationStatus
    requires_confirmation: bool
    clarification_question: str | None
    rejection_reason: str | None
    related_command_id: str | None = None
    safety_block_reason: str | None = None
    rejection_code: str | None = None
    object_id: str | None = None
    use_selected_object: bool = False
    target_region: TableRegion | None = None
    object_selection: ObjectSelection | None = None
