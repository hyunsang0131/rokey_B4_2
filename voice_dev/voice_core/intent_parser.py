"""Low-risk text normalization and structured intent parsing."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

from voice_core.command_schema import Intent, IntentAnalysis
from voice_core.meal_vocabulary import ACTION_TERMS, is_explicit_report, is_negative_request
from voice_core.llm_client import LLMClient, LLMParseResult


@dataclass(frozen=True)
class IntentParseResult:
    normalized_text: str
    analysis: IntentAnalysis
    api_call_seconds: float


def normalize_command_text(text: str) -> str:
    """Normalize Unicode and whitespace without rewriting command semantics."""
    normalized = unicodedata.normalize("NFC", text)
    return " ".join(normalized.split())


class IntentParser:
    def __init__(self, client: LLMClient) -> None:
        self.client = client

    def parse(self, text: str, *, context: str | None = None) -> IntentParseResult:
        normalized_text = normalize_command_text(text)
        if not normalized_text:
            raise ValueError("LLM 분석 입력이 비어 있습니다.")
        result: LLMParseResult = (
            self.client.analyze(normalized_text, context=context)
            if context else self.client.analyze(normalized_text)
        )
        analysis = result.analysis
        if analysis.intent in ACTION_TERMS:
            if is_explicit_report(normalized_text):
                analysis = analysis.model_copy(update={"intent": Intent.NO_COMMAND})
            elif is_negative_request(normalized_text):
                analysis = analysis.model_copy(update={"negated": True})
        return IntentParseResult(
            normalized_text=normalized_text,
            analysis=analysis,
            api_call_seconds=result.api_call_seconds,
        )
