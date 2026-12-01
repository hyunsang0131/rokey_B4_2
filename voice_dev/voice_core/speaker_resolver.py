"""Conservative interface for optional speaker-to-seat hints."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class SpeakerObservation:
    seat_number: int | None
    confidence: float
    observed_monotonic: float
    speaker_count: int = 1


@dataclass(frozen=True)
class SpeakerResolution:
    seat_number: int | None
    reason: str


class SpeakerResolver:
    """Resolve a seat only when an explicitly configured hint is trustworthy."""

    def __init__(
        self,
        confidence_threshold: float | None = None,
        maximum_age_seconds: float = 1.0,
    ) -> None:
        if confidence_threshold is not None and not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")
        if maximum_age_seconds <= 0:
            raise ValueError("maximum_age_seconds must be positive")
        self.confidence_threshold = confidence_threshold
        self.maximum_age_seconds = maximum_age_seconds

    def resolve(
        self,
        observation: SpeakerObservation | None,
        now: float | None = None,
    ) -> SpeakerResolution:
        if observation is None:
            return SpeakerResolution(None, "no speaker observation")
        if self.confidence_threshold is None:
            return SpeakerResolution(None, "confidence threshold is not configured")
        if observation.speaker_count != 1:
            return SpeakerResolution(None, "speaker count is not exactly one")
        if observation.seat_number not in {1, 2, 3, 4}:
            return SpeakerResolution(None, "seat number is missing or outside 1..4")
        if not math.isfinite(observation.confidence):
            return SpeakerResolution(None, "confidence is not finite")
        if observation.confidence < self.confidence_threshold:
            return SpeakerResolution(None, "confidence is below the configured threshold")
        current_time = time.monotonic() if now is None else now
        age_seconds = current_time - observation.observed_monotonic
        if age_seconds < 0:
            return SpeakerResolution(None, "observation timestamp is in the future")
        if age_seconds > self.maximum_age_seconds:
            return SpeakerResolution(None, "speaker observation is stale")
        return SpeakerResolution(observation.seat_number, "trusted single-speaker observation")
