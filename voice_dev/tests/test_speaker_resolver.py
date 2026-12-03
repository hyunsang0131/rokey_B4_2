from voice_core.speaker_resolver import (
    SpeakerObservation,
    SpeakerResolver,
)


def test_resolver_requires_a_configured_threshold():
    result = SpeakerResolver().resolve(
        SpeakerObservation(1, 0.99, observed_monotonic=1.0),
        now=1.1,
    )

    assert result.seat_number is None
    assert "not configured" in result.reason


def test_resolver_accepts_fresh_single_speaker_with_explicit_threshold():
    result = SpeakerResolver(0.8, maximum_age_seconds=1.0).resolve(
        SpeakerObservation(2, 0.8, observed_monotonic=1.0),
        now=1.5,
    )

    assert result.seat_number == 2
