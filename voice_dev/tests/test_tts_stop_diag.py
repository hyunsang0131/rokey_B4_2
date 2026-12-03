import json
from fractions import Fraction

import numpy as np
import pytest

from kws_wav_test import Trial
from tts_stop_diag import (
    CompletedPolicies, playback_context, read_capture, read_speech_bounds, scores, signal_level,
)


@pytest.mark.parametrize("completion,vad_end,expected", [
    ("result", False, ("result", "agreement")),
    ("final", True, ("vad_final", "agreement")),
    ("final", False, ()),
])
def test_same_stable_partial_and_completed_text(completion, vad_end, expected):
    policies = CompletedPolicies()
    assert policies.consume("partial", "stop", 3200, False) == ()
    assert policies.consume("partial", "stop", 6400, False) == ()
    assert policies.consume(completion, "stop", 6720, vad_end) == expected
    assert policies.partial is None


@pytest.mark.parametrize("interrupt", ["changed", "reset", "different", "too_short"])
def test_policy_agreement_requires_uninterrupted_observed_matching_partial(interrupt):
    policies = CompletedPolicies()
    policies.consume("partial", "stop", 3200, False)
    policies.consume("partial", "stop", 6080 if interrupt == "too_short" else 6400, False)
    if interrupt == "changed":
        policies.consume("partial", None, 6500, False)
    if interrupt == "reset":
        policies.reset()
    phrase = "stop stop" if interrupt == "different" else "stop"
    assert policies.consume("result", phrase, 6720, False) == ("result",)


def test_scoring_does_not_credit_pre_onset_events_or_invent_onset_without_labels():
    trials = [Trial(Fraction(0), Fraction(1), "negative"), Trial(Fraction(1), Fraction(2), "stop")]
    events = {"stable": [8000, 16400, 20800, 24000, 36000]}
    row = scores(events, trials, {Fraction(1): (Fraction("1.1"), Fraction("1.4"))})["stable"]
    assert row["false_events"] == row["unlabelled_events"] == row["duplicate_events"] == 1
    assert row["premature_events"] == 1
    assert row["onset_latency_ms"] == [200.0] and row["speech_end_latency_ms"] == [-100.0]
    assert scores(events, trials)["stable"]["onset_latency_ms"] == []


def test_capture_intervals_align_by_request_id(tmp_path):
    path = tmp_path / "capture.jsonl"
    events = [
        dict(kind="playback", event="started", request_id="a", asset="wake", sample_estimate=320),
        dict(kind="playback", event="finished", request_id="a", asset="wake", sample_estimate=960),
        dict(kind="capture_summary", input_overflow=1),
    ]
    path.write_text("\n".join(json.dumps(row) for row in events))
    intervals, capture = read_capture(path)
    assert playback_context(640, intervals) == ["wake"]
    assert playback_context(960, intervals) == []
    assert capture["input_overflow"] == 1


def test_speech_bounds_validate_against_annotated_window(tmp_path):
    labels = tmp_path / "speech.csv"
    trials = [Trial(Fraction(1), Fraction(2), "stop")]
    labels.write_text("start_s,speech_start_s,speech_end_s\n1,1.1,1.5\n")
    assert read_speech_bounds(labels, trials)[Fraction(1)] == (Fraction("1.1"), Fraction("1.5"))
    labels.write_text("start_s,speech_start_s,speech_end_s\n1,0.9,1.5\n")
    with pytest.raises(ValueError):
        read_speech_bounds(labels, trials)


def test_pcm16_negative_full_scale_does_not_wrap_peak():
    signal = np.array([-32768, 0], dtype=np.int16)
    assert signal_level(signal) == {"rms_pcm": 23170.48, "peak_pcm": 32768}
