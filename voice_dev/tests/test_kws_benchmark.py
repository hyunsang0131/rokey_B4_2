import wave
from fractions import Fraction
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import kws_benchmark as bench


def test_exact_official_lexicon_lookup_and_oov(tmp_path):
    lexicon = tmp_path / "en.phone"
    lexicon.write_text("HELLO HH\nROCKY R\nSTOP S\nENOUGH IH\n")
    tokens = tmp_path / "tokens.txt"
    tokens.write_text("HH 0\nR 1\nS 2\nIH 3\n")
    assert bench.token_lines(tmp_path) == ["HH R @wake", "S @stop", "IH @enough"]
    settings = bench.SherpaSettings(keyword_overrides=(bench.keyword_override("stop:2.5:0.1"),))
    assert bench.token_lines(tmp_path, settings)[1] == "S :2.5 #0.1 @stop"
    tokens.write_text("HH 0\nR 1\nS 2\n")
    with pytest.raises(ValueError, match="Missing model tokens.*enough"):
        bench.token_lines(tmp_path)
    lexicon.write_text("HELLO HH\nSTOP S\nENOUGH IH\n")
    with pytest.raises(ValueError, match="ROCKY"):
        bench.token_lines(tmp_path)


def test_scoring_counts_misses_duplicates_and_state_gating(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text(
        "start_s,end_s,window_end_s,label,state\n"
        "0,0.5,1,stop,IDLE\n1,1.5,2,stop,IDLE\n"
        "2,2.5,3,negative,IDLE\n3,3.5,4,enough,IDLE\n"
        "4,4.5,5,enough,POURING\n5,5.5,6,wake,STOPPED\n"
    )
    labels = bench.read_labels(path, Fraction(7))
    pairs = [
        ("stop", 0.4), ("stop", 0.6), ("stop", 2.2), ("stop", 6.5),
        ("enough", 3.2), ("enough", 4.6), ("wake", 5.6),
    ]
    raw = [(keyword, round(seconds * 16000)) for keyword, seconds in pairs]
    stop = bench.score(raw, labels, state_policy=False)["stop"]

    assert (stop["actual_utterances"], stop["detected"], stop["missed"]) == (2, 1, 1)
    assert (stop["false_events"], stop["duplicates"], stop["unlabelled_events"]) == (1, 1, 1)
    assert stop["false_per_labeled_negative_hour"] == 900
    assert stop["start_latency_ms"] == {"median": 400, "p95": 400, "count": 1}
    assert stop["end_latency_ms"]["median"] == -100
    gated = bench.apply_state(raw, labels)
    enough = bench.score(gated, labels, state_policy=True)["enough"]
    assert enough["actual_utterances"] == 2
    assert enough["expected_events"] == enough["detected"] == 1
    assert enough["false_events"] == 0
    assert enough["end_latency_ms"]["median"] == 100
    assert bench.event_rows(gated, labels)[-1]["action"] == "RELEASE_REQUEST"


def test_stop_takes_priority_at_same_sample():
    assert bench.apply_state([("wake", 320), ("stop", 320)], []) == [("stop", 320)]


def test_legacy_windows_do_not_claim_latency(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("start_s,end_s,label\n0,1,stop\n1,2,negative\n")
    labels = bench.read_labels(path, Fraction(2))
    stop = bench.score([("stop", 16000)], labels, state_policy=False)["stop"]
    assert stop["detected"] == 1
    assert stop["start_latency_ms"] is stop["end_latency_ms"] is None
    assert list(bench.score([], labels, state_policy=False, keywords=("stop",))) == ["stop"]


@pytest.mark.parametrize("options", [
    {"keywords_threshold": 1.1}, {"keywords_score": float("nan")},
    {"num_trailing_blanks": -1}, {"max_active_paths": 0}, {"tail_padding_ms": -1},
    {"keyword_overrides": (("other", 1, 0.25),)},
    {"keyword_overrides": (("stop", 1, 0),)},
    {"keyword_overrides": (("stop", 1, 0.25), ("stop", 2, 0.2))},
])
def test_invalid_sherpa_settings_are_rejected(options):
    with pytest.raises(ValueError):
        bench.SherpaSettings(**options)


def test_tail_padding_is_eof_only_and_separate_from_observed_audio():
    class Stream:
        def __init__(self):
            self.audio = []

        def accept_waveform(self, rate, pcm):
            self.audio.extend(pcm)

        def input_finished(self):
            pass

    replay = bench.SherpaReplay.__new__(bench.SherpaReplay)
    replay.settings = bench.SherpaSettings(tail_padding_ms=20)
    replay.stream = Stream()
    replay._decode = lambda now, source: [(now, source)]
    assert replay.finalize("IDLE", Fraction(3), vad_end=True) == [(3, "vad_end")]
    assert replay.stream.audio == []
    assert replay.finalize("IDLE", Fraction(3)) == [(3, "eof")]
    assert replay.stream.audio == [0] * 320


def test_sherpa_receives_normalized_pcm16_with_sample_clock():
    class Stream:
        def accept_waveform(self, rate, frame):
            assert rate == 16000
            assert frame.dtype == np.float32
            np.testing.assert_array_equal(frame, [-1.0, 0.0, 32767 / 32768])

    replay = bench.SherpaReplay.__new__(bench.SherpaReplay)
    replay.stream = Stream()
    replay._decode = lambda now, source: (now, source)
    frame = np.array([-32768, 0, 32767], dtype=np.int16)
    assert replay.process_frame(frame, "IDLE", Fraction(3, 16000), 0) == (
        Fraction(3, 16000), "stream",
    )


def test_sherpa_reads_consumed_detection_once():
    replay = bench.SherpaReplay.__new__(bench.SherpaReplay)
    replay.stream = object()
    replay.spotter = Mock()
    replay.spotter.is_ready.side_effect = [True, False]
    read = replay.spotter.keyword_spotter.get_result
    read.return_value = SimpleNamespace(keyword="stop", tokens=["S", "T"], timestamps=[0.1, 0.2])
    replay.diagnostics = []

    assert replay._decode(Fraction(1), "stream") == ["stop"]
    read.assert_called_once_with(replay.stream)
    assert replay.diagnostics[0]["decoder_token_times_s"] == [0.1, 0.2]


def test_replay_uses_audio_clock_for_short_final_frame(tmp_path, monkeypatch):
    class Fake:
        sample_rate = 16000

        def process_frame(self, frame, operation_context, now, sample_index):
            assert frame.dtype == np.int16
            assert now == Fraction(sample_index + frame.size, 16000)
            return ["wake"]

        def finalize(self, operation_context, now, *, vad_end=False):
            assert now == Fraction(321, 16000)
            return []

    path = tmp_path / "input.wav"
    with wave.open(str(path), "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        writer.writeframes(bytes(642))
    monkeypatch.setattr(bench, "VoskReplay", lambda _: Fake())
    assert bench.replay(path, "vosk", tmp_path, False)["events"] == [
        ("wake", 320), ("wake", 321),
    ]
