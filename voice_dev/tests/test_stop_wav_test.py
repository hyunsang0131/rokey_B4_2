import wave
from fractions import Fraction
from unittest.mock import Mock

import stop_wav_test as diagnostic
from kws_wav_test import Trial, read_trials


def test_stop_replay_reports_confidence_and_partial_event(tmp_path, monkeypatch, capsys):
    path = tmp_path / "input.wav"
    with wave.open(str(path), "wb") as writer:
        writer.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        writer.writeframes(bytes(11 * 640))

    model = Mock()
    model.vosk_model_find_word.return_value = 1
    recognizer = Mock()
    recognizer.AcceptWaveform.return_value = False
    recognizer.PartialResult.return_value = (
        '{"partial":"stop","partial_result":[{"word":"stop","conf":0.31}]}'
    )
    recognizer.FinalResult.return_value = '{"text":""}'
    monkeypatch.setattr(diagnostic, "KaldiRecognizer", lambda *_: recognizer)

    events = diagnostic.compare_stop(path, model, {"stop": {"pre_roll_ms": 500}}, False, False)

    assert events == [3520]
    output = capsys.readouterr().out
    assert "source=partial held_ms=200.0" in output
    assert "'conf': 0.31" in output
    assert "[FinalResult]" in output
    assert "[STOP SUMMARY] candidates=1 events=1" in output


def test_stop_scores_count_negative_events_and_positive_delay(tmp_path, capsys):
    path = tmp_path / "labels.csv"
    path.write_text("start_s,end_s,label\n0,1,stop\n1,2,stop\n2,3,negative\n")
    trials = read_trials(path, Fraction(4), "stop")
    assert trials[0] == Trial(Fraction(0), Fraction(1), "stop")

    diagnostic.report_stop_scores(trials, [3200, 35200, 36800, 56000])

    output = capsys.readouterr().out
    assert "first_event_from_start_ms=200.0" in output
    assert "miss_rate=50.0% (1/2) false_events=2 unlabelled_events=1" in output
