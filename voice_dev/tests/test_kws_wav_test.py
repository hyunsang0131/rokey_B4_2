import json
import wave
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

import kws_wav_test as diagnostic
from voice_core.wake_detector import WakeWordDetector


def write_wav(path, pcm, rate=16_000):
    with wave.open(str(path), "wb") as writer:
        writer.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        writer.writeframes(pcm)


class ScriptedRecognizer:
    def __init__(self, script, final_text):
        self.script = iter(script)
        self.final_text = final_text
        self.frames = []
        self.resets = 0

    def AcceptWaveform(self, pcm):
        self.frames.append(pcm)
        self.kind, self.text = next(self.script)
        return self.kind == "result"

    def SetWords(self, enabled):
        assert enabled

    def PartialResult(self):
        return json.dumps({"partial": self.text})

    def Result(self):
        return json.dumps({"text": self.text})

    def FinalResult(self):
        return json.dumps({"text": self.final_text})

    def Reset(self):
        self.resets += 1


def test_all_conditions_get_same_pcm_and_audio_clock(tmp_path, monkeypatch, capsys):
    phrase = ("partial", "jarvis")
    script = (
        [phrase] * 11 + [("result", "jarvis bring water")]
        + [phrase] * 14 + [("result", "")]
        + [phrase] * 16 + [("result", "jarvis")]
        + [phrase, ("partial", "hello jarvis"), ("result", "hello")]
    )
    path = tmp_path / "input.wav"
    pcm = np.arange(len(script) * 320 - 7, dtype="<i2").tobytes()
    write_wav(path, pcm)
    recognizers = []

    def new_detector(*args, **kwargs):
        assert args == (diagnostic.MODEL_PATH,)
        assert kwargs["sample_rate"] == 16_000
        assert kwargs["grammar"] == ["jarvis", "[unk]"]
        recognizer = ScriptedRecognizer(script, "jarvis")
        recognizers.append(recognizer)
        return WakeWordDetector(*args, **kwargs, recognizer=recognizer)

    monkeypatch.setattr(diagnostic, "WakeWordDetector", new_detector)
    results = {
        condition.name: diagnostic.compare_condition(path, condition)
        for condition in diagnostic.CONDITIONS
    }

    assert results == {
        "A": [43 * 320],
        "B": [11 * 320, 23 * 320, 38 * 320],
        "C": [26 * 320, 41 * 320],
        "D": [12 * 320, 44 * 320, len(pcm) // 2],
        "E": [12 * 320, 43 * 320],
    }
    assert len(recognizers) == 5
    for recognizer in recognizers:
        assert b"".join(recognizer.frames) == pcm
        assert all(len(frame) == 640 for frame in recognizer.frames[:-1])
        assert len(recognizer.frames[-1]) == 626
        assert recognizer.resets == 4
    output = capsys.readouterr().out
    for marker in ("PartialResult", "Result", "FinalResult", "CANDIDATE", "CANCEL", "RESET"):
        assert f"[{marker}]" in output
    assert "hello jarvis" in output
    assert "[KWS EVENT] sample=3840 audio_s=0.2400 source=result_fallback" in output
    assert "held_ms=200.0" in output


@pytest.mark.parametrize("text", ["jar", "hello rocky", "hello jarvis", "[unk] jarvis"])
def test_fallback_rejects_nonprefix_text(text, tmp_path, monkeypatch):
    path = tmp_path / "input.wav"
    write_wav(path, bytes(640))
    recognizer = ScriptedRecognizer([("result", text)], text)
    monkeypatch.setattr(
        diagnostic, "WakeWordDetector",
        lambda *args, **kwargs: WakeWordDetector(*args, **kwargs, recognizer=recognizer),
    )

    assert diagnostic.compare_condition(path, diagnostic.CONDITIONS[-1]) == []


def test_label_scores_use_one_hit_per_interval_and_report_unlabelled(tmp_path, capsys):
    labels = tmp_path / "labels.csv"
    labels.write_text("start_s,end_s,label\n0,1,wake\n1,2,negative\n3,4,wake\n")
    trials = diagnostic.read_trials(labels, Fraction(4))

    diagnostic.report_scores(trials, [8000, 16000, 24000, 40000])

    output = capsys.readouterr().out
    assert "recognition_rate=50.0% (1/2)" in output
    assert "false_activation_rate=100.0% (1/1)" in output
    assert "unlabelled_events=1" in output


@pytest.mark.parametrize("row", ["0.5,2,negative", "1,5,wake", "1,2,other", "NaN,2,wake"])
def test_invalid_labels_are_rejected(row, tmp_path):
    labels = tmp_path / "labels.csv"
    labels.write_text(f"start_s,end_s,label\n0,1,wake\n{row}\n")

    with pytest.raises(ValueError, match="line 3"):
        diagnostic.read_trials(labels, Fraction(4))


def test_cli_without_labels_does_not_report_rates(tmp_path, monkeypatch, capsys):
    path = tmp_path / "input.wav"
    write_wav(path, bytes(640))
    calls = []
    monkeypatch.setattr(diagnostic, "compare_condition", lambda _, condition, config, **kw: calls.append((condition, kw["wake_phrase"])))

    assert diagnostic.main([str(path)]) == 0
    assert calls == [(condition, "jarvis") for condition in diagnostic.CONDITIONS]
    assert "[SCORE]" not in capsys.readouterr().out


def test_cli_rejects_wrong_wav_format(tmp_path, capsys):
    path = tmp_path / "input.wav"
    write_wav(path, bytes(640), rate=8000)

    assert diagnostic.main([str(path)]) == 1
    assert "16000 Hz" in capsys.readouterr().err


@pytest.mark.parametrize("index", [1, 2, 3])
@pytest.mark.parametrize("carried_prefix", [False, True])
def test_vad_rearms_only_at_speech_boundary(
    tmp_path, monkeypatch, capsys, index, carried_prefix
):
    class IndexedRecognizer(ScriptedRecognizer):
        def AcceptWaveform(self, pcm):
            frame = int.from_bytes(pcm[:2], "little")
            self.frames.append(frame)
            self.text = "jarvis" if carried_prefix or frame <= 18 or frame >= 22 else ""
            return False

    class FakeVAD:
        frame = 0

        def process_frame(self, frame):
            self.frame += 1
            if self.frame in (1, 22):
                yield SimpleNamespace(
                    speech_started_sample=(self.frame - 1) * 320, speech_ended=None
                )
            if self.frame in (18, 40):
                yield SimpleNamespace(
                    speech_started_sample=None,
                    speech_ended=SimpleNamespace(
                        end_sample=self.frame * 320, valid=True, too_long=False
                    ),
                )

    path = tmp_path / "input.wav"
    write_wav(path, np.repeat(np.arange(1, 41, dtype="<i2"), 320).tobytes())
    recognizer = IndexedRecognizer([], "")
    factory = diagnostic.RearmWakeDetector
    monkeypatch.setattr(
        diagnostic, "RearmWakeDetector",
        lambda *args, **kwargs: factory(*args, **kwargs, recognizer=recognizer),
    )
    monkeypatch.setattr(diagnostic, "make_diagnostic_vad", lambda _: FakeVAD())

    events = diagnostic.compare_condition(
        path, diagnostic.REARM_CONDITIONS[index],
        {"wake": {"english": {"pre_roll_ms": 1500}}},
    )

    expected = [16 * 320] if index == 1 and carried_prefix else [16 * 320, 37 * 320]
    assert events == expected
    assert recognizer.resets == (0 if index == 1 else 2)
    assert recognizer.frames == list(range(1, 41))
    output = capsys.readouterr().out
    assert output.count("[REARM]") == 2
    assert "[VAD SCORE] duplicates=0 outside_speech=0" in output
    assert ("[PRE-ROLL] samples=[5760,6720)" in output) == (index == 3)


def test_only_explicit_legacy_option_uses_hello_rocky(tmp_path, monkeypatch):
    path = tmp_path / "input.wav"
    write_wav(path, bytes(640))
    calls = []

    def compare(_, condition, config, *, wake_phrase):
        calls.append(wake_phrase)
        return []

    monkeypatch.setattr(diagnostic, "compare_condition", compare)
    assert diagnostic.main([str(path), "--legacy-hello-rocky"]) == 0
    assert calls == ["hello rocky"] * len(diagnostic.CONDITIONS)
