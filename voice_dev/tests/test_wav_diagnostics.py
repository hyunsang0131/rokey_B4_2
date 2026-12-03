import threading
import wave
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import sounddevice as sd

import main as voice_cli
from main import _print_stop_update, build_parser
from voice_core.audio_input import AudioInput
from voice_core.stop_audio import StopAudioPipeline
from voice_core.stop_detector import StopDetector
from voice_core.wav_diagnostics import StopWavCapture, wav_summary
from vosk_wav_test import recognize_wav


def test_capture_requires_explicit_stop_test_option():
    parser = build_parser()
    assert parser.parse_args(["stop-test"]).capture_wav_dir is None
    args = parser.parse_args(["stop-test", "--capture-wav-dir", "recording"])
    assert args.capture_wav_dir == Path("recording")


def test_stop_test_cli_saves_both_wavs_on_interrupt(tmp_path, monkeypatch, capsys):
    audio = AudioInput(device_index=0)
    recognizer = Mock()
    recognizer.AcceptWaveform.return_value = False
    recognizer.PartialResult.return_value = '{"partial": ""}'
    detector = StopDetector("/unused", recognizer=recognizer)
    frame = np.full((320, 1), 256, dtype=np.int16)
    read_frame = audio.read_frame_with_index

    def start():
        audio._stream = Mock(samplerate=16000.0, active=True)
        audio._callback(frame, len(frame), None, sd.CallbackFlags())

    def read_then_interrupt(timeout):
        if audio.frames.empty():
            raise KeyboardInterrupt
        return read_frame(timeout)

    monkeypatch.setattr(audio, "start", start)
    monkeypatch.setattr(audio, "read_frame_with_index", read_then_interrupt)
    monkeypatch.setattr(voice_cli, "_audio_settings", lambda *_: (audio, 16000, 320, "C270"))
    monkeypatch.setattr(voice_cli, "StopDetector", lambda *_, **__: detector)
    monkeypatch.setattr(voice_cli, "_start_stop_control_listener", lambda: None)
    directory = tmp_path / "session"

    assert voice_cli.main(["stop-test", "--no-vad", "--capture-wav-dir", str(directory)]) == 0

    for name in ("mic.wav", "vosk.wav"):
        with wave.open(str(directory / name), "rb") as reader:
            assert reader.readframes(321) == b"\x00\x01" * 320
    output = capsys.readouterr().out
    assert "stream_sample_rate=16000.0 Hz vosk_sample_rate=16000 Hz" in output
    assert output.count("diagnostic_dropped_samples=0") == 2


def test_capture_preserves_input_and_exact_vosk_bytes(tmp_path):
    capture = StopWavCapture(tmp_path / "recording")
    audio = AudioInput(device_index=0, queue_max_frames=1)
    recognizer = Mock()
    recognizer.AcceptWaveform.return_value = False
    recognizer.PartialResult.return_value = '{"partial": ""}'
    detector = StopDetector("/unused", recognizer=recognizer)
    pipeline = StopAudioPipeline(detector)
    audio.pcm_observer = capture.record_mic
    detector.pcm_observer = capture.record_vosk
    first = np.array([[-32768], [256], [-2], [32767]], dtype=np.int16)
    second = np.array([[0], [7]], dtype=np.int16)
    first_bytes = b"\x00\x80\x00\x01\xfe\xff\xff\x7f"
    second_bytes = b"\x00\x00\x07\x00"

    try:
        audio._callback(first, len(first), None, sd.CallbackFlags())
        first[:] = 0  # PortAudio can reuse its input buffer after the callback.
        audio._callback(second, len(second), None, sd.CallbackFlags())
        assert audio.queue_overflow_count == 1
        frame, index = audio.read_frame_with_index()
        pipeline.process_frame(frame, "IDLE", index)
    finally:
        capture.close()

    recognizer.AcceptWaveform.assert_called_once_with(first_bytes)
    for name, expected in (("mic", first_bytes + second_bytes), ("vosk", first_bytes)):
        with wave.open(str(capture.paths[name]), "rb") as reader:
            assert (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) == (
                16_000, 1, 2
            )
            assert reader.readframes(100) == expected
    assert capture.dropped_samples == {"mic": 0, "vosk": 0}
    assert "samples=4 rms_pcm=23170.48 peak_pcm=32768 clipping=50.0000%" in wav_summary(
        capture.paths["vosk"]
    )


def test_slow_wav_writer_drops_diagnostic_samples(tmp_path, monkeypatch):
    writing = threading.Event()
    resume = threading.Event()
    original_write = wave.Wave_write.writeframesraw

    def slow_write(writer, pcm):
        writing.set()
        assert resume.wait(timeout=5)
        original_write(writer, pcm)

    monkeypatch.setattr(wave.Wave_write, "writeframesraw", slow_write)
    capture = StopWavCapture(tmp_path / "recording")
    try:
        capture.record_vosk(b"\x00\x00")
        assert writing.wait(timeout=5)
        for _ in range(501):
            capture.record_vosk(b"\x00\x00")
        assert capture.dropped_samples == {"mic": 0, "vosk": 1}
        assert capture._queue.full()
    finally:
        resume.set()
        capture.close()

    assert "samples=501 " in wav_summary(capture.paths["vosk"])
    assert "samples=0 " in wav_summary(capture.paths["mic"])


def test_capture_refuses_to_overwrite(tmp_path):
    with pytest.raises(FileExistsError):
        StopWavCapture(tmp_path)


def test_independent_replay_reports_all_result_types(tmp_path, capsys):
    path = tmp_path / "input.wav"
    blocks = [b"\x00\x00" * 320, b"\x01\x00" * 320, b"\x02\x00"]
    with wave.open(str(path), "wb") as writer:
        writer.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        writer.writeframes(b"".join(blocks))
    recognizer = Mock()
    recognizer.AcceptWaveform.side_effect = [False, True, False]
    recognizer.PartialResult.return_value = '{"partial": "정지"}'
    recognizer.Result.return_value = '{"text": "정지"}'
    recognizer.FinalResult.return_value = '{"text": "멈춰"}'

    recognize_wav(path, recognizer)

    assert [call.args[0] for call in recognizer.AcceptWaveform.call_args_list] == blocks
    output = capsys.readouterr().out
    assert "[PartialResult] sample=320" in output
    assert "[Result] sample=640 {'text': '정지'}" in output
    assert "[FinalResult] sample=641 {'text': '멈춰'}" in output
    assert "results=1 processing_seconds=" in output


def test_replay_rejects_wrong_sample_rate(tmp_path):
    path = tmp_path / "input.wav"
    with wave.open(str(path), "wb") as writer:
        writer.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        writer.writeframes(b"\x00\x00")
    recognizer = Mock()

    with pytest.raises(ValueError, match="16000 Hz"):
        recognize_wav(path, recognizer)
    recognizer.AcceptWaveform.assert_not_called()


@pytest.mark.parametrize("text", ["무관한 문장", ""])
def test_stop_debug_logs_result_even_if_same_as_partial(text, capsys):
    recognizer = Mock()
    recognizer.AcceptWaveform.side_effect = [False, True]
    recognizer.PartialResult.return_value = f'{{"partial": "{text}"}}'
    recognizer.Result.return_value = f'{{"text": "{text}"}}'
    detector = StopDetector("/unused", recognizer=recognizer)
    frame = np.zeros(320, dtype=np.int16)
    partial = detector.process_frame(frame, "IDLE")
    previous_text = _print_stop_update(partial, True, "")
    capsys.readouterr()

    result = detector.process_frame(frame, "IDLE")
    _print_stop_update(result, True, previous_text)

    assert f"[STOP RESULT] text={text!r}" in capsys.readouterr().out
