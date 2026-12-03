import numpy as np
import pytest
import sounddevice as sd

from voice_core.audio_input import AudioDeviceError, AudioInput, find_input_device


def test_finds_c270_and_checks_16khz_format(monkeypatch):
    devices = [
        {"name": "Laptop microphone", "max_input_channels": 2},
        {"name": "C270 HD WEBCAM: USB Audio", "max_input_channels": 1},
    ]
    checked = {}
    monkeypatch.setattr(sd, "query_devices", lambda: devices)
    monkeypatch.setattr(sd, "check_input_settings", lambda **kwargs: checked.update(kwargs))

    assert find_input_device() == (1, "C270 HD WEBCAM: USB Audio")
    assert checked == {
        "device": 1,
        "channels": 1,
        "dtype": "int16",
        "samplerate": 16_000,
    }


def test_does_not_fall_back_to_another_microphone(monkeypatch):
    monkeypatch.setattr(
        sd,
        "query_devices",
        lambda: [{"name": "Laptop microphone", "max_input_channels": 2}],
    )

    with pytest.raises(AudioDeviceError, match="자동 대체하지 않습니다"):
        find_input_device()


def test_queue_overflow_is_recorded_and_frame_is_copied():
    audio = AudioInput(device_index=0, queue_max_frames=1)
    incoming = np.zeros((320, 1), dtype=np.int16)

    audio._callback(incoming, 320, None, sd.CallbackFlags())
    incoming[0, 0] = 123
    audio._callback(incoming, 320, None, sd.CallbackFlags())

    assert audio.overflowed.is_set()
    assert audio.queue_overflow_count == 1
    assert audio.input_overflow_count == 0
    assert audio.read_frame(timeout=0)[0, 0] == 0


def test_frames_keep_absolute_sample_indices_across_paused_or_dropped_audio():
    audio = AudioInput(device_index=0, queue_max_frames=2)
    first = np.full((320, 1), 1, dtype=np.int16)
    discarded = np.full((320, 1), 2, dtype=np.int16)
    last = np.full((320, 1), 3, dtype=np.int16)

    audio._callback(first, 320, None, sd.CallbackFlags())
    audio.pause_delivery()
    audio._callback(discarded, 320, None, sd.CallbackFlags())
    audio.resume_delivery()
    audio._callback(last, 320, None, sd.CallbackFlags())

    last_frame, last_index = audio.read_frame_with_index(timeout=0)

    assert last_index == 640
    assert last_frame[0, 0] == 3


def test_paused_delivery_does_not_accumulate_stt_time_audio():
    audio = AudioInput(device_index=0, queue_max_frames=1)
    audio.pause_delivery()

    audio._callback(
        np.zeros((320, 1), dtype=np.int16),
        320,
        None,
        sd.CallbackFlags(),
    )

    assert audio.frames.empty()


def test_discard_queued_frames_returns_next_absolute_sample_index():
    audio = AudioInput(device_index=0, queue_max_frames=2)
    frame = np.ones((320, 1), dtype=np.int16)

    audio._callback(frame, 320, None, sd.CallbackFlags())
    audio._callback(frame, 320, None, sd.CallbackFlags())

    next_sample = audio.discard_queued_frames()
    audio._callback(frame, 320, None, sd.CallbackFlags())
    queued_frame, sample_index = audio.read_frame_with_index(timeout=0)

    assert next_sample == 640
    assert sample_index == next_sample
    assert queued_frame.shape == (320, 1)


def test_recover_overflow_discards_old_queue_and_keeps_next_absolute_frame():
    audio = AudioInput(device_index=0, queue_max_frames=1)
    frame = np.ones((320, 1), dtype=np.int16)
    for _ in range(2):
        audio._callback(frame, 320, None, sd.CallbackFlags())
    assert audio.overflowed.is_set()
    assert audio.recover_overflow() == 640
    assert audio.frames.empty() and not audio.overflowed.is_set()
    audio._callback(frame, 320, None, sd.CallbackFlags())
    assert audio.read_frame_with_index(0)[1] == 640


def test_input_latency_override_is_passed_to_portaudio(monkeypatch):
    from unittest.mock import Mock

    opener = Mock()
    opener.return_value.latency = 0.08
    monkeypatch.setattr(sd, "InputStream", opener)
    audio = AudioInput(device_index=0, input_latency_seconds=0.08)
    audio.start()
    assert opener.call_args.kwargs["latency"] == 0.08
    assert opener.call_args.kwargs["blocksize"] == 320
    assert audio.stream_latency == 0.08
