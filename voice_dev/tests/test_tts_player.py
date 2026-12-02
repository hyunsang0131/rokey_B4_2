import threading
import time
import wave
from types import SimpleNamespace

import pytest

from voice_core import tts_player
from voice_core.tts_player import PlaybackPriority, TTSPlayer


def wait_for(predicate, timeout=2):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if result := predicate():
            return result
        time.sleep(0.002)
    pytest.fail("Timed out waiting for playback worker")


@pytest.fixture
def audio(monkeypatch):
    class FakeAudio:
        class CallbackAbort(Exception):
            pass

        class CallbackStop(Exception):
            pass

        def __init__(self):
            self.streams = []
            self.opens = []
            self.error = None
            self.open_gate = None
            self.open_entered = threading.Event()

        def RawOutputStream(self, **kwargs):
            self.opens.append(kwargs)
            self.open_entered.set()
            if self.open_gate is not None and not self.open_gate.wait(2):
                raise RuntimeError("mock device open timed out")
            if self.error:
                raise RuntimeError(self.error)

            assert all(stream.closed for stream in self.streams)
            stream = FakeStream(self, kwargs)
            self.streams.append(stream)
            return stream

    class FakeStream:
        def __init__(self, audio, settings):
            self.audio = audio
            self.settings = settings
            self.active = False
            self.aborted = False
            self.closed = False

        def start(self):
            self.active = True

        def render(self, *, frames=512, signal_finished=True, underflow=False):
            data = bytearray(frames * 2)
            try:
                self.settings["callback"](data, frames, None, SimpleNamespace(output_underflow=underflow))
            except self.audio.CallbackStop:
                if signal_finished:
                    self.settings["finished_callback"]()
                    self.active = False
            return bytes(data)

        def abort(self):
            self.aborted = True
            self.active = False

        def close(self):
            self.closed = True
            self.active = False

    backend = FakeAudio()
    monkeypatch.setattr(tts_player, "_audio_backend", lambda: backend)
    return backend


@pytest.fixture
def player_factory(tmp_path, audio):
    for name in ("wake", "accepted", "bring_cup", "pour_water", "stop", "stop_pour"):
        with wave.open(str(tmp_path / f"{name}.wav"), "wb") as file:
            file.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            file.writeframes(b"\x01\x00" * 32)
    players = []

    def create(**kwargs):
        player = TTSPlayer(tmp_path, **kwargs)
        players.append(player)
        return player

    yield create
    for player in players:
        player.shutdown()


def has_event(player, kind, name):
    return next((event for event in player.events()
                 if event.kind == kind and event.request.name == name), None)


def test_playback_and_device_format(player_factory, audio):
    player = player_factory(device="test speakers")
    assert player.play("wake")
    wait_for(player.is_playing)
    assert len(audio.opens) == 1
    assert {key: audio.opens[0][key] for key in ("device", "channels", "dtype", "samplerate")} == {
        "device": "test speakers", "channels": 1, "dtype": "int16", "samplerate": 24000,
    }
    assert audio.streams[0].render() == b"\x01\x00" * 32 + bytes(960)
    wait_for(lambda: has_event(player, "finished", "wake"))
    assert not player.is_playing()
    assert audio.streams[0].closed


def test_playback_gain_reduces_output_pcm(player_factory, audio, tmp_path):
    with wave.open(str(tmp_path / "quiet.wav"), "wb") as file:
        file.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        file.writeframes((1000).to_bytes(2, "little", signed=True) * 32)
    player = player_factory(gain_db=-12)
    assert player.play("quiet")
    wait_for(player.is_playing)
    assert audio.streams[0].render() == (251).to_bytes(2, "little", signed=True) * 32 + bytes(960)
    wait_for(lambda: has_event(player, "finished", "quiet"))


@pytest.mark.parametrize("name, data", [("missing", None), ("broken", b"invalid WAV")])
def test_invalid_assets_do_not_open_device(player_factory, tmp_path, audio, name, data):
    if data is not None:
        (tmp_path / f"{name}.wav").write_bytes(data)
    player = player_factory()
    assert player.play(name)
    wait_for(lambda: has_event(player, "failed", name))
    assert not audio.opens
    assert player.play("wake")
    wait_for(player.is_playing)


def test_play_does_not_wait_for_device(player_factory, audio):
    player = player_factory()
    audio.open_gate = threading.Event()
    try:
        assert player.play("wake")
        assert audio.open_entered.wait(1)
        assert not player.is_playing()
        assert player.play("accepted")
        assert player.status().pending == 1
    finally:
        audio.open_gate.set()


def test_capacity_and_clear_preserve_active_request(player_factory):
    player = player_factory(queue_size=1)
    assert player.play("wake")
    wait_for(player.is_playing)
    assert player.play("accepted")
    assert not player.play("pour_water")
    assert player.clear_queue() == 1
    assert player.status().pending == 0
    assert player.is_playing()
    assert has_event(player, "discarded", "accepted")


def test_streams_do_not_overlap_and_priority_reorders(player_factory, audio):
    player = player_factory(queue_size=2)
    assert player.play("wake")
    wait_for(player.is_playing)
    assert player.play("accepted")
    assert player.play("bring_cup")
    assert player.play("pour_water", PlaybackPriority.STOP)
    assert len(audio.streams) == 1
    audio.streams[0].render()
    wait_for(lambda: has_event(player, "started", "pour_water"))
    assert audio.streams[0].closed
    assert not has_event(player, "started", "accepted")
    audio.streams[1].render()
    wait_for(lambda: has_event(player, "started", "accepted"))


def test_duplicates_are_rejected_only_while_current_or_queued(player_factory, audio):
    player = player_factory()
    assert player.play("wake")
    wait_for(player.is_playing)
    assert not player.play("wake")
    assert player.play("accepted")
    assert not player.play("accepted")
    audio.streams[0].render()
    wait_for(lambda: has_event(player, "finished", "wake"))
    assert player.play("wake")


def test_interrupt_aborts_and_closes_active_stream(player_factory, audio):
    player = player_factory()
    assert player.play("wake")
    wait_for(player.is_playing)
    assert player.interrupt()
    wait_for(lambda: has_event(player, "cancelled", "wake"))
    assert audio.streams[0].aborted and audio.streams[0].closed
    assert not player.interrupt()


def test_stop_needs_confirmation_and_invalidates_older_generation(player_factory):
    player = player_factory()
    assert not player.play("stop", PlaybackPriority.STOP)
    assert not player.confirm_stop("stop", 0)
    assert player.play("wake")
    wait_for(player.is_playing)
    assert player.play("accepted")
    assert player.begin_stop(1)
    assert not player.begin_stop(1)
    assert not player.play("wake", generation_id=0)
    assert not player.play("wake", generation_id=1)
    assert not player.confirm_stop("stop", 0)
    assert has_event(player, "discarded", "accepted")
    wait_for(lambda: has_event(player, "cancelled", "wake"))
    assert not has_event(player, "started", "stop")
    assert player.confirm_stop("stop", 1)
    assert not player.confirm_stop("stop", 1)
    assert player.play("pour_water", generation_id=1)
    stop_event = wait_for(lambda: has_event(player, "started", "stop"))
    assert stop_event.request.priority == PlaybackPriority.STOP
    assert not has_event(player, "started", "pour_water")


def test_device_failure_is_reported_and_worker_recovers(player_factory, audio):
    player = player_factory(device=9)
    audio.error = "unsupported sample rate"
    assert player.play("wake")
    event = wait_for(lambda: has_event(player, "failed", "wake"))
    assert "unsupported sample rate" in event.detail
    audio.error = None
    assert player.play("accepted")
    wait_for(player.is_playing)


def test_shutdown_releases_output_and_discards_queue(player_factory, audio):
    player = player_factory()
    assert player.play("wake")
    wait_for(player.is_playing)
    assert player.play("accepted")
    player.shutdown()
    player.shutdown()
    assert player.status().closed
    assert player.status().pending == 0
    assert not player.is_playing()
    assert has_event(player, "cancelled", "wake")
    assert has_event(player, "discarded", "accepted")
    assert audio.streams[0].aborted and audio.streams[0].closed
    assert not player._worker.is_alive()
    assert not player.play("wake")


@pytest.mark.parametrize(("frames", "message"), [
    (8, "callback stalled (8/32 frames)"),
    (32, "did not signal completion"),
    (16, "exceeded playback deadline"),
])
def test_active_stream_stalls_are_bounded_and_next_cue_can_play(
    player_factory, audio, monkeypatch, frames, message,
):
    monkeypatch.setattr(tts_player, "_CALLBACK_GRACE_SECONDS", .1)
    clock = SimpleNamespace(now=0.0)
    player = player_factory(clock=lambda: clock.now)
    assert player.play("wake")
    wait_for(player.is_playing)
    stream = audio.streams[0]
    clock.now = .05
    stream.render(frames=frames, signal_finished=False)
    assert player.play("accepted")
    # Both deadlines may be due when the worker wakes. A recent callback
    # distinguishes total playback overrun from a stalled callback.
    clock.now = .12 if frames == 16 else .16
    failed = wait_for(lambda: has_event(player, "failed", "wake"))
    assert message in failed.detail
    assert stream.aborted and stream.closed
    assert not has_event(player, "finished", "wake")
    diagnostic = has_event(player, "timing", "wake")
    assert f"frames_sent={frames}/32" in diagnostic.detail
    assert "abort_ms=" in diagnostic.detail and "close_ms=" in diagnostic.detail
    wait_for(lambda: has_event(player, "started", "accepted"))
    audio.streams[1].render()
    wait_for(lambda: has_event(player, "finished", "accepted"))


def test_shortens_only_digital_silence_of_fixed_reply_cues():
    pcm = b"\x02\x00" * 32 + b"\x00\x00" * 5000
    assert tts_player.reply_pcm_frames("wake", pcm, 24000) == 2432
    assert tts_player.reply_pcm_frames("release", pcm, 24000) == 2432
    assert tts_player.reply_pcm_frames("stopped", pcm, 24000) == 2432
    assert tts_player.reply_pcm_frames("stop", pcm, 24000) == 5032
    assert tts_player.reply_pcm_frames("wake", bytes(6000), 24000) == 3000


def test_full_frame_underflow_is_reported_as_output_failure(player_factory, audio):
    player = player_factory()
    assert player.play("wake")
    wait_for(player.is_playing)
    audio.streams[0].render(underflow=True)
    assert "underflow reported after all frames" in wait_for(
        lambda: has_event(player, "failed", "wake")
    ).detail
    assert "frames_sent=32/32" in has_event(player, "timing", "wake").detail
    assert not has_event(player, "finished", "wake")


def test_capture_reference_and_first_buffer(tmp_path, player_factory, audio):
    player = player_factory()
    player.reference_dir = tmp_path / "references"
    player.reference_dir.mkdir()
    assert player.play("wake", request_id="cue")
    wait_for(player.is_playing)
    audio.streams[0].render()
    wait_for(lambda: has_event(player, "finished", "wake"))
    timing = has_event(player, "timing", "wake").detail
    assert "first_callback_monotonic_ms=" in timing
    assert "first_voice_estimate_monotonic_ms=" in timing
    with wave.open(str(player.reference_dir / "cue.wav")) as f:
        assert f.readframes(32) == b"\x01\x00" * 32


@pytest.mark.parametrize("priority", [PlaybackPriority.NORMAL, PlaybackPriority.STOP])
@pytest.mark.parametrize("frames_sent", [0, 192])
def test_stalled_silent_start_reopens_only_normal_output(
    player_factory, audio, monkeypatch, tmp_path, priority, frames_sent,
):
    monkeypatch.setattr(tts_player, "_CALLBACK_GRACE_SECONDS", .1)
    clock = SimpleNamespace(now=0.0)
    player = player_factory(clock=lambda: clock.now)
    with wave.open(str(tmp_path / "accepted.wav"), "wb") as file:
        file.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        file.writeframes(bytes(384) + b"\x01\x00" * 32)
    assert player.play("accepted", priority=priority)
    wait_for(player.is_playing)
    first = audio.streams[0]
    clock.now = .02
    if frames_sent:
        assert first.render(frames=frames_sent) == bytes(frames_sent * 2)
    clock.now = .15
    if priority is PlaybackPriority.STOP:
        wait_for(lambda: has_event(player, "failed", "accepted"))
        assert len(audio.streams) == 1
    else:
        wait_for(lambda: len(audio.streams) == 2 and audio.streams[1].active)
        assert first.aborted and first.closed
        assert audio.streams[1].render(frames=224)[384:] == b"\x01\x00" * 32
        wait_for(lambda: has_event(player, "finished", "accepted"))
        assert has_event(player, "retrying", "accepted")
        assert not has_event(player, "failed", "accepted")
