import pytest

from tools import aec_probe


def test_temporary_aec_unloads_on_interrupted_probe(monkeypatch):
    commands = []

    def fake(*args):
        commands.append(args)
        if args[0] == "load-module":
            return "12"
        if args[0].startswith("get-default-"):
            return "previous"
        return ""

    monkeypatch.setattr(aec_probe, "pactl", fake)
    with pytest.raises(KeyboardInterrupt):
        with aec_probe.echo_devices("raw", "speaker") as (source, sink):
            assert source.startswith("jarvis_aec_in_")
            assert sink.startswith("jarvis_aec_out_")
            raise KeyboardInterrupt
    assert ("unload-module", "12") in commands
    assert not any(command[0].startswith("set-default-") for command in commands)


def test_user_only_records_mic_pair_without_playback(tmp_path, monkeypatch):
    children = []

    class Recorder:
        def poll(self):
            return 0

    def record(args, *, stdout):
        assert args[0] == "parec"
        children.append(args)
        if not any(".monitor" in arg for arg in args):
            stdout.write(b"\x00\x00" * 320)
        return Recorder()

    monkeypatch.setattr(aec_probe.subprocess, "Popen", record)
    monkeypatch.setattr(aec_probe.time, "sleep", lambda _: None)
    take = tmp_path / "user-only"
    aec_probe.run(take, None, "raw", "filtered", "sink", live_case="user-only")
    assert len(children) == 3
    assert (take / "raw.wav").is_file() and (take / "aec.wav").is_file()
    assert '"playback_spawn": null' in (take / "capture.json").read_text()
