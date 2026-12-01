"""Local Pulse/PipeWire WebRTC capture experiment. It never executes commands."""
import argparse
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import subprocess
import time
import uuid
import wave

import numpy as np

RATE = 16_000


def pactl(*args):
    return subprocess.check_output(["pactl", *args], text=True, timeout=5).strip()


@contextmanager
def echo_devices(raw, speaker):
    suffix = uuid.uuid4().hex[:12]
    source, sink = f"jarvis_aec_in_{suffix}", f"jarvis_aec_out_{suffix}"
    old_source, old_sink = pactl("get-default-source"), pactl("get-default-sink")
    module = pactl("load-module", "module-echo-cancel", f"source_master={raw}",
                   f"sink_master={speaker}", f"source_name={source}", f"sink_name={sink}",
                   "aec_method=webrtc")
    try:
        yield source, sink
    finally:
        pactl("unload-module", module)
        for direction, temporary, original in (
            ("source", source, old_source), ("sink", sink, old_sink),
        ):
            current = pactl(f"get-default-{direction}")
            if current == temporary:
                pactl(f"set-default-{direction}", original)


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)


def dbfs(pcm):
    if not pcm.size:
        return None
    return 20 * np.log10(max(1e-9, np.sqrt(np.mean(pcm.astype(float) ** 2)) / 32768))


def audio_server_cpu():
    seconds = 0.0
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            name, fields = path.read_text().split("(", 1)[1].rsplit(")", 1)
            if name in {"pipewire", "pipewire-pulse"}:
                columns = fields.split()
                seconds += (int(columns[11]) + int(columns[12])) / os.sysconf("SC_CLK_TCK")
        except (OSError, IndexError, ValueError):
            continue
    return seconds


def preview_voice(wav):
    """A VAD candidate is not a speaker identity or a verified reply."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from whisper_stop_test import CONFIG, Segmenter
    import yaml

    cfg = yaml.safe_load(CONFIG.read_text())
    with wave.open(str(wav)) as source:
        pcm = np.frombuffer(source.readframes(source.getnframes()), "<i2")
    segmenter = Segmenter(cfg, 300)
    candidates = []
    for start in range(0, pcm.size, 320):
        result = segmenter.feed(pcm[start:start + 320], start)
        if result is not None and result.vad_valid:
            candidates.append({
                "first_pcm_sample": result.feed_start, "voice_start": result.speech_start,
                "voice_end": result.speech_end, "confirmed_user": False,
            })
    return candidates


LIVE_CUES = {
    "user-only": "말하세요: 자비스, 2번 그릇을 오른쪽으로 옮겨 줘",
    "double-talk": "안내가 들리면 말하세요: 자비스, 2번 그릇을 오른쪽으로 옮겨 줘",
    "stop": "안내가 들리면 말하세요: 정지 정지 정지",
}


def run(output, asset, raw, source, sink, *, user_wav=None, speaker=None,
        barge_preview=False, live_case=None):
    output.mkdir(mode=0o700)
    streams = {"raw": raw, "aec": source, "reference": f"{sink}.monitor"}
    metadata = {}
    cpu_start = audio_server_cpu()
    with ExitStack() as stack:
        for name, device in streams.items():
            handle = stack.enter_context((output / f"{name}.pcm").open("xb"))
            started_at = time.monotonic()
            process = subprocess.Popen(
                ["parec", "--raw", f"--device={device}", "--format=s16le",
                 f"--rate={RATE}", "--channels=1", "--latency-msec=40"], stdout=handle,
            )
            stack.callback(stop, process)
            metadata[name] = dict(device=device, spawn_monotonic=started_at)
        if live_case:
            print("녹음 중입니다. 아래 발화 신호를 기다리세요.", flush=True)
            time.sleep(2)
            metadata["live_case"] = live_case
            metadata["speech_cue_monotonic"] = time.monotonic()
            print(LIVE_CUES[live_case], flush=True)
        else:
            time.sleep(1)
        if live_case == "user-only":
            time.sleep(6)
            playback = finished = None
        else:
            playback, finished = play_reference(stack, asset, sink, user_wav, speaker, metadata)
        time.sleep(2 if live_case else .75)

    for name in streams:
        pcm = np.fromfile(output / f"{name}.pcm", dtype="<i2")
        with wave.open(str(output / f"{name}.wav"), "wb") as wav:
            wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            wav.writeframes(pcm.tobytes())
        metadata[name].update(samples=int(pcm.size), rms_dbfs=dbfs(pcm))
        if not pcm.size and (name != "reference" or live_case != "user-only"):
            raise RuntimeError(f"{name} capture is empty")
    metadata.update(audio_server_cpu_seconds=audio_server_cpu() - cpu_start,
                    playback_spawn=playback, playback_exit=finished,
                    timing="process markers; capture streams have independent clocks")
    if barge_preview:
        metadata["barge_candidates"] = preview_voice(output / "aec.wav")
    (output / "capture.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata))


def play_reference(stack, asset, sink, user_wav, speaker, metadata):
    started = time.monotonic()
    cue = subprocess.Popen(["paplay", f"--device={sink}", str(asset)])
    stack.callback(stop, cue)
    if user_wav is not None:
        time.sleep(1.5)
        metadata["simulated_user_spawn"] = time.monotonic()
        speech = subprocess.Popen(["paplay", f"--device={speaker}", str(user_wav)])
        stack.callback(stop, speech)
        if speech.wait(timeout=15):
            raise RuntimeError("simulated speech playback failed")
    if cue.wait(timeout=15):
        raise RuntimeError("reference playback failed")
    return started, time.monotonic()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("asset", type=Path)
    parser.add_argument("--raw-source")
    parser.add_argument("--speaker")
    parser.add_argument("--user-wav", type=Path, help="play saved speech on the physical sink, outside the AEC reference")
    parser.add_argument("--live-case", choices=LIVE_CUES)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--temporary-webrtc", action="store_true")
    modes.add_argument("--aec-source", help="existing AEC source; also specify its playback sink")
    parser.add_argument("--aec-sink")
    parser.add_argument("--barge-preview", action="store_true", help="inspect candidates without authorizing replies")
    args = parser.parse_args()
    if args.live_case and args.user_wav:
        parser.error("--live-case and --user-wav are mutually exclusive")
    raw = args.raw_source or pactl("get-default-source")
    speaker = args.speaker or pactl("get-default-sink")
    if args.aec_source:
        if not args.aec_sink or args.aec_source == raw:
            parser.error("provide the corresponding AEC sink and a distinct raw source")
        if args.user_wav and speaker == args.aec_sink:
            parser.error("simulated speech must bypass the AEC reference sink")
        run(args.output, args.asset, raw, args.aec_source, args.aec_sink,
            user_wav=args.user_wav, speaker=speaker, barge_preview=args.barge_preview, live_case=args.live_case)
    else:
        with echo_devices(raw, speaker) as (source, sink):
            run(args.output, args.asset, raw, source, sink, user_wav=args.user_wav, speaker=speaker, barge_preview=args.barge_preview, live_case=args.live_case)


if __name__ == "__main__":
    main()
