"""Capture speaker/C270 trials and compare English STOP policies offline.

Diagnostics never publish STOP or change an operating or latch state.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml
from vosk import Model

from kws_wav_test import CONFIG_PATH, FRAME_SAMPLES, MODEL_PATH, read_trials
from voice_core.stop_audio import StopAudioPipeline
from voice_core.stop_detector import StopDetector, StopEventType
from voice_core.tts_player import ASSET_DIR, STOP_NAMES
from voice_core.vad import SileroVAD
from voice_core.wav_diagnostics import SAMPLE_RATE, validate_wav
from whisper_stop_test import IndexedWav

POLICIES = ("stable", "result", "vad_final", "agreement")
STABLE_SAMPLES = SAMPLE_RATE * 200 // 1000


def emit(kind, **fields):
    print(json.dumps({"kind": kind, **fields}, ensure_ascii=False), flush=True)


class CompletedPolicies:
    """Score alternate policies on the same decoder trace, independently of baseline latch."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.partial = None
        self.partial_start = None
        self.partial_end = None

    def consume(self, result_type, phrase, sample, vad_end):
        if result_type == "partial":
            if phrase != self.partial:
                self.partial = phrase
                self.partial_start = sample if phrase else None
            self.partial_end = sample if phrase else None
            return ()

        policies = []
        if phrase and (result_type == "result" or (result_type == "final" and vad_end)):
            policies.append("result" if result_type == "result" else "vad_final")
            if (phrase == self.partial and self.partial_start is not None
                    and self.partial_end - self.partial_start >= STABLE_SAMPLES):
                policies.append("agreement")
        self.reset()
        return tuple(policies)


class TraceDetector(StopDetector):
    def __init__(self, model, report):
        self.policies = CompletedPolicies()
        self.events = {policy: [] for policy in POLICIES}
        self.report = report
        super().__init__(MODEL_PATH, model=model, model_language="en",
                         detection_mode="stable", stability_ms=200, repeat_count=1)
        if self.grammar_status != "active with [unk]":
            raise ValueError(f"English STOP restricted grammar unavailable: {self.grammar_status}")

    def reset(self, sample_cursor=None):
        super().reset(sample_cursor=sample_cursor)
        self.policies.reset()

    def _process_result(self, result_json, result_type, operation_context, sample_index, now,
                        frame_processing_seconds, *, vad_end=False):
        update = super()._process_result(
            result_json, result_type, operation_context, sample_index, now,
            frame_processing_seconds, vad_end=vad_end,
        )
        match = self._match(update.normalized_text)
        phrase = update.normalized_text if match and match.event_type == StopEventType.STOP else None
        observed = int(now * SAMPLE_RATE)
        policies = list(self.policies.consume(result_type, phrase, observed, vad_end))
        if update.event is not None and update.event.event_type == StopEventType.STOP:
            policies.insert(0, "stable")
        for policy in policies:
            self.events[policy].append(observed)
        self.report(
            "recognition", result_type=result_type, sample=observed, decoder_sample=sample_index,
            payload=json.loads(result_json), normalized=update.normalized_text, exact_stop=phrase,
            candidate_started=update.candidate_started, held_ms=update.candidate_duration_ms,
            candidate_cancel_reason=update.candidate_cancel_reason, reason=update.reason,
            vad_end=vad_end, events=policies,
        )
        return update


def signal_level(frame):
    pcm = frame.astype(np.float64)
    return dict(rms_pcm=round(float(np.sqrt(np.mean(pcm ** 2))), 2),
                peak_pcm=int(np.max(np.abs(pcm))))


def replay(pcm, model, config, vad_session, *, vad_enabled, report):
    settings = config["vad"]
    vad = SileroVAD(
        settings["model_path"], threshold=settings["threshold"],
        silence_duration_ms=settings["silence_duration_ms"], minimum_speech_ms=settings["minimum_speech_ms"],
        padding_ms=settings["padding_ms"], maximum_speech_seconds=settings["maximum_command_seconds"],
        session=vad_session,
    ) if vad_enabled else None
    detector = TraceDetector(model, report)
    pipeline = StopAudioPipeline(detector, vad, config["stop"]["pre_roll_ms"])
    sample = 0
    for start in range(0, pcm.size, FRAME_SAMPLES):
        frame = pcm[start:start + FRAME_SAMPLES]
        sample = start + frame.size
        report("input_frame", start_sample=start, sample=sample, **signal_level(frame))
        result = pipeline.process_frame(frame, "IDLE", start, now=Fraction(sample, SAMPLE_RATE))
        if result.speech_started_sample is not None:
            report("vad_start", sample=sample, speech_sample=result.speech_started_sample,
                   feed_start=result.pre_roll_start_sample)
        if result.speech_ended_sample is not None:
            report("vad_end", sample=sample, speech_sample=result.speech_ended_sample)
    # This flush is diagnostic only. It cannot represent a normal VAD end.
    detector.finalize("IDLE", now=Fraction(sample, SAMPLE_RATE))
    return detector.events


def read_pcm(path):
    with wave.open(str(path), "rb") as wav:
        validate_wav(wav)
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), "<i2")
        if not pcm.size or pcm.size != wav.getnframes():
            raise ValueError(f"Empty or truncated input WAV: {path}")
        return pcm


def resample_asset(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (
            24_000, 1, 2, "NONE"
        ) or not wav.getnframes() or len(wav.readframes(wav.getnframes())) != wav.getnframes() * 2:
            raise ValueError(f"Expected complete 24 kHz mono PCM16 TTS WAV: {path}")
    data = subprocess.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "s16le",
         "-ac", "1", "-ar", str(SAMPLE_RATE), "pipe:1"], timeout=15,
    )
    return np.frombuffer(data, "<i2")


def playback_context(sample, playbacks):
    return [p["asset"] for p in playbacks
            if p["start_sample_estimate"] <= sample < p["end_sample_estimate"]]


def read_capture(path):
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    summary = next((r for r in records if r["kind"] == "capture_summary"), None)
    if summary is None:
        raise ValueError("Capture metadata has no final capture summary")
    starts = {}
    intervals = []
    for row in records:
        if row["kind"] != "playback":
            continue
        if row["event"] == "started":
            starts[row["request_id"]] = row
        elif row["request_id"] in starts:
            start = starts.pop(row["request_id"])
            intervals.append(dict(asset=row["asset"], start_sample_estimate=start["sample_estimate"],
                                  end_sample_estimate=row["sample_estimate"]))
    return intervals, summary


def scores(events, trials, speech_bounds=None):
    """Latency starts at annotated speech onset, not the decoder's first partial."""
    rows = {}
    negative_seconds = sum(float(t.end-t.start) for t in trials if t.label == "negative")
    for name, samples in events.items():
        positives = misses = false_events = duplicate = premature = 0
        from_window_ms, onset_ms, end_ms = [], [], []
        covered = set()
        for trial in trials:
            found = [i for i, s in enumerate(samples) if trial.start <= Fraction(s, SAMPLE_RATE) < trial.end]
            covered.update(found)
            if trial.label != "stop":
                false_events += len(found)
                continue
            bounds = (speech_bounds or {}).get(trial.start)
            if bounds is not None:
                in_speech_or_later = [
                    i for i in found if Fraction(samples[i], SAMPLE_RATE) >= bounds[0]
                ]
                premature += len(found) - len(in_speech_or_later)
                found = in_speech_or_later
            positives += 1
            misses += not found
            duplicate += max(0, len(found) - 1)
            if found:
                first = Fraction(samples[found[0]], SAMPLE_RATE)
                from_window_ms.append(round(float(first - trial.start) * 1000, 2))
                if bounds is not None:
                    onset_ms.append(round(float(first - bounds[0]) * 1000, 2))
                    end_ms.append(round(float(first - bounds[1]) * 1000, 2))
        rows[name] = dict(positives=positives, misses=misses, false_events=false_events,
                          duplicate_events=duplicate, premature_events=premature,
                          unlabelled_events=len(samples)-len(covered),
                          detection_rate=(positives-misses)/positives if positives else None,
                          false_events_per_negative_hour=(
                              3600 * false_events / negative_seconds if negative_seconds else None
                          ),
                          window_start_latency_ms=from_window_ms,
                          onset_latency_ms=onset_ms, speech_end_latency_ms=end_ms,
                          onset_median_ms=statistics.median(onset_ms) if onset_ms else None,
                          speech_end_median_ms=statistics.median(end_ms) if end_ms else None,
                          onset_p95_ms=float(np.quantile(onset_ms, .95)) if onset_ms else None,
                          speech_end_p95_ms=float(np.quantile(end_ms, .95)) if end_ms else None)
    return rows


def read_speech_bounds(path, trials):
    import csv

    positive = {t.start: t.end for t in trials if t.label == "stop"}
    with path.open(newline="", encoding="utf-8") as stream:
        bounds = {}
        for row in csv.DictReader(stream):
            window = Fraction(row["start_s"])
            start = Fraction(row["speech_start_s"])
            end = Fraction(row["speech_end_s"])
            if window not in positive or not window <= start < end <= positive[window] or window in bounds:
                raise ValueError("Speech boundaries must reference a positive trial and fit its window")
            bounds[window] = (start, end)
    return bounds


def run_replay(args):
    config = yaml.safe_load(CONFIG_PATH.read_text())
    model = Model(str(MODEL_PATH))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    vad = ort.InferenceSession(config["vad"]["model_path"], sess_options=options,
                               providers=["CPUExecutionProvider"]) if args.vad in ("on", "both") else None
    paths = sorted(args.assets.glob("*.wav")) if args.mode == "assets" else [args.wav]
    if not paths:
        raise ValueError("No WAV assets found")
    if args.mode == "replay" and args.speech_bounds and not args.labels:
        raise ValueError("--speech-bounds requires --labels")
    for path in paths:
        direct = args.mode == "assets"
        pcm = resample_asset(path) if direct else read_pcm(path)
        # Let an utterance starting near EOF close normally. The added samples
        # are labeled synthetic and must not be used as recorded speech.
        tail = int(args.tail_seconds * SAMPLE_RATE)
        if tail:
            pcm = np.pad(pcm, (0, tail))
        playbacks, capture = read_capture(args.capture_log) if not direct and args.capture_log else ([], {})
        compromised = any(capture.get(key, 0) for key in
                          ("input_overflow", "queue_overflow", "missing_samples",
                           "playback_failures", "incomplete"))
        if capture:
            emit("capture_reference", **{k: v for k, v in capture.items() if k != "kind"})

        def report(kind, **fields):
            if args.trace:
                sample = fields.get("sample", 0)
                emit(kind, file=str(path), vad_enabled=enabled, playback=playback_context(sample, playbacks),
                     **fields)

        for enabled in {"on": (True,), "off": (False,), "both": (True, False)}[args.vad]:
            events = replay(pcm, model, config, vad, vad_enabled=enabled, report=report)
            emit("summary", file=str(path), source="digital_tts" if direct else "recorded_pcm",
                 vad_enabled=enabled, original_samples=int(pcm.size)-tail,
                 synthetic_tail_samples=tail, event_samples=events)
            if not direct and args.labels:
                if compromised:
                    emit("score_skipped", file=str(path), reason="capture loss or playback failure")
                    continue
                trials = read_trials(args.labels, Fraction(pcm.size-tail, SAMPLE_RATE), "stop")
                bounds = read_speech_bounds(args.speech_bounds, trials) if args.speech_bounds else None
                emit("score", file=str(path), vad_enabled=enabled, policies=scores(events, trials, bounds))


def capture(args):
    """Capture only during live trials so recognizer/log timing cannot perturb input."""
    import sounddevice as sd
    from voice_core.audio_input import AudioInput, find_input_device
    from voice_core.tts_player import TTSPlayer

    if args.asset and args.condition in ("A", "D"):
        raise ValueError("Conditions A/D require no playback assets")
    if args.asset:
        names = args.asset
    elif args.condition == "C":
        names = [p.stem for p in sorted(args.assets.glob("*.wav")) if p.stem != "wake"]
        if not names:
            raise ValueError("No non-wake WAVs found for condition C")
    else:
        names = {"B": ["wake"], "E": ["ask_people_or_seats"]}.get(args.condition, [])
    if (args.condition == "B" and names != ["wake"]) or (args.condition == "C" and "wake" in names):
        raise ValueError("B plays only wake; C excludes wake")
    for name in names:
        if Path(name).name != name or not (args.assets / f"{name}.wav").is_file():
            raise ValueError(f"Unknown asset: {name}")
    input_id, input_name = find_input_device(args.device_index, args.input_name, SAMPLE_RATE)
    output = args.tts_device
    if isinstance(output, str) and output.isdecimal():
        output = int(output)
    output_id = None
    output_name = None
    if names:
        output_id = sd.default.device[1] if output is None else output
        try:
            sd.check_output_settings(device=output_id, channels=1, dtype="int16", samplerate=24_000)
            output_name = sd.query_devices(output_id, "output")["name"]
        except sd.PortAudioError as exc:
            raise RuntimeError(f"Output device cannot play 24 kHz PCM16 mono: {exc}") from exc
    args.output_dir.mkdir(mode=0o700)
    capture_log = args.output_dir / "capture.jsonl"
    mic_path = args.output_dir / "mic.wav"
    audio = AudioInput(input_id, frame_samples=FRAME_SAMPLES, queue_max_frames=100)

    with capture_log.open("x", encoding="utf-8") as log, wave.open(str(mic_path), "wb") as wav:
        writer = IndexedWav(wav)
        player = TTSPlayer(args.assets, device=output_id) if names else None
        sequence = failed_plays = 0
        active_play = False
        gaps = []
        input_overflows = []
        last_input_overflow = 0
        capture_complete = False

        def record(kind, **fields):
            log.write(json.dumps({"kind": kind, **fields}, ensure_ascii=False) + "\n")

        def poll():
            nonlocal sequence, failed_plays, active_play
            if not player:
                return
            observed = time.monotonic()
            cursor = audio.input_sample_cursor
            for event in player.events(after=sequence):
                sequence = event.sequence
                if event.kind in {"finished", "failed", "discarded", "cancelled"}:
                    active_play = False
                    failed_plays += event.kind != "finished"
                if event.kind in {"started", "finished", "failed", "discarded", "cancelled"}:
                    estimate = max(0, min(cursor,
                                          cursor - round((observed-event.monotonic_time)*SAMPLE_RATE)))
                    record("playback", event=event.kind, asset=event.request.name,
                           request_id=event.request.request_id, monotonic_time=event.monotonic_time,
                           sample_estimate=estimate, sample_observed=cursor, detail=event.detail)

        def receive_until(deadline, *, until_played=False):
            nonlocal last_input_overflow
            while time.monotonic() < deadline:
                poll()
                if until_played and not active_play:
                    return
                try:
                    frame, start = audio.read_frame_with_index(timeout=0.05)
                except TimeoutError:
                    continue
                if writer.cursor < start:
                    gaps.append((writer.cursor, start))
                current_overflow = audio.input_overflow_count
                if current_overflow != last_input_overflow:
                    input_overflows.append(dict(observed_sample=start, total=current_overflow))
                    last_input_overflow = current_overflow
                writer.write(frame, start)

        try:
            audio.start()
            record("devices", condition=args.condition, capture_rate=audio.stream_sample_rate,
                   input_id=input_id, input_name=input_name, output_id=output_id,
                   output_name=output_name, output_rate=24_000 if player else None)
            receive_until(time.monotonic() + 1.0)
            if player:
                for index, name in enumerate(names):
                    print(f"[{args.condition}] {name}.wav"
                          + (f" — {getattr(args, 'cue', None) or 'speak stop during the audio'}"
                             if args.condition == "E" else ""),
                          file=sys.stderr, flush=True)
                    generation = player.status().generation_id
                    if name in STOP_NAMES:
                        # This is a speaker-only test, with no operating state.
                        active_play = (player.begin_stop(generation + 1)
                                       and player.confirm_stop(name, generation + 1))
                    else:
                        active_play = player.play(
                            name, generation_id=generation, request_id=f"capture-{index}",
                        )
                    if not active_play:
                        poll()
                        raise RuntimeError(f"Playback was not queued: {name}")
                    receive_until(time.monotonic() + 12, until_played=True)
                    if active_play:
                        failed_plays += 1
                        player.interrupt()
                        raise TimeoutError(f"Playback did not complete: {name}")
                    receive_until(time.monotonic() + args.gap_seconds)
            else:
                print(f"[{args.condition}] " + (getattr(args, "cue", None) or ("Say stop now" if args.condition == "D" else "Stay silent")),
                      file=sys.stderr, flush=True)
                record("trial_marker", sample=audio.input_sample_cursor, condition=args.condition)
                receive_until(time.monotonic() + args.seconds)
            capture_complete = True
        finally:
            try:
                if player:
                    player.shutdown()
                    poll()
            finally:
                audio.close()
                while not audio.frames.empty():
                    frame, start = audio.read_queued_frame_with_index()
                    if writer.cursor < start:
                        gaps.append((writer.cursor, start))
                    writer.write(frame, start)
                if writer.cursor < audio.input_sample_cursor:
                    gaps.append((writer.cursor, audio.input_sample_cursor))
                    writer.fill_to(audio.input_sample_cursor)
                record("capture_summary", condition=args.condition, samples=writer.cursor,
                       queue_overflow=audio.queue_overflow_count, input_overflow=audio.input_overflow_count,
                       missing_samples=writer.missing, gap_ranges=gaps, input_overflow_observations=input_overflows,
                       playback_failures=failed_plays, incomplete=not capture_complete)
    print(f"Saved {mic_path} and {capture_log}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode in ("replay", "assets"):
        sub = modes.add_parser(mode)
        sub.add_argument("--vad", choices=("on", "off", "both"), default="both")
        sub.add_argument("--trace", action="store_true", help="Emit per-frame levels, VAD and Vosk payloads")
        sub.add_argument("--tail-seconds", type=float, default=1.0 if mode == "assets" else 0.0,
                         help="Append explicitly marked synthetic silence")
        if mode == "replay":
            sub.add_argument("wav", type=Path)
            sub.add_argument("--capture-log", type=Path, help="Capture metadata and playback intervals")
            sub.add_argument("--labels", type=Path, help="CSV start_s,end_s,label (stop or negative)")
            sub.add_argument("--speech-bounds", type=Path,
                             help="CSV start_s,speech_start_s,speech_end_s keyed by trial start_s")
        else:
            sub.add_argument("--assets", type=Path, default=ASSET_DIR)
    record = modes.add_parser("capture")
    record.add_argument("condition", choices=("A", "B", "C", "D", "E"))
    record.add_argument("--output-dir", type=Path, required=True, help="New private capture directory")
    record.add_argument("--cue", help="Custom participant cue for D or E")
    record.add_argument("--input-name", default="C270")
    record.add_argument("--device-index", type=int)
    record.add_argument("--tts-device")
    record.add_argument("--assets", type=Path, default=ASSET_DIR)
    record.add_argument("--asset", action="append", help="Select an asset stem; repeatable")
    record.add_argument("--seconds", type=float, default=8.0, help="Timed take length after cue in A/D")
    record.add_argument("--gap-seconds", type=float, default=2.0, help="Post-playback recording in B/C/E")
    args = parser.parse_args(argv)
    try:
        if args.mode == "capture":
            if not all(math.isfinite(x) and 0 < x <= 120 for x in (args.seconds, args.gap_seconds)):
                raise ValueError("Capture durations must be between 0 and 120 seconds")
            capture(args)
        else:
            if not math.isfinite(args.tail_seconds) or not 0 <= args.tail_seconds <= 10:
                raise ValueError("Tail must be between 0 and 10 seconds")
            run_replay(args)
    except (OSError, RuntimeError, ValueError, EOFError, wave.Error, subprocess.SubprocessError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
