"""Score independent STOP recognizers on the same recorded microphone PCM."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import time

import yaml

from tts_stop_diag import CONFIG_PATH, FRAME_SAMPLES, SAMPLE_RATE, read_pcm
from voice_core.stop_audio import StopAudioPipeline
from voice_core.stop_detector import StopDetector
from voice_core.vad import SileroVAD
from whisper_stop_test import MODEL, Segmenter, detail, evaluate, event_for, load_model, transcribe

STATES = ("IDLE", "MOVING", "POURING", "STOPPED")


def score(events, expected, bounds=None, grace=2.0):
    """Score one user-labeled utterance or an entirely negative take."""
    if bounds is None and expected:
        return None
    matches = []
    false_alarms = []
    for event in events:
        at = event["sample"] / SAMPLE_RATE + event.get("inference_seconds", 0)
        if expected and event["event"] == expected and bounds[0] <= at <= bounds[1] + grace:
            matches.append(at)
        else:
            false_alarms.append(event)
    return dict(hits=int(bool(matches)), misses=int(bool(expected) and not matches),
                duplicates=max(0, len(matches) - 1), false_alarms=len(false_alarms),
                start_latency_s=matches[0] - bounds[0] if matches else None,
                end_latency_s=matches[0] - bounds[1] if matches else None)


def run(pcm, config, engine, state):
    init_started = time.monotonic()
    if engine == "whisper":
        decoder = load_model(MODEL)
        segmenter = Segmenter(config, 600)
    else:
        settings = config["vad"]
        english = engine == "en"
        model = config["wake"]["english"]["model_path"] if english else config["stop"]["model_path"]
        decoder = StopDetector(model, model_language=engine, profile="legacy" if english else "ko-final")
        vad = SileroVAD(settings["model_path"], threshold=settings["threshold"],
                        silence_duration_ms=settings["silence_duration_ms"],
                        minimum_speech_ms=settings["minimum_speech_ms"], padding_ms=settings["padding_ms"],
                        maximum_speech_seconds=settings["maximum_command_seconds"])
        segmenter = StopAudioPipeline(decoder, vad, config["stop"]["pre_roll_ms"])

    events, traces, steps = [], [], []
    wall, cpu = time.monotonic(), time.process_time()
    for start in range(0, pcm.size, FRAME_SAMPLES):
        frame = pcm[start:start + FRAME_SAMPLES]
        end = start + frame.size
        t = time.monotonic()
        if engine == "whisper":
            utterance = segmenter.feed(frame, start)
            if utterance and utterance.vad_valid:
                result = transcribe(decoder, utterance)
                text, words, elapsed, _ = result
                verdict = evaluate(text, words, 1.5, compact=True)
                traces.append(dict(detail(utterance, result), verdict=verdict))
                event = event_for(verdict, state)
                if event:
                    events.append(dict(event=event, sample=end, inference_seconds=elapsed))
        else:
            update = segmenter.process_frame(frame, state, start, now=end / SAMPLE_RATE)
            for item in update.stop_updates:
                if item.result_type != "partial" or item.candidate_started or item.event:
                    traces.append(dict(sample=end, type=item.result_type, text=item.recognized_text,
                                       matched=item.phrase_matched, reason=item.reason,
                                       words=item.word_details))
                if item.event and state != "STOPPED":
                    events.append(dict(event=item.event.event_type.value.upper(), sample=end))
        steps.append(time.monotonic() - t)
    wall_elapsed = time.monotonic() - wall
    cpu_elapsed = time.process_time() - cpu
    audio_duration = pcm.size / SAMPLE_RATE
    return dict(engine=engine, state=state, events=events, traces=traces, samples=int(pcm.size),
                init_seconds=wall - init_started,
                samples_after_first_event=int(pcm.size - events[0]["sample"]) if events else None,
                replay_seconds=wall_elapsed, cpu_seconds=cpu_elapsed,
                cpu_percent=100 * cpu_elapsed / wall_elapsed if wall_elapsed else None,
                rtf=wall_elapsed / audio_duration,
                median_step_ms=1000 * statistics.median(steps), max_step_ms=1000 * max(steps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--engine", choices=("ko", "whisper", "en"), required=True)
    parser.add_argument("--state", choices=STATES, default="IDLE")
    parser.add_argument("--expected", choices=("STOP", "STOP_POUR", "none"))
    parser.add_argument("--bounds", type=float, nargs=2, metavar=("START", "END"),
                        help="Manually annotated speech bounds in WAV seconds")
    args = parser.parse_args()
    pcm = read_pcm(args.wav)
    if not pcm.size:
        parser.error("WAV has no audio")
    if args.bounds and not 0 <= args.bounds[0] < args.bounds[1] <= pcm.size / SAMPLE_RATE:
        parser.error("Speech bounds must lie within the WAV")
    config = yaml.safe_load(CONFIG_PATH.read_text())
    result = run(pcm, config, args.engine, args.state)
    capture_log = args.wav.with_name("capture.jsonl")
    capture_valid = True
    if args.wav.name == "mic.wav" and capture_log.is_file():
        records = [json.loads(line) for line in capture_log.read_text().splitlines()]
        summary = next((row for row in reversed(records) if row["kind"] == "capture_summary"), None)
        result["capture"] = summary
        capture_valid = bool(summary and summary["samples"] == pcm.size and not any(
            summary[key] for key in ("incomplete", "missing_samples", "queue_overflow",
                                     "input_overflow", "playback_failures")
        ))
        result["capture_valid"] = capture_valid
    if args.expected is not None and capture_valid:
        result["score"] = score(result["events"], None if args.expected == "none" else args.expected,
                                args.bounds)
    print(json.dumps(result, ensure_ascii=False, default=lambda obj: asdict(obj)))


if __name__ == "__main__":
    main()
