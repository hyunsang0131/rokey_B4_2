"""Offline and microphone diagnostics for local Whisper STOP (mock states only)."""

from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

from voice_core.stop_audio import StopAudioPipeline
from voice_core.stop_detector import KO_FINAL_MAX_GAP_SECONDS, korean_stop_repeat_count, normalize_stop_text
from voice_core.vad import SileroVAD
from voice_core.wav_diagnostics import SAMPLE_RATE, validate_wav

CONFIG = Path(__file__).parent / "config" / "voice_config.yaml"
MODEL = Path("/data/models/faster-whisper-base")
STOP = "정지 정지 정지"
POUR = "그만 따라"
FRAME = 320
COMPARE_TAILS = (600, 400, 300)
COMPARE_WINDOWS = (1.5, 2.0, 2.5)


def log(kind, **fields):
    print(json.dumps({"kind": kind, **fields}, ensure_ascii=False), flush=True)


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float
    probability: float


def evaluate(text, words, window, compact, *, short_stop_phrases=(),
             allow_stop_repeats=False, allow_near_stop=False):
    normalized = normalize_stop_text(text)
    key = normalized.replace(" ", "") if compact else normalized
    phrase = next(
        (p for p in (STOP, POUR, *short_stop_phrases) if key == (p.replace(" ", "") if compact else p)),
        None,
    )
    repeats = korean_stop_repeat_count(text) if allow_stop_repeats else 0
    if repeats >= 2:
        phrase = " ".join(["정지"] * repeats)
        window *= max(1, repeats / 3)
    compact_text = normalized.replace(" ", "")
    near_stop = allow_near_stop and any(
        compact_text in {f"정지{variant}", f"{variant}정지"}
        for variant in ("전지", "경지", "통지")
    )
    if near_stop:
        phrase = "정지 정지"
    result = dict(normalized=normalized, match_key=key, phrase=phrase,
                  timing_ok=None, duration=None, gaps=(), reason="no exact phrase match")
    if phrase == POUR:
        return dict(result, reason="exact STOP_POUR phrase")
    if phrase is None:
        return result

    tokens = [normalize_stop_text(w.text) for w in words]
    result.update(timing_ok=False)
    if phrase == STOP and not allow_stop_repeats and tokens != ["정지"] * 3:
        return dict(result, reason="three separately timed 정지 words required")
    if "".join(tokens).replace(" ", "") != compact_text:
        return dict(result, reason="timed words must match the complete stop phrase")
    if any(not (math.isfinite(w.start) and math.isfinite(w.end) and 0 <= w.start < w.end)
           for w in words):
        return dict(result, reason="invalid word timing")
    spans = [right.start - left.end for left, right in zip(words, words[1:])]
    duration = words[-1].end - words[0].start
    result.update(duration=duration, gaps=spans)
    if any(gap < -1e-6 for gap in spans):
        return dict(result, reason="overlapping or out-of-order word timing")
    if phrase not in short_stop_phrases and duration > window + 1e-6:
        return dict(result, reason="total window exceeded")
    if any(gap > KO_FINAL_MAX_GAP_SECONDS + 1e-6 for gap in spans):
        return dict(result, reason="adjacent gap exceeded")
    reason = "timed STOP with one near match" if near_stop else "exact timed STOP phrase"
    return dict(result, timing_ok=True, reason=reason)


def event_for(verdict, state):
    if state != "STOPPED" and verdict["timing_ok"]:
        return "STOP"
    if state == "POURING" and verdict["phrase"] == POUR:
        return "STOP_POUR"
    return None


@dataclass(frozen=True)
class Utterance:
    pcm: bytes
    feed_start: int
    feed_end: int
    speech_start: int
    speech_end: int
    vad_valid: bool


class PCMCollector:
    """Receive the exact audio frames selected by the existing STOP pipeline."""

    sample_rate = SAMPLE_RATE

    def __init__(self, max_samples):
        self.max_samples = max_samples
        self.reset()

    def reset(self, sample_cursor=None):
        self.pcm = bytearray()
        self.start = sample_cursor
        self.too_long = False

    def process_frame(self, frame, operation_context, now, sample_index):
        if len(self.pcm) // 2 + frame.size > self.max_samples:
            self.too_long = True
        elif not self.too_long:
            self.pcm.extend(frame.astype("<i2", copy=False).tobytes())

    def finalize(self, operation_context, now, *, vad_end=False):
        return bytes(self.pcm), self.start, self.too_long


class Segmenter:
    def __init__(self, config, tail):
        settings = config["vad"]
        # Silero reports an end that includes its padding. Tail is measured
        # from that reported end, as in the previous replay.
        silence = tail + settings["padding_ms"]
        vad = SileroVAD(
            settings["model_path"], threshold=settings["threshold"],
            silence_duration_ms=silence, minimum_speech_ms=min(settings["minimum_speech_ms"], 160),
            padding_ms=settings["padding_ms"],
            maximum_speech_seconds=settings["maximum_command_seconds"],
        )
        pre_roll = config["stop"]["pre_roll_ms"]
        bound = math.ceil((settings["maximum_command_seconds"]
                           + (pre_roll + silence) / 1000 + 0.1) * SAMPLE_RATE)
        self.pipeline = StopAudioPipeline(PCMCollector(bound), vad, pre_roll)
        self.speech_start = None

    def reset(self, cursor):
        self.speech_start = None
        self.pipeline.reset(sample_cursor=cursor)

    def feed(self, frame, start):
        end = start + frame.size
        update = self.pipeline.process_frame(frame, "IDLE", start, now=end / SAMPLE_RATE)
        if update.gap_samples:
            self.speech_start = None
            log("sample_gap", sample=start, samples=update.gap_samples)
        if update.speech_started_sample is not None:
            self.speech_start = update.speech_started_sample
        if update.speech_ended_sample is None or not update.stop_updates:
            return None
        pcm, feed_start, too_long = update.stop_updates[-1]
        segment = next(v.speech_ended for v in reversed(update.vad_updates) if v.speech_ended)
        speech_start, self.speech_start = self.speech_start, None
        if too_long or segment.too_long:
            log("discard_long_segment", feed_start=feed_start, feed_end=end)
            return None
        assert len(pcm) == 2 * (end - feed_start)
        return Utterance(pcm, feed_start, end, speech_start,
                         update.speech_ended_sample, segment.valid)


def load_model(path):
    from faster_whisper import WhisperModel

    if not (path / "model.bin").is_file():
        raise ValueError(f"Expected an installed local model at {path}")
    return WhisperModel(str(path), device="cpu", compute_type="int8",
                        cpu_threads=4, num_workers=1, local_files_only=True)


def transcribe(model, utterance):
    audio = np.frombuffer(utterance.pcm, "<i2").astype(np.float32) / 32768.0
    start = time.monotonic()
    segments, _ = model.transcribe(
        audio, language="ko", task="transcribe", beam_size=1, temperature=0,
        condition_on_previous_text=False, word_timestamps=True, initial_prompt=None,
        hotwords=None, vad_filter=False,
    )
    segments = list(segments)
    elapsed = time.monotonic() - start
    text = "".join(s.text for s in segments).strip()
    words = [Word(w.word, w.start, w.end, w.probability) for s in segments for w in s.words or []]
    return text, words, elapsed, [
        dict(text=s.text, start=s.start, end=s.end, no_speech_prob=s.no_speech_prob,
             avg_logprob=s.avg_logprob, compression_ratio=s.compression_ratio)
        for s in segments
    ]


def detail(utterance, transcription):
    text, words, elapsed, segments = transcription
    origin = utterance.feed_start
    repetitions = 0
    longest = 0
    for token in normalize_stop_text(text).split():
        if token and token == "정지" * (len(token) // 2):
            repetitions += len(token) // 2
            longest = max(longest, repetitions)
        else:
            repetitions = 0
    return dict(
        feed_start_sample=origin, feed_end_sample=utterance.feed_end,
        speech_start_sample=utterance.speech_start, speech_end_sample=utterance.speech_end,
        vad_valid=utterance.vad_valid, text=text, inference_seconds=elapsed,
        padded_end_to_result_estimate_s=(utterance.feed_end - utterance.speech_end) / SAMPLE_RATE + elapsed,
        segments=segments, longest_stop_run=longest, repeated_output_warning=longest > 3
        or any(s["compression_ratio"] > 2.4 for s in segments),
        words=[dict(asdict(w), mic_start_sample=origin + round(w.start * SAMPLE_RATE),
                    mic_end_sample=origin + round(w.end * SAMPLE_RATE)) for w in words],
    )


def compare(model, config, path):
    for tail in COMPARE_TAILS:
        segmenter = Segmenter(config, tail)
        with wave.open(str(path), "rb") as reader:
            validate_wav(reader)
            cursor = 0
            while pcm := reader.readframes(FRAME):
                frame = np.frombuffer(pcm, "<i2")
                utterance = segmenter.feed(frame, cursor)
                cursor += frame.size
                if utterance is None:
                    continue
                transcription = transcribe(model, utterance)
                text, words, _, _ = transcription
                verdicts = []
                for window in COMPARE_WINDOWS:
                    for compact in (False, True):
                        result = evaluate(text, words, window, compact)
                        verdicts.append(dict(result, window=window, compact=compact,
                                             idle_event=event_for(result, "IDLE"),
                                             pouring_event=event_for(result, "POURING")))
                log("comparison", tail_ms=tail, **detail(utterance, transcription), verdicts=verdicts)
            if cursor != reader.getnframes():
                raise ValueError(f"Truncated WAV: {path}")
            if segmenter.speech_start is not None:
                log("unclosed_at_eof", tail_ms=tail, speech_start_sample=segmenter.speech_start)


class MockState:
    def __init__(self, state):
        self.state = state
        self.generation = 0

    def invalidate(self, state=None):
        self.generation += 1
        if state is not None:
            self.state = state

    def apply(self, generation, verdict):
        if generation != self.generation:
            return None
        event = event_for(verdict, self.state)
        if event:
            self.invalidate("STOPPED" if event == "STOP" else "IDLE")
        return event


@dataclass(frozen=True)
class Job:
    generation: int
    utterance: Utterance
    queued_at: float


def drain(items):
    while True:
        try:
            yield items.get_nowait()
        except queue.Empty:
            return


def inference_worker(model, jobs, results, closed):
    while not closed.is_set():
        try:
            job = jobs.get(timeout=0.1)
        except queue.Empty:
            continue
        started = time.monotonic()
        try:
            transcription = transcribe(model, job.utterance)
        except Exception as exc:
            transcription = exc
        while not closed.is_set():
            try:
                results.put((job, transcription, started), timeout=0.1)
                break
            except queue.Full:
                continue


class IndexedWav:
    """Insert silence for unavailable frames so WAV indices match the capture clock."""

    def __init__(self, writer):
        self.writer = writer
        self.cursor = 0
        self.missing = 0
        writer.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))

    def fill_to(self, sample):
        missing = sample - self.cursor
        if missing < 0:
            raise ValueError("WAV sample cursor moved backwards")
        self.missing += missing
        while self.cursor < sample:
            size = min(SAMPLE_RATE, sample - self.cursor)
            self.writer.writeframesraw(bytes(2 * size))
            self.cursor += size

    def write(self, frame, start):
        self.fill_to(start)
        self.writer.writeframesraw(frame.astype("<i2", copy=False).tobytes())
        self.cursor += frame.size


def microphone(model, config, args):
    from voice_core.audio_input import AudioInput, find_input_device

    settings = config["audio"]
    device, name = find_input_device(args.device, settings["device_name_contains"], SAMPLE_RATE)
    mic = AudioInput(device, queue_max_frames=settings["queue_max_frames"])
    segmenter = Segmenter(config, args.tail_ms)
    mock = MockState(args.state)
    jobs = queue.Queue(maxsize=args.job_queue)
    results = queue.Queue(maxsize=args.job_queue)
    controls = queue.Queue(maxsize=8)
    closed = threading.Event()
    worker = threading.Thread(target=inference_worker, args=(model, jobs, results, closed))

    def read_commands():
        for line in sys.stdin:
            controls.put(line.strip().upper())
        controls.put("QUIT")

    def reset_stream():
        cursor = mic.discard_queued_frames()
        segmenter.reset(cursor)
        return cursor

    dropped_jobs = max_backlog = discarded_jobs = 0
    previous_overflow = (0, 0)
    with args.capture.open("xb") as file, wave.open(file, "wb") as writer:
        recording = IndexedWav(writer)
        worker.start()
        try:
            mic.start()
            threading.Thread(target=read_commands, daemon=True).start()
            log("ready", device=name, sample_rate=mic.stream_sample_rate, state=mock.state,
                capture=str(args.capture), tail_ms=args.tail_ms, window=args.window,
                commands=["idle", "moving", "pouring", "stopped", "release", "quit"])
            while True:
                for command in drain(controls):
                    if command == "QUIT":
                        return
                    if command == "RELEASE":
                        next_state = "IDLE" if mock.state == "STOPPED" else None
                    elif mock.state != "STOPPED" and command in {"IDLE", "MOVING", "POURING", "STOPPED"}:
                        next_state = command
                    else:
                        log("ignored_command", command=command, state=mock.state)
                        continue
                    if next_state is not None and next_state != mock.state:
                        mock.invalidate(next_state)
                        discarded_jobs += sum(1 for _ in drain(jobs))
                        log("state", state=mock.state, sample=reset_stream(), command=command)

                overflow = mic.queue_overflow_count, mic.input_overflow_count
                if overflow != previous_overflow:
                    previous_overflow = overflow
                    mock.invalidate()
                    discarded_jobs += sum(1 for _ in drain(jobs))
                    log("audio_overflow", queue_overflow=overflow[0], input_overflow=overflow[1],
                        sample=reset_stream())

                for job, transcription, started in drain(results):
                    if job.generation != mock.generation:
                        log("discard_stale", sample=job.utterance.feed_start)
                        continue
                    if isinstance(transcription, Exception):
                        raise RuntimeError("Local Whisper inference failed") from transcription
                    text, words, _, _ = transcription
                    verdict = evaluate(text, words, args.window, True)
                    old_state = mock.state
                    event = mock.apply(job.generation, verdict)
                    padded_end_to_submit = (
                        job.utterance.feed_end - job.utterance.speech_end
                    ) / SAMPLE_RATE
                    log("result", **detail(job.utterance, transcription), verdict=verdict,
                        state=old_state, event=event, queue_wait_s=started - job.queued_at,
                        padded_end_to_decision_estimate_s=(
                            padded_end_to_submit + time.monotonic() - job.queued_at
                        ))
                    if event:
                        discarded_jobs += sum(1 for _ in drain(jobs))
                        log("mock_event", event=event, state=mock.state,
                            sample=job.utterance.feed_end, next_sample=reset_stream())

                try:
                    frame, start = mic.read_frame_with_index(timeout=0.05)
                except TimeoutError:
                    continue
                recording.write(frame, start)
                utterance = segmenter.feed(frame, start)
                if utterance is not None and mock.state != "STOPPED":
                    try:
                        jobs.put_nowait(Job(mock.generation, utterance, time.monotonic()))
                    except queue.Full:
                        dropped_jobs += 1
                        log("inference_queue_full", sample=utterance.feed_start, dropped_jobs=dropped_jobs)
                    max_backlog = max(max_backlog, jobs.qsize())
        finally:
            closed.set()
            mic.close()
            recording.fill_to(mic.discard_queued_frames())
            worker.join()
            log("summary", queue_overflow=mic.queue_overflow_count,
                input_overflow=mic.input_overflow_count, wav_silence_padding_samples=recording.missing,
                dropped_jobs=dropped_jobs, discarded_jobs=discarded_jobs,
                max_inference_backlog=max_backlog, capture=str(args.capture))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--model", type=Path, default=MODEL)
    modes = parser.add_subparsers(dest="mode", required=True)
    offline = modes.add_parser("compare")
    offline.add_argument("wav", type=Path)
    live = modes.add_parser("mic")
    live.add_argument("--capture", type=Path, required=True, help="New PCM16 WAV file")
    live.add_argument("--device", type=int, help="Explicit input device index")
    live.add_argument("--state", choices=("IDLE", "MOVING", "POURING", "STOPPED"), default="IDLE")
    live.add_argument("--tail-ms", type=int, choices=COMPARE_TAILS, default=600)
    live.add_argument("--window", type=float, choices=COMPARE_WINDOWS, default=1.5)
    live.add_argument("--job-queue", type=int, default=2)
    args = parser.parse_args(argv)
    if args.mode == "mic" and args.job_queue < 1:
        parser.error("--job-queue must be positive")
    try:
        config = yaml.safe_load(args.config.read_text())
        start = time.monotonic()
        model = load_model(args.model)
        log("model_loaded", model=str(args.model), init_seconds=time.monotonic() - start)
        if args.mode == "compare":
            compare(model, config, args.wav)
        else:
            microphone(model, config, args)
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
