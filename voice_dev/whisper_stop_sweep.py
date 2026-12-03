"""Offline, mock-only faster-whisper STOP parameter experiments."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np
import yaml

from tts_stop_diag import read_pcm, resample_asset
from voice_core.tts_player import ASSET_DIR
from whisper_stop_test import (
    CONFIG, FRAME, MODEL, SAMPLE_RATE, STOP, Segmenter, Word, detail, evaluate,
    event_for, load_model,
)

VARIANTS = {
    "baseline": {},
    "beam5": {"beam_size": 5},
    "temperature": {"temperature": 0.2},
    "context": {"condition_on_previous_text": True},
    "no-word-times": {"word_timestamps": False},
    "tail300": {},
    "crop": {},
    "padding100": {},
    "echo": {},
    "echo-tail300": {},
    "echo-beam5": {"beam_size": 5},
}


def subtract_echo(pcm, reference, playback_start):
    """Estimate a short FIR on the second TTS clause, away from the main user turn."""
    rate = SAMPLE_RATE
    lo, hi = round(3.25 * rate), round(4.75 * rate)
    radius = rate // 4
    offset = playback_start + lo - radius
    target = pcm.astype(float)
    ref = reference.astype(float)
    template = np.diff(ref[lo:hi])
    search = np.diff(target[offset:playback_start + hi + radius])
    if offset < 0 or not template.size or search.size < template.size:
        raise ValueError("Missing playback calibration interval")
    size = 1 << (search.size + template.size - 1).bit_length()
    corr = np.fft.irfft(np.fft.rfft(search, size) * np.conj(np.fft.rfft(template, size)), size)
    k = int(np.argmax(corr[:search.size - template.size + 1]))
    lag = k - radius
    aligned = np.zeros(target.shape)
    start = playback_start + lag
    if start < 0 or start >= target.size:
        raise ValueError("Playback reference outside capture")
    count = min(ref.size, target.size - start)
    aligned[start:start + count] = ref[:count]
    # Include small alignment errors on either side of the strongest arrival.
    width = 129
    matrix = np.lib.stride_tricks.sliding_window_view(np.pad(aligned, (64, 64)), width)
    train = slice(start + lo, min(start + hi, target.size))
    x, y = matrix[train], target[train]
    ridge = np.mean(x * x) * len(y) * 0.01 + 1
    taps = np.linalg.solve(x.T @ x + ridge * np.eye(width), x.T @ y)
    estimate = matrix @ taps
    residual = target - estimate
    # Assess on a later interval omitted from the fit.
    held = slice(start + hi, min(start + round(5.2 * rate), target.size))
    energy = lambda a: float(np.mean(a * a)) + 1e-9
    return np.rint(np.clip(residual, -32768, 32767)).astype("<i2"), dict(
        delay_ms=1000 * lag / rate,
        heldout_reduction_db=10 * np.log10(energy(target[held]) / energy(residual[held])),
        estimated_echo_rms_dbfs=10 * np.log10(energy(estimate) / 32768**2),
    )


def transcribe(model, utterance, overrides):
    settings = dict(language="ko", task="transcribe", beam_size=1, temperature=0,
                    condition_on_previous_text=False, word_timestamps=True, initial_prompt=None,
                    hotwords=None, vad_filter=False)
    settings.update(overrides)
    started = time.monotonic()
    samples = np.frombuffer(utterance.pcm, "<i2").astype(np.float32) / 32768
    segments, _ = model.transcribe(samples, **settings)
    segments = list(segments)
    elapsed = time.monotonic() - started
    words = [Word(w.word, w.start, w.end, w.probability) for s in segments for w in s.words or ()]
    rows = [dict(text=s.text, start=s.start, end=s.end, tokens=s.tokens,
                 no_speech_prob=s.no_speech_prob, avg_logprob=s.avg_logprob,
                 compression_ratio=s.compression_ratio) for s in segments]
    return "".join(s.text for s in segments).strip(), words, elapsed, rows


def acoustic_regions(utterance):
    """Broadband activity islands, evidence for review only, never token count."""
    audio = np.frombuffer(utterance.pcm, "<i2").astype(float)
    if audio.size < FRAME:
        return []
    blocks = audio[:audio.size // FRAME * FRAME].reshape(-1, FRAME)
    rms = np.sqrt(np.mean(blocks**2, axis=1))
    level = max(float(np.percentile(rms, 90)) * 0.24, 12)
    boundaries = np.flatnonzero(np.diff(np.r_[False, rms >= level, False]))
    return [[utterance.feed_start + int(lo) * FRAME, utterance.feed_start + int(hi) * FRAME]
            for lo, hi in boundaries.reshape(-1, 2) if hi - lo >= 3]


def replay(model, pcm, state, variant, segmenter):
    origin = segmenter.pipeline.sample_cursor
    segmenter.reset(origin)
    rows = []
    start, cpu = time.monotonic(), time.process_time()
    for offset in range(0, pcm.size, FRAME):
        utterance = segmenter.feed(pcm[offset:offset + FRAME], offset + origin)
        if not utterance or not utterance.vad_valid:
            continue
        utterance = replace(utterance, feed_start=utterance.feed_start - origin,
                            feed_end=utterance.feed_end - origin,
                            speech_start=utterance.speech_start - origin,
                            speech_end=utterance.speech_end - origin)
        decision_sample = utterance.feed_end
        if variant == "crop":
            end = min(utterance.feed_end, utterance.speech_end)
            utterance = replace(utterance, pcm=utterance.pcm[:2 * (end - utterance.feed_start)])
        result = transcribe(model, utterance, VARIANTS[variant])
        post = time.monotonic()
        verdict = evaluate(result[0], result[1], 1.5, compact=True)
        event = event_for(verdict, state)
        post_seconds = time.monotonic() - post
        rows.append(dict(detail(utterance, result), verdict=verdict, event=event,
                         exact_text_only_stop=verdict["phrase"] == STOP,
                         acoustic_regions=acoustic_regions(utterance), post_seconds=post_seconds,
                         decision_sample=decision_sample,
                         estimated_decision_s=decision_sample / SAMPLE_RATE + result[2] + post_seconds))
    wall = time.monotonic() - start
    return dict(segments=rows, rtf=wall * SAMPLE_RATE / pcm.size,
                cpu_seconds=time.process_time() - cpu, replay_seconds=wall)


def segmenter_tail(variant):
    if variant in {"tail300", "echo-tail300"}:
        return 300
    return 700 if variant == "padding100" else 600


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="+", type=Path)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    args = parser.parse_args()
    config = yaml.safe_load(CONFIG.read_text())
    model = load_model(MODEL)
    segmenters = {tail: Segmenter(config, tail) for tail in {segmenter_tail(v) for v in args.variants} - {700}}
    if "padding100" in args.variants:
        shorter_padding = dict(config, vad=dict(config["vad"], padding_ms=100))
        segmenters[700] = Segmenter(shorter_padding, 700)
    reference = resample_asset(ASSET_DIR / "ask_people_or_seats.wav") if any(v.startswith("echo") for v in args.variants) else None
    for wav in args.wav:
        pcm = read_pcm(wav)
        take = wav.parent.name
        state = "POURING" if "-pour-" in take else "IDLE"
        for variant in args.variants:
            echo = None
            preprocess_wall, preprocess_cpu = time.monotonic(), time.process_time()
            data = pcm
            if variant.startswith("echo"):
                capture = wav.with_name("capture.jsonl")
                if not take.startswith("B-") or not capture.is_file():
                    continue
                playback = next(row for line in capture.read_text().splitlines()
                                if (row := json.loads(line)).get("event") == "started")
                if playback["asset"] != "ask_people_or_seats":
                    raise ValueError(f"Unexpected reference in {capture}")
                data, echo = subtract_echo(pcm, reference, playback["sample_estimate"])
            if echo is not None:
                echo.update(preprocess_seconds=time.monotonic()-preprocess_wall,
                            preprocess_cpu_seconds=time.process_time()-preprocess_cpu)
            output = replay(model, data, state, variant,
                            segmenters[segmenter_tail(variant)])
            print(json.dumps(dict(take=take, wav=str(wav), variant=variant, state=state, echo=echo, **output),
                             ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
