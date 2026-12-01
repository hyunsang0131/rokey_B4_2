"""Offline only. Compare full VAD segments with trailing strict-STOP windows."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from tts_stop_diag import read_pcm
from whisper_stop_test import CONFIG, FRAME, MODEL, SAMPLE_RATE, Segmenter, evaluate, load_model, transcribe


def inspect(model, utterance):
    text, words, elapsed, _ = transcribe(model, utterance)
    verdict = evaluate(text, words, 1.5, compact=True)
    return dict(text=text, verdict=verdict, inference_seconds=elapsed, words=[
        dict(text=w.text, start_sample=utterance.feed_start + round(w.start*SAMPLE_RATE),
             end_sample=utterance.feed_start + round(w.end*SAMPLE_RATE)) for w in words
    ])


def compare(model, pcm, segmenter):
    origin = segmenter.pipeline.sample_cursor
    segmenter.reset(origin)
    started = time.monotonic()
    for i in range(0, pcm.size, FRAME):
        result = segmenter.feed(pcm[i:i+FRAME], origin+i)
        if not result or not result.vad_valid:
            continue
        result = replace(result, feed_start=result.feed_start-origin,
                         feed_end=result.feed_end-origin,
                         speech_start=result.speech_start-origin,
                         speech_end=result.speech_end-origin)
        baseline = inspect(model, result)
        windows = {}
        for length in (1.2, 1.6):
            start = max(result.feed_start, result.speech_end - round(length * SAMPLE_RATE))
            finish = min(result.speech_end, result.feed_end)
            windows[str(length)] = inspect(model, replace(
                result, feed_start=start, feed_end=finish,
                pcm=result.pcm[2*(start-result.feed_start):2*(finish-result.feed_start)],
            ))
        yield dict(speech_end_sample=result.speech_end, baseline=baseline, windows=windows,
                   replay_seconds=time.monotonic()-started, authorization=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", nargs="+", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(CONFIG.read_text())
    segmenter = Segmenter(cfg, 300)
    model = load_model(MODEL)
    for path in args.wav:
        rows = list(compare(model, read_pcm(path), segmenter))
        print(json.dumps(dict(wav=str(path), segments=rows), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
