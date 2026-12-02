"""Replay an exact PCM16 WAV through a local, unrestricted Vosk recognizer."""

from __future__ import annotations

import argparse
import json
import sys
import time
import wave
from importlib.metadata import version
from pathlib import Path

from vosk import KaldiRecognizer, Model

from voice_core.wav_diagnostics import SAMPLE_RATE, validate_wav, wav_summary


MODEL_PATH = Path("/data/models/vosk/vosk-model-small-ko-0.22")
FRAME_SAMPLES = 320


def recognize_wav(path: Path, recognizer: KaldiRecognizer) -> None:
    previous_partial = None
    sample_index = result_count = 0
    processing_seconds = 0.0
    with wave.open(str(path), "rb") as reader:
        validate_wav(reader)
        while pcm := reader.readframes(FRAME_SAMPLES):
            sample_index += len(pcm) // 2
            start = time.perf_counter()
            completed = recognizer.AcceptWaveform(pcm)
            result = recognizer.Result() if completed else recognizer.PartialResult()
            processing_seconds += time.perf_counter() - start
            if completed:
                result_count += 1
                print(f"[Result] sample={sample_index} {json.loads(result)}")
                previous_partial = None
            else:
                partial = json.loads(result)
                text = partial.get("partial", "")
                if text != previous_partial:
                    print(f"[PartialResult] sample={sample_index} {partial}")
                    previous_partial = text
        start = time.perf_counter()
        final = recognizer.FinalResult()
        processing_seconds += time.perf_counter() - start
    print(f"[FinalResult] sample={sample_index} {json.loads(final)}")
    print(f"[VOSK] results={result_count} processing_seconds={processing_seconds:.3f}")


def compare_project(path: Path, model: Model) -> None:
    import numpy as np

    from voice_core.stop_audio import StopAudioPipeline
    from voice_core.stop_detector import StopDetector

    detector = StopDetector(MODEL_PATH, model=model)
    pipeline = StopAudioPipeline(detector)
    print(
        f"[PROJECT] VAD=off operation=IDLE mode=stable "
        f"stability_clock=audio grammar={detector.grammar_status}"
    )

    def report(update) -> None:
        event = update.event.event_type.value if update.event else "none"
        print(
            f"[PROJECT {update.result_type}] sample={update.audio_sample_index} "
            f"text={update.recognized_text!r} normalized={update.normalized_text!r} "
            f"event={event} reason={update.reason!r}"
        )

    previous_partial = None
    with wave.open(str(path), "rb") as reader:
        validate_wav(reader)
        while pcm := reader.readframes(FRAME_SAMPLES):
            frame = np.frombuffer(pcm, dtype="<i2").astype(np.int16, copy=False)
            start_sample = pipeline.sample_cursor
            result = pipeline.process_frame(
                frame, "IDLE", start_sample, now=(start_sample + frame.size) / SAMPLE_RATE
            )
            for update in result.stop_updates:
                if (
                    update.result_type != "partial"
                    or update.recognized_text != previous_partial
                    or update.event is not None
                ):
                    report(update)
                previous_partial = (
                    update.recognized_text if update.result_type == "partial" else None
                )
    # File EOF is a diagnostic flush. It does not simulate a VAD speech end.
    report(detector.finalize("IDLE"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument(
        "--compare-project",
        action="store_true",
        help="Also replay the same file through the project STOP audio path with VAD off",
    )
    args = parser.parse_args(argv)
    try:
        print(f"[WAV] {wav_summary(args.wav)}")
        start = time.perf_counter()
        model = Model(str(MODEL_PATH))
        recognizer = KaldiRecognizer(model, SAMPLE_RATE)
        recognizer.SetWords(True)
        recognizer.SetPartialWords(True)
        print(
            f"[MODEL] path={MODEL_PATH} vosk={version('vosk')} "
            f"sample_rate={SAMPLE_RATE} frame_samples={FRAME_SAMPLES} "
            f"grammar=unrestricted initialization_seconds={time.perf_counter() - start:.3f}"
        )
        recognize_wav(args.wav, recognizer)
        if args.compare_project:
            compare_project(args.wav, model)
    except (OSError, EOFError, wave.Error, RuntimeError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
