"""Compare English STOP grammar and VAD on one local PCM16 WAV."""

from __future__ import annotations

import argparse
import json
import sys
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import yaml
from vosk import KaldiRecognizer, Model

from kws_wav_test import (
    CONFIG_PATH, FRAME_SAMPLES, MODEL_PATH, Trial, make_diagnostic_vad, read_trials,
)
from voice_core.stop_audio import StopAudioPipeline
from voice_core.stop_detector import StopDetector, StopEventType
from voice_core.wav_diagnostics import SAMPLE_RATE, validate_wav, wav_summary


class DiagnosticStopDetector(StopDetector):
    previous_partial = None
    candidate_count = 0

    def _process_result(
        self, result_json, result_type, operation_context, sample_index, now,
        frame_processing_seconds, *, vad_end=False,
    ):
        update = super()._process_result(
            result_json, result_type, operation_context, sample_index, now,
            frame_processing_seconds, vad_end=vad_end,
        )
        if update.candidate_started:
            self.candidate_count += 1
        if (
            result_type != "partial"
            or update.recognized_text != self.previous_partial
            or update.candidate_started
            or update.event is not None
        ):
            payload = json.loads(result_json)
            words = payload.get("partial_result" if result_type == "partial" else "result", [])
            source = {"partial": "PartialResult", "result": "Result", "final": "FinalResult"}
            print(
                f"[{source[result_type]}] audio_s={sample_index / SAMPLE_RATE:.4f} "
                f"observed_s={float(now):.4f} text={update.recognized_text!r} "
                f"words={words!r} candidate_started={update.candidate_started} "
                f"held_ms={update.candidate_duration_ms!r} vad_end={vad_end} "
                f"reason={update.reason!r}"
            )
        self.previous_partial = update.recognized_text if result_type == "partial" else None
        return update

    def reset(self, sample_cursor=None):
        super().reset(sample_cursor=sample_cursor)
        self.previous_partial = None


def compare_stop(path: Path, model: Model, config: dict, restricted: bool, vad_enabled: bool) -> list[int]:
    recognizer = None if restricted else KaldiRecognizer(model, SAMPLE_RATE)
    detector = DiagnosticStopDetector(
        MODEL_PATH, model=model, recognizer=recognizer, model_language="en",
        detection_mode="stable", stability_ms=200, repeat_count=1,
    )
    if restricted and detector.grammar_status != "active with [unk]":
        raise ValueError(f"Restricted STOP grammar unavailable: {detector.grammar_status}")
    pipeline = StopAudioPipeline(
        detector, vad=make_diagnostic_vad(config) if vad_enabled else None,
        pre_roll_ms=int(config["stop"]["pre_roll_ms"]),
    )
    print(
        f"\n[STOP CASE] grammar={'restricted' if restricted else 'unrestricted'} "
        f"vad={'ON' if vad_enabled else 'OFF'} stability_ms=200 operation=IDLE"
    )
    events = []
    sample = 0
    with wave.open(str(path), "rb") as reader:
        validate_wav(reader)
        while pcm := reader.readframes(FRAME_SAMPLES):
            frame = np.frombuffer(pcm, dtype="<i2").astype(np.int16, copy=False)
            end = sample + frame.size
            result = pipeline.process_frame(frame, "IDLE", sample, now=Fraction(end, SAMPLE_RATE))
            if result.speech_started_sample is not None:
                print(
                    f"[VAD START] observed_s={end / SAMPLE_RATE:.4f} "
                    f"speech_start={result.speech_started_sample / SAMPLE_RATE:.4f}s"
                )
            if result.speech_ended_sample is not None:
                print(
                    f"[VAD END] observed_s={end / SAMPLE_RATE:.4f} "
                    f"speech_end={result.speech_ended_sample / SAMPLE_RATE:.4f}s"
                )
            for update in result.stop_updates:
                if update.event and update.event.event_type == StopEventType.STOP:
                    events.append(end)
                    print(
                        f"[STOP EVENT] observed_s={end / SAMPLE_RATE:.4f} "
                        f"decoder_s={update.audio_sample_index / SAMPLE_RATE:.4f} "
                        f"source={update.result_type} held_ms={update.candidate_duration_ms:.1f} "
                        f"matched={update.event.matched_phrase!r}"
                    )
            sample = end
    print("[EOF] Flush for diagnostics")
    candidates = detector.candidate_count
    detector.finalize("IDLE", now=Fraction(sample, SAMPLE_RATE))
    print(f"[STOP SUMMARY] candidates={candidates} events={len(events)}")
    return events


def report_stop_scores(trials: list[Trial], samples: list[int]) -> None:
    events = [Fraction(sample, SAMPLE_RATE) for sample in samples]
    positives = misses = false_events = covered = 0
    for trial in trials:
        matching = [event for event in events if trial.start < event <= trial.end]
        covered += len(matching)
        if trial.label == "stop":
            positives += 1
            misses += not matching
        else:
            false_events += len(matching)
        latency = (
            f"{float(matching[0] - trial.start) * 1000:.1f}"
            if matching and trial.label == "stop" else "n/a"
        )
        print(
            f"[STOP TRIAL] ({float(trial.start):.3f},{float(trial.end):.3f}]s "
            f"label={trial.label} events={len(matching)} first_event_from_start_ms={latency}"
        )
    miss_rate = f"{misses / positives:.1%}" if positives else "n/a"
    print(
        f"[STOP SCORE] miss_rate={miss_rate} ({misses}/{positives}) "
        f"false_events={false_events} unlabelled_events={len(events) - covered}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--labels", type=Path, help="CSV start_s,end_s,label with stop/negative")
    args = parser.parse_args(argv)
    try:
        print(f"[WAV] {wav_summary(args.wav)}")
        with wave.open(str(args.wav), "rb") as reader:
            duration = Fraction(reader.getnframes(), SAMPLE_RATE)
        trials = read_trials(args.labels, duration, "stop") if args.labels else []
        config = yaml.safe_load(CONFIG_PATH.read_text())
        model = Model(str(MODEL_PATH))
        for restricted, vad_enabled in ((True, True), (True, False), (False, True), (False, False)):
            events = compare_stop(args.wav, model, config, restricted, vad_enabled)
            if trials:
                report_stop_scores(trials, events)
    except (EOFError, OSError, RuntimeError, ValueError, wave.Error) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
