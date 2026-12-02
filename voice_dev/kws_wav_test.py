"""Compare local wake-word policies on the same 16 kHz PCM16 WAV."""

from __future__ import annotations

import argparse
import csv
import sys
import time
import wave
from collections import deque
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import yaml

from voice_core.vad import SileroVAD
from voice_core.wake_detector import (
    ENGLISH_WAKE_PHRASE, LEGACY_ENGLISH_WAKE_PHRASE, WakeDebugResult, WakeWordDetector, match_wake_phrase,
)
from voice_core.wav_diagnostics import SAMPLE_RATE, validate_wav, wav_summary


MODEL_PATH = Path("/data/models/vosk/vosk-model-small-en-us-0.15")
FRAME_SAMPLES = 320
CONFIG_PATH = Path(__file__).parent / "config" / "voice_config.yaml"


@dataclass(frozen=True)
class Condition:
    name: str
    mode: str = "stable"
    stability_ms: int = 300
    result_fallback: bool = False
    rearm: str = "result"


CONDITIONS = (
    Condition("A"),
    Condition("B", stability_ms=200),
    Condition("C", stability_ms=250),
    Condition("D", mode="final"),
    Condition("E", result_fallback=True),
)

REARM_CONDITIONS = (
    Condition("A"),
    Condition("B", rearm="vad_state"),
    Condition("C", rearm="vad_reset"),
    Condition("D", rearm="vad_pre_roll"),
)


def make_diagnostic_vad(config: dict) -> SileroVAD:
    settings = config["vad"]
    return SileroVAD(
        settings["model_path"],
        sample_rate=SAMPLE_RATE,
        threshold=float(settings["threshold"]),
        silence_duration_ms=int(settings["silence_duration_ms"]),
        minimum_speech_ms=int(settings["minimum_speech_ms"]),
        padding_ms=int(settings["padding_ms"]),
        maximum_speech_seconds=float(settings["maximum_command_seconds"]),
    )


class RearmWakeDetector(WakeWordDetector):
    """Expose experiment controls without altering the runtime detector."""

    evaluate = False
    carried_prefix = False

    def rearm(self, *, carried_prefix: bool) -> None:
        self._detected = False
        self._candidate_started_at = None
        self._candidate_observed_sample = None
        self.carried_prefix = carried_prefix

    def _detection_diagnostics(self, result_type, recognized_text, *args, **kwargs):
        if self.carried_prefix:
            prefix = match_wake_phrase(recognized_text, self.wake_phrase, "prefix")[0]
            # A carried hypothesis is stale until it disappears or the decoder ends it.
            if result_type == "result" or not prefix:
                self.carried_prefix = False
            return {}
        if not self.evaluate:
            return {}
        return super()._detection_diagnostics(result_type, recognized_text, *args, **kwargs)


@dataclass(frozen=True)
class Trial:
    start: Fraction
    end: Fraction
    label: str


def read_trials(path: Path, duration: Fraction, positive_label: str = "wake") -> list[Trial]:
    trials = []
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != ["start_s", "end_s", "label"]:
            raise ValueError("Label CSV header must be start_s,end_s,label")
        previous_end = Fraction(0)
        for row in reader:
            try:
                start = Fraction(row["start_s"])
                end = Fraction(row["end_s"])
            except (TypeError, ValueError, ZeroDivisionError) as exc:
                raise ValueError(f"Invalid label time on CSV line {reader.line_num}") from exc
            label = row["label"]
            if (
                None in row
                or not previous_end <= start < end <= duration
                or label not in {positive_label, "negative"}
            ):
                raise ValueError(
                    f"Invalid CSV line {reader.line_num}: intervals must be ordered, "
                    f"non-overlapping, inside the WAV, and labeled {positive_label} or negative"
                )
            trials.append(Trial(start, end, label))
            previous_end = end
    if not trials:
        raise ValueError("Label CSV must contain at least one trial")
    return trials


def report_scores(trials: list[Trial], event_samples: list[int]) -> None:
    events = [Fraction(sample, SAMPLE_RATE) for sample in event_samples]
    covered_events = 0
    totals = dict.fromkeys(("wake", "negative"), 0)
    hits = dict.fromkeys(totals, 0)
    for trial in trials:
        count = sum(trial.start < event <= trial.end for event in events)
        totals[trial.label] += 1
        hits[trial.label] += bool(count)
        covered_events += count
        print(
            f"[TRIAL] ({float(trial.start):.3f},{float(trial.end):.3f}]s "
            f"label={trial.label} events={count}"
        )
    for label, metric in (("wake", "recognition_rate"), ("negative", "false_activation_rate")):
        count = totals[label]
        rate = f"{hits[label] / count:.1%}" if count else "n/a"
        print(f"[SCORE] {metric}={rate} ({hits[label]}/{count})")
    print(f"[SCORE] unlabelled_events={len(events) - covered_events}")


def compare_condition(
    path: Path, condition: Condition, config: dict | None = None, *,
    wake_phrase: str = ENGLISH_WAKE_PHRASE,
) -> list[int]:
    factory = WakeWordDetector if condition.rearm == "result" else RearmWakeDetector
    detector = factory(
        MODEL_PATH,
        sample_rate=SAMPLE_RATE,
        wake_phrase=wake_phrase,
        grammar=[wake_phrase, "[unk]"],
    )
    detector.enable_word_confidence()  # Match kws-test --debug.
    vad = make_diagnostic_vad(config) if config is not None else None
    history = deque()
    pre_roll = (
        SAMPLE_RATE * int(config["wake"]["english"]["pre_roll_ms"]) // 1000
        if config is not None and condition.rearm == "vad_pre_roll"
        else 0
    )
    last_boundary = rearms = 0
    speech_start = None
    speech_windows = []
    latest_prefix = False
    options = {
        "detection_mode": condition.mode,
        "stability_ms": condition.stability_ms,
        "match_mode": "prefix",
    }
    print(
        f"\n[{condition.name}] mode={condition.mode} "
        f"stability_ms={condition.stability_ms} result_fallback={condition.result_fallback} "
        f"rearm={condition.rearm} pre_roll_samples={pre_roll}"
    )
    sample = candidates = cancellations = resets = 0
    processing_seconds = 0.0
    events: list[int] = []
    candidate_sample: int | None = None
    previous_partial: str | None = None
    episode_matched = episode_event = False

    def stamp() -> str:
        return f"sample={sample} audio_s={sample / SAMPLE_RATE:.4f}"

    def discard_candidate(reason: str) -> None:
        nonlocal cancellations, candidate_sample
        if candidate_sample is not None:
            held_ms = (sample - candidate_sample) * 1000 / SAMPLE_RATE
            cancellations += 1
            print(f"[CANCEL] {stamp()} held_ms={held_ms:.1f} reason={reason!r}")
            candidate_sample = None

    def report(result: WakeDebugResult) -> None:
        nonlocal previous_partial, episode_matched, episode_event, candidates, candidate_sample
        nonlocal latest_prefix
        latest_prefix = result.result_type == "partial" and result.prefix_matched
        held = result.candidate_duration_ms
        held_text = f"{held:.1f}" if held is not None else "n/a"
        if result.result_type != "partial" or result.recognized_text != previous_partial:
            api = {"partial": "PartialResult", "result": "Result", "final": "FinalResult"}
            print(
                f"[{api[result.result_type]}] {stamp()} text={result.recognized_text!r} "
                f"prefix={result.prefix_matched} held_ms={held_text}"
            )
        previous_partial = result.recognized_text if result.result_type == "partial" else None
        episode_matched |= result.matched
        if result.candidate_started:
            candidate_sample = sample
            candidates += 1
            print(f"[CANDIDATE] {stamp()} held_ms={held_text} text={result.recognized_text!r}")
        if result.candidate_cancel_reason is not None:
            discard_candidate(result.candidate_cancel_reason)

        fallback = (
            condition.result_fallback
            and result.result_type == "result"
            and result.prefix_matched
        )
        if not episode_event and (result.new_detection or fallback):
            episode_event = True
            candidate_sample = None
            events.append(sample)
            source = "result_fallback" if fallback else result.result_type
            print(f"[KWS EVENT] {stamp()} source={source} held_ms={held_text}")

    with wave.open(str(path), "rb") as reader:
        validate_wav(reader)
        while pcm := reader.readframes(FRAME_SAMPLES):
            frame = np.frombuffer(pcm, dtype="<i2").astype(np.int16, copy=False)
            frame_start = sample
            sample += frame.size
            started = time.perf_counter()
            vad_updates = vad.process_frame(frame) if vad is not None else ()
            processing_seconds += time.perf_counter() - started
            ended = None
            for update in vad_updates:
                if update.speech_started_sample is not None:
                    speech_start = update.speech_started_sample
                    print(f"[VAD START] {stamp()} speech_start={speech_start / SAMPLE_RATE:.4f}s")
                    if condition.rearm == "vad_pre_roll":
                        begin = max(last_boundary, speech_start - pre_roll)
                        print(f"[PRE-ROLL] samples=[{begin},{frame_start})" if begin < frame_start
                              else "[PRE-ROLL] samples=0")
                        for offset, previous in history:
                            if offset + previous.size > begin:
                                started = time.perf_counter()
                                detector.process_frame_debug(
                                    previous[max(0, begin - offset):],
                                    now=Fraction(offset + previous.size, SAMPLE_RATE),
                                    observation_sample=offset + previous.size, **options,
                                )
                                processing_seconds += time.perf_counter() - started
                if update.speech_ended is not None:
                    ended = update.speech_ended
                    print(
                        f"[VAD END] {stamp()} speech_end={ended.end_sample / SAMPLE_RATE:.4f}s "
                        f"valid={ended.valid} too_long={ended.too_long}"
                    )
                    if speech_start is not None:
                        speech_windows.append((speech_start, sample))
                    speech_start = None
            if condition.rearm != "result":
                detector.evaluate = speech_start is not None or ended is not None
            if pre_roll:
                history.append((frame_start, frame))
                keep_from = max(last_boundary, sample - pre_roll - 1024)
                while history and history[0][0] + history[0][1].size <= keep_from:
                    history.popleft()
            if condition.rearm == "vad_pre_roll" and not detector.evaluate:
                continue
            started = time.perf_counter()
            # Exact seconds keep a threshold edge from depending on float subtraction
            # between two large, absolute audio timestamps.
            result = detector.process_frame_debug(
                frame, now=Fraction(sample, SAMPLE_RATE), observation_sample=sample, **options
            )
            processing_seconds += time.perf_counter() - started
            report(result)
            if result.result_type == "result" and condition.rearm == "result":
                # Mirror kws-test: a prefix match in this episode rearms at Result.
                if episode_matched:
                    reason = "Result after an episode with a prefix match"
                    discard_candidate(reason)
                    started = time.perf_counter()
                    detector.reset()
                    processing_seconds += time.perf_counter() - started
                    resets += 1
                    rearms += 1
                    print(f"[RESET] {stamp()} reason={reason!r}")
                    print(f"[REARM] {stamp()} reason={reason!r}")
                    episode_event = False
                episode_matched = False
            if condition.rearm != "result" and ended is not None and ended.valid and not ended.too_long:
                reason = "normal Silero speech end"
                discard_candidate(reason)
                started = time.perf_counter()
                if condition.rearm == "vad_state":
                    detector.rearm(carried_prefix=latest_prefix)
                else:
                    detector.reset()
                    resets += 1
                    print(f"[RESET] {stamp()} reason={reason!r}")
                processing_seconds += time.perf_counter() - started
                detector.evaluate = False
                last_boundary = sample
                rearms += 1
                episode_matched = episode_event = False
                previous_partial = None
                print(f"[REARM] {stamp()} reason={reason!r}")
        started = time.perf_counter()
        final = detector.finalize_debug(now=Fraction(sample, SAMPLE_RATE), **options)
        processing_seconds += time.perf_counter() - started
        report(final)
        discard_candidate("end of WAV before confirmation")

    print(
        f"[SUMMARY {condition.name}] candidates={candidates} cancellations={cancellations} "
        f"events={len(events)} resets={resets} rearms={rearms} "
        f"processing_seconds={processing_seconds:.3f}"
    )
    if vad is not None:
        if speech_start is not None:
            speech_windows.append((speech_start, sample))
        counts = []
        for start, end in speech_windows:
            matching = [event for event in events if start < event <= end]
            count = len(matching)
            counts.append(count)
            delay = f"{(matching[0] - start) * 1000 / SAMPLE_RATE:.1f}" if matching else "n/a"
            print(
                f"[VAD TRIAL] samples=({start},{end}] events={count} "
                f"duplicates={max(0, count - 1)} first_event_from_vad_start_ms={delay}"
            )
        print(
            f"[VAD SCORE] duplicates={sum(max(0, count - 1) for count in counts)} "
            f"outside_speech={len(events) - sum(counts)}"
        )
    return events


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--legacy-hello-rocky", action="store_true", help="Replay historical Hello Rocky WAVs")
    parser.add_argument("--rearm-comparison", action="store_true", help="Compare Result and VAD rearming")
    parser.add_argument(
        "--labels", type=Path, help="Optional CSV of scoring windows (start_s,end_s,label)"
    )
    args = parser.parse_args(argv)
    try:
        print(f"[WAV] {wav_summary(args.wav)}")
        with wave.open(str(args.wav), "rb") as reader:
            duration = Fraction(reader.getnframes(), SAMPLE_RATE)
        trials = read_trials(args.labels, duration) if args.labels is not None else []
        phrase = LEGACY_ENGLISH_WAKE_PHRASE if args.legacy_hello_rocky else ENGLISH_WAKE_PHRASE
        print(f"[MODEL] {MODEL_PATH} grammar={[phrase, '[unk]']} match=prefix")
        conditions = REARM_CONDITIONS if args.rearm_comparison else CONDITIONS
        config = yaml.safe_load(CONFIG_PATH.read_text()) if args.rearm_comparison else None
        for condition in conditions:
            events = compare_condition(args.wav, condition, config, wake_phrase=phrase)
            if trials:
                report_scores(trials, events)
    except (EOFError, OSError, ValueError, RuntimeError, wave.Error) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
