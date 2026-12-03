"""Local PCM replay benchmark for Vosk and sherpa-onnx KWS."""

from __future__ import annotations

import argparse
import csv
import json
import math
import resource
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import yaml

from kws_wav_test import CONFIG_PATH, FRAME_SAMPLES, MODEL_PATH, make_diagnostic_vad, read_trials
from voice_core.stop_audio import StopAudioPipeline
from voice_core.stop_detector import StopDetector, StopEventType
from voice_core.wake_detector import LEGACY_ENGLISH_WAKE_PHRASE, WakeWordDetector
from voice_core.wav_diagnostics import SAMPLE_RATE, validate_wav, wav_summary


SHERPA_MODEL = Path("/data/models/sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20")
# Keep the original keyword for comparisons against the OPT 2 recordings and models.
KEYWORDS = {"wake": LEGACY_ENGLISH_WAKE_PHRASE, "stop": "stop", "enough": "enough"}
LABEL_HEADER = "start_s,end_s,window_end_s,label,state"


@dataclass(frozen=True)
class SherpaSettings:
    keywords_threshold: float = 0.25
    keywords_score: float = 1.0
    num_trailing_blanks: int = 1
    max_active_paths: int = 4
    tail_padding_ms: int = 0
    keyword_overrides: tuple[tuple[str, float, float], ...] = ()

    def __post_init__(self):
        def check(score, threshold):
            if not (math.isfinite(score) and score > 0 and 0 <= threshold <= 1):
                raise ValueError("Use a finite positive score and a threshold in [0, 1]")

        check(self.keywords_score, self.keywords_threshold)
        if self.num_trailing_blanks < 0 or self.max_active_paths < 1 or self.tail_padding_ms < 0:
            raise ValueError("Use nonnegative blanks/padding and at least one active path")
        seen = set()
        for alias, score, threshold in self.keyword_overrides:
            if alias not in KEYWORDS or alias in seen:
                raise ValueError(f"Unknown or repeated keyword override: {alias!r}")
            seen.add(alias)
            check(score, threshold)
            if threshold == 0:
                raise ValueError("Keyword-specific threshold must be positive; sherpa treats #0 as default")

    def api_options(self) -> dict:
        return {
            "keywords_threshold": self.keywords_threshold, "keywords_score": self.keywords_score,
            "num_trailing_blanks": self.num_trailing_blanks, "max_active_paths": self.max_active_paths,
        }


def keyword_override(value: str) -> tuple[str, float, float]:
    try:
        alias, score, threshold = value.split(":")
        return alias, float(score), float(threshold)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected KEYWORD:SCORE:THRESHOLD") from exc


@dataclass(frozen=True)
class Label:
    start: Fraction
    end: Fraction | None
    window_end: Fraction
    keyword: str
    state: str = "IDLE"


def read_labels(path: Path, duration: Fraction) -> list[Label]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames == ["start_s", "end_s", "label"]:
            # Legacy STOP/KWS annotations are scoring windows without a speech end.
            positive = "stop" if any(row["label"] == "stop" for row in reader) else "wake"
            return [
                Label(row.start, None, row.end, row.label)
                for row in read_trials(path, duration, positive)
            ]
        if reader.fieldnames != LABEL_HEADER.split(","):
            raise ValueError(f"Expected CSV header {LABEL_HEADER}")
        labels = []
        previous = Fraction(0)
        for row in reader:
            try:
                start, end, window_end = (
                    Fraction(row[key]) for key in ("start_s", "end_s", "window_end_s")
                )
            except (TypeError, ValueError, ZeroDivisionError) as exc:
                raise ValueError(f"Invalid timestamp on CSV line {reader.line_num}") from exc
            keyword, state = row["label"], row["state"]
            if (
                None in row or not previous <= start < end <= window_end <= duration
                or keyword not in (*KEYWORDS, "negative")
                or state not in {"IDLE", "POURING", "STOPPED"}
            ):
                raise ValueError(f"Invalid or overlapping annotation on CSV line {reader.line_num}")
            labels.append(Label(start, end, window_end, keyword, state))
            previous = window_end
    if not labels:
        raise ValueError("Label CSV has no trials")
    return labels


def token_lines(model_dir: Path, settings: SherpaSettings = SherpaSettings()) -> list[str]:
    """Convert exact English lexicon entries from the official zh-en bundle."""
    lexicon = {}
    for line in (model_dir / "en.phone").read_text(encoding="utf-8").splitlines():
        word, *phones = line.split()
        lexicon[word] = phones
    tokens = {
        line.split()[0] for line in (model_dir / "tokens.txt").read_text(encoding="utf-8").splitlines()
    }
    lines = []
    overrides = {alias: (score, threshold) for alias, score, threshold in settings.keyword_overrides}
    for alias, phrase in KEYWORDS.items():
        phones = []
        for word in phrase.upper().split():
            if not lexicon.get(word):
                raise ValueError(f"Official en.phone lacks {word!r} for {phrase!r}")
            phones.extend(lexicon[word])
        missing = set(phones) - tokens
        if missing:
            raise ValueError(f"Missing model tokens for {phrase!r}: {sorted(missing)}")
        override = overrides.get(alias)
        modifiers = f" :{override[0]} #{override[1]}" if override is not None else ""
        lines.append(f"{' '.join(phones)}{modifiers} @{alias}")
    return lines


class SherpaReplay:
    sample_rate = SAMPLE_RATE

    def __init__(self, model_dir: Path, precision: str, settings: SherpaSettings = SherpaSettings()) -> None:
        from sherpa_onnx import KeywordSpotter

        suffix = ".int8" if precision == "int8" else ""
        models = {
            part: model_dir / f"{part}-epoch-13-avg-2-chunk-16-left-64"
            for part in ("encoder", "decoder", "joiner")
        }
        # The official INT8 recipe uses the FP32 decoder.
        files = {
            part: Path(f"{stem}{suffix if part != 'decoder' else ''}.onnx")
            for part, stem in models.items()
        }
        for path in files.values():
            if not path.is_file():
                raise FileNotFoundError(path)
        # The constructor consumes the keyword file synchronously.
        with tempfile.TemporaryDirectory(prefix="rokey-opt2-") as directory:
            keywords = Path(directory) / "keywords.txt"
            keywords.write_text("\n".join(token_lines(model_dir, settings)) + "\n", encoding="utf-8")
            self.spotter = KeywordSpotter(
                **{part: str(path) for part, path in files.items()},
                tokens=str(model_dir / "tokens.txt"), keywords_file=str(keywords),
                num_threads=1, provider="cpu", **settings.api_options(),
            )
            self.settings = settings
            self.diagnostics = []
            self.reset()

    def reset(self, sample_cursor=None):
        self.stream = self.spotter.create_stream()

    def _decode(self, now, source):
        hits = []
        while self.spotter.is_ready(self.stream):
            self.spotter.decode_stream(self.stream)
            # 2.0.3 consumes the result on read. The wrapper's tokens() and
            # timestamps() each read it again, so take one native snapshot.
            result = self.spotter.keyword_spotter.get_result(self.stream)
            keyword = result.keyword.strip()
            if keyword:
                if keyword not in KEYWORDS:
                    raise ValueError(f"Unregistered sherpa keyword: {keyword!r}")
                hits.append(keyword)
                self.diagnostics.append({
                    "keyword": keyword, "observed_s": float(now), "source": source,
                    "tokens": result.tokens, "decoder_token_times_s": result.timestamps,
                })
                self.spotter.reset_stream(self.stream)
        return hits

    def process_frame(self, frame, operation_context, now, sample_index):
        self.stream.accept_waveform(SAMPLE_RATE, frame.astype(np.float32) / 32768.0)
        return self._decode(now, "stream")

    def finalize(self, operation_context, now, *, vad_end=False):
        if not vad_end and self.settings.tail_padding_ms:
            self.stream.accept_waveform(
                SAMPLE_RATE, np.zeros(SAMPLE_RATE * self.settings.tail_padding_ms // 1000,
                                      dtype=np.float32)
            )
        self.stream.input_finished()
        return self._decode(now, "vad_end" if vad_end else "eof")


class VoskReplay:
    sample_rate = SAMPLE_RATE

    def __init__(self, config: dict) -> None:
        settings = config["wake"]["english"]
        self.wake = WakeWordDetector(
            settings["model_path"], wake_phrase=KEYWORDS["wake"],
            grammar=[KEYWORDS["wake"], "[unk]"],
        )
        self.stop = StopDetector(
            MODEL_PATH, model_language="en", detection_mode="stable",
            stability_ms=200, repeat_count=1,
        )
        self.episode_matched = False

    def reset(self, sample_cursor=None):
        self.wake.reset()
        self.stop.reset(sample_cursor=sample_cursor)
        self.episode_matched = False

    @staticmethod
    def _stop_hits(update):
        if update.event is None:
            return []
        return ["stop" if update.event.event_type == StopEventType.STOP else "enough"]

    def process_frame(self, frame, operation_context, now, sample_index):
        wake = self.wake.process_frame_debug(
            frame, detection_mode="stable", stability_ms=300, match_mode="prefix",
            now=now, observation_sample=sample_index + frame.size,
        )
        self.episode_matched |= wake.matched
        if wake.result_type == "result":
            if self.episode_matched:
                self.wake.reset()
            self.episode_matched = False
        stop = self.stop.process_frame(frame, operation_context, now, sample_index)
        return (["wake"] if wake.new_detection else []) + self._stop_hits(stop)

    def finalize(self, operation_context, now, *, vad_end=False):
        return self._stop_hits(self.stop.finalize(operation_context, now, vad_end=vad_end))


def replay(wav: Path, engine: str, model_dir: Path, vad_enabled: bool,
           settings: SherpaSettings = SherpaSettings()) -> dict:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    started = time.perf_counter()
    adapter = VoskReplay(config) if engine == "vosk" else SherpaReplay(model_dir, engine, settings)
    pipeline = StopAudioPipeline(
        adapter, vad=make_diagnostic_vad(config) if vad_enabled else None,
        pre_roll_ms=int(config["stop"]["pre_roll_ms"]),
    )
    initialization = time.perf_counter() - started
    events = []
    vad_spans = []
    sample = 0
    cpu_start = time.process_time()
    wall_start = time.perf_counter()
    with wave.open(str(wav), "rb") as reader:
        validate_wav(reader)
        while pcm := reader.readframes(FRAME_SAMPLES):
            frame = np.frombuffer(pcm, dtype="<i2").astype(np.int16, copy=False)
            end = sample + frame.size
            # Evaluate Enough as a raw hit first. State gating happens in scoring.
            batch = pipeline.process_frame(frame, "POURING", sample, now=Fraction(end, SAMPLE_RATE))
            if batch.speech_started_sample is not None:
                vad_spans.append({
                    "speech_start_sample": batch.speech_started_sample,
                    "feed_start_sample": batch.pre_roll_start_sample,
                    "opened_at_sample": end,
                })
            if batch.speech_ended_sample is not None and vad_spans:
                vad_spans[-1].update(
                    speech_end_sample=batch.speech_ended_sample, feed_end_sample=end
                )
            events.extend((keyword, end) for hits in batch.stop_updates for keyword in hits)
            sample = end
        if sample != reader.getnframes():
            raise ValueError(f"Truncated WAV data: {wav}")
    if sample and (not vad_enabled or pipeline.speech_active):
        hits = adapter.finalize("POURING", Fraction(sample, SAMPLE_RATE))
        events.extend((keyword, sample) for keyword in hits)
    duration = sample / SAMPLE_RATE
    if vad_spans and "feed_end_sample" not in vad_spans[-1]:
        vad_spans[-1]["feed_end_sample"] = sample
    return {
        "engine": engine, "vad": vad_enabled, "duration_s": duration,
        "events": events, "initialization_s": initialization,
        "vad_spans": vad_spans,
        "sherpa_settings": (
            settings.api_options() | {"tail_padding_ms": settings.tail_padding_ms,
                                      "keyword_overrides": settings.keyword_overrides}
            if engine != "vosk" else None
        ),
        "sherpa_diagnostics": adapter.diagnostics if engine != "vosk" else [],
        "cpu_s": time.process_time() - cpu_start,
        "wall_realtime_factor": (time.perf_counter() - wall_start) / duration if duration else None,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }


def label_at(labels: list[Label], sample: int) -> Label | None:
    stamp = Fraction(sample, SAMPLE_RATE)
    for label in labels:
        # Preserve the legacy end-inclusive window convention.
        if label.start < stamp <= label.window_end:
            return label
    return next((label for label in labels if label.end is not None and label.start == stamp), None)


def apply_state(events: list, labels: list[Label]) -> list:
    permitted = [
        (keyword, sample) for keyword, sample in events
        if keyword != "enough" or (
            (label := label_at(labels, sample)) is not None and label.state == "POURING"
        )
    ]
    stop_samples = {sample for keyword, sample in permitted if keyword in {"stop", "enough"}}
    return [
        (keyword, sample) for keyword, sample in permitted
        if keyword != "wake" or sample not in stop_samples
    ]


def score(events: list, labels: list[Label], *, state_policy: bool,
          keywords=KEYWORDS) -> dict:
    scores = {}
    for keyword in keywords:
        positives = detected = false = duplicates = outside = 0
        negative_seconds = Fraction()
        onset, ending = [], []
        matched = {}
        for name, sample in events:
            if name != keyword:
                continue
            trial = label_at(labels, sample)
            if trial is None:
                outside += 1
            else:
                matched.setdefault(trial, []).append(Fraction(sample, SAMPLE_RATE))
        for trial in labels:
            hits = matched.get(trial, [])
            positive = trial.keyword == keyword and (
                not state_policy or keyword != "enough" or trial.state == "POURING"
            )
            if not positive:
                negative_seconds += trial.window_end - trial.start
                false += len(hits)
                continue
            positives += 1
            if hits:
                detected += 1
                duplicates += len(hits) - 1
                if trial.end is not None:
                    first = min(hits)
                    onset.append(float(first - trial.start) * 1000)
                    ending.append(float(first - trial.end) * 1000)
        scores[keyword] = {
            "actual_utterances": sum(trial.keyword == keyword for trial in labels),
            "expected_events": positives, "detected": detected, "missed": positives - detected,
            "miss_rate": (positives - detected) / positives if positives else None,
            "false_events": false, "false_per_labeled_negative_hour":
                float(false * 3600 / negative_seconds) if negative_seconds else None,
            "duplicates": duplicates, "unlabelled_events": outside,
            "start_latency_ms": percentiles(onset), "end_latency_ms": percentiles(ending),
        }
    return scores


def percentiles(values: list[float]) -> dict | None:
    if not values:
        return None
    median, p95 = np.percentile(values, (50, 95))
    return {"median": float(median), "p95": float(p95), "count": len(values)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path, nargs="?")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--score-keywords", nargs="+", choices=tuple(KEYWORDS),
                        default=list(KEYWORDS), help="Limit scoring to keywords covered by the labels")
    parser.add_argument("--model-dir", type=Path, default=SHERPA_MODEL)
    parser.add_argument("--engine", nargs="+", choices=("vosk", "fp32", "int8"),
                        default=["vosk", "fp32", "int8"])
    parser.add_argument("--vad", choices=("on", "off", "both"), default="both")
    parser.add_argument("--verify-model", action="store_true")
    parser.add_argument("--keywords-threshold", type=float, default=0.25)
    parser.add_argument("--keywords-score", type=float, default=1)
    parser.add_argument("--num-trailing-blanks", type=int, default=1)
    parser.add_argument("--max-active-paths", type=int, default=4)
    parser.add_argument("--tail-padding-ms", type=int, default=0,
                        help="Diagnostic sherpa EOF silence. Keep 0 for latency comparisons.")
    parser.add_argument("--keyword-override", action="append", default=[], type=keyword_override,
                        metavar="KEYWORD:SCORE:THRESHOLD")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        settings = SherpaSettings(
            args.keywords_threshold, args.keywords_score, args.num_trailing_blanks,
            args.max_active_paths, args.tail_padding_ms, tuple(args.keyword_override),
        )
        if args.verify_model:
            print("\n".join(token_lines(args.model_dir, settings)))
            for engine in args.engine:
                if engine != "vosk":
                    SherpaReplay(args.model_dir, engine, settings)
                    print(f"{engine}: keyword stream initialized")
            return 0
        if args.wav is None:
            parser.error("a WAV is required unless --verify-model is used")
        if args.worker:
            print(json.dumps(replay(args.wav, args.engine[0], args.model_dir, args.vad == "on", settings)))
            return 0
        print(f"[WAV] {wav_summary(args.wav)}", file=sys.stderr)
        with wave.open(str(args.wav), "rb") as reader:
            duration = Fraction(reader.getnframes(), SAMPLE_RATE)
        labels = read_labels(args.labels, duration) if args.labels else []
        runs = []
        for engine in args.engine:
            for vad in (("on", "off") if args.vad == "both" else (args.vad,)):
                # Fresh processes isolate decoder state and RSS high-water marks.
                command = [
                    sys.executable, str(Path(__file__).resolve()), str(args.wav),
                    "--worker", "--engine", engine, "--vad", vad, "--model-dir", str(args.model_dir),
                ]
                for name, value in settings.api_options().items():
                    command.extend((f"--{name.replace('_', '-')}", str(value)))
                command.extend(("--tail-padding-ms", str(settings.tail_padding_ms)))
                for alias, score_value, threshold in settings.keyword_overrides:
                    command.extend(("--keyword-override", f"{alias}:{score_value}:{threshold}"))
                result = json.loads(subprocess.check_output(command, text=True))
                raw = result.pop("events")
                policy = apply_state(raw, labels)
                result["events"] = {
                    "raw": event_rows(raw),
                    "state_policy": event_rows(policy, labels),
                }
                result["event_counts"] = {
                    kind: {word: sum(row["keyword"] == word for row in rows) for word in KEYWORDS}
                    for kind, rows in result["events"].items()
                }
                if labels:
                    result["scores"] = {
                        "raw": score(raw, labels, state_policy=False, keywords=args.score_keywords),
                        "state_policy": score(policy, labels, state_policy=True,
                                              keywords=args.score_keywords),
                    }
                runs.append(result)
        print(json.dumps(runs, indent=2))
    except (OSError, RuntimeError, ValueError, EOFError, wave.Error, ImportError,
            subprocess.CalledProcessError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    return 0


def event_rows(events: list, labels: list[Label] | None = None) -> list[dict]:
    rows = []
    for keyword, sample in events:
        row = {"keyword": keyword, "sample": sample, "audio_s": sample / SAMPLE_RATE}
        if labels is not None:
            label = label_at(labels, sample)
            state = label.state if label is not None else "IDLE"
            action = {"wake": "WAKE", "stop": "STOP", "enough": "STOP_POUR"}[keyword]
            row.update(state=state, action="RELEASE_REQUEST"
                       if keyword == "wake" and state == "STOPPED" else action)
        rows.append(row)
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
