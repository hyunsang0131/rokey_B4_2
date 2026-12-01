"""Write a text-free metrics summary for a recorded Jarvis run."""
import json
from pathlib import Path
import re
import statistics
import sys
import wave


def mock_test_result(lines):
    mode = next((match.group(1) for line in lines
                 if (match := re.match(r"^\[MOCK TEST\] mode=(\S+) ", line))), None)
    if mode is None:
        return None
    marker = f"[MOCK TEST ATTEMPT] mode={mode} "
    if not any(line.startswith(marker) for line in lines):
        return dict(mode=mode, status="미시험")
    first = next(i for i, line in enumerate(lines) if line.startswith(marker))
    trace = lines[first+1:]
    def saw(text):
        return any(text in line for line in trace)
    started = {}
    meal_completed = False
    released = False
    restarted = False
    for line in trace:
        if "[STOP CONTROL] Mock release source=voice" in line:
            released = True
        if not line.startswith("[MOCK TASK] {"):
            continue
        try:
            event = json.loads(line.removeprefix("[MOCK TASK] "))
        except ValueError:
            continue
        command_id = event.get("command_id")
        if event.get("event") == "STARTED":
            started[command_id] = event.get("intent")
            restarted |= released
        elif event.get("event") == "COMPLETED" and started.get(command_id) == "SET_TABLE":
            meal_completed = True
    mock_started = bool(started)
    full_stop = saw("[STOP EVENT] type=STOP ")
    tts_id = next((re.search(r"request=(\S+)", line).group(1)
                   for line in trace if "[TTS REQUEST] notice=MOCK_TEST_TTS " in line), None)
    cancelled = tts_id is not None and any(
        "status=cancelled" in line and f"request={tts_id} " in line for line in trace
    )
    quiet = saw("[TTS STOP]") and not saw("playback_or_tail=True")
    success = {
        "meal": meal_completed,
        "pour-stop": any("[STOP EVENT] type=STOP_POUR " in line and "operation=POURING" in line for line in trace),
        "quiet-stop": full_stop and quiet,
        "tts-stop": full_stop and cancelled,
        "latched": saw("[MOCK TEST BLOCKED INPUT]") and not mock_started,
        "release": restarted,
        "short-reply": saw("[SHORT DIALOGUE TRACE]") and not mock_started,
    }[mode]
    return dict(mode=mode, status="성공" if success else "실패", basis="operator_marked_attempt")


def voice_latencies(lines):
    turns, requests, rows = {}, {}, []
    for line in lines:
        fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
        session = fields.get("session")
        request = fields.get("request")
        if line.startswith("[VOICE LATENCY]"):
            turns[session] = {key: float(fields[key]) for key in (
                "voice_end_estimate_monotonic", "vad_monotonic", "vad_wait_estimate_s",
            )}
        elif line.startswith("[VOICE STAGE]") and session in turns:
            turns[session][fields["stage"]] = float(fields["monotonic"])
        elif line.startswith("[TTS REQUEST]") and session in turns:
            requests[request] = dict(turns.pop(session), session=session, request=request,
                                     tts_request=float(fields["monotonic"]))
        elif line.startswith("[TTS PLAYBACK] status=timing") and request in requests:
            if "first_callback_monotonic_ms" not in fields:
                continue
            row = requests.pop(request)
            first = float(fields["first_callback_monotonic_ms"].rstrip("'\"")) / 1000
            row["tts_first_buffer"] = first
            if "first_dac_estimate_monotonic_ms" in fields:
                row["tts_first_dac_estimate"] = float(fields["first_dac_estimate_monotonic_ms"].rstrip("'\"")) / 1000
            row["voice_end_to_first_buffer_estimate_s"] = first - row["voice_end_estimate_monotonic"]
            if "first_voice_estimate_monotonic_ms" in fields:
                row["tts_first_voice_estimate"] = float(fields["first_voice_estimate_monotonic_ms"].rstrip("'\"")) / 1000
                row["voice_end_to_first_voice_estimate_s"] = (
                    row["tts_first_voice_estimate"] - row["voice_end_estimate_monotonic"]
                )
            rows.append(row)
    return rows


def summarize(folder):
    lines = (folder / "run.log").read_text(errors="replace").splitlines()
    perf_path = folder / "performance.jsonl"
    performance = []
    damaged = 0
    if perf_path.is_file():
        for line in perf_path.read_text(errors="replace").splitlines():
            try:
                performance.append(json.loads(line))
            except ValueError:
                damaged += 1
    metrics = {}
    for field in ("stt_api_call_seconds", "llm_api_call_seconds", "worker_queue_wait_seconds",
                  "llm_queue_wait_seconds", "command_validation_seconds"):
        values = [event[field] for event in performance
                  if event.get("event") not in {"local_clarification_complete", "local_transcript_guard_complete"}
                  and isinstance(event.get(field), (float, int))]
        if values:
            metrics[field] = {"count": len(values), "median": statistics.median(values), "max": max(values)}

    opened = {}
    tts_start = []
    for line in lines:
        match = re.search(r"^\[TTS PLAYBACK\] status=(opening|started).*? request=(\S+).*? monotonic=([\d.]+)", line)
        if match:
            status, request, at = match.groups()
            if status == "opening":
                opened[request] = float(at)
            elif request in opened:
                tts_start.append(float(at) - opened.pop(request))
    if tts_start:
        metrics["tts_open_to_start_seconds"] = dict(count=len(tts_start),
                                                   median=statistics.median(tts_start), max=max(tts_start))

    mic = folder / "audio/mic.wav"
    seconds = None
    if mic.is_file():
        try:
            with wave.open(str(mic), "rb") as wav:
                seconds = wav.getnframes() / wav.getframerate()
        except (wave.Error, EOFError):
            pass
    count = lambda prefix: sum(line.startswith(prefix) for line in lines)
    counters = {name: max((int(value) for line in lines
                           for value in re.findall(rf"\b{name}=(\d+)", line)), default=None)
                for name in ("input_overflow", "queue_overflow", "gap_samples", "writer_dropped_samples", "stop_writer_dropped_samples")}
    return dict(voice_to_tts=voice_latencies(lines), mock_test=mock_test_result(lines), audio_seconds=seconds, wake_events=count("[KWS EVENT]"),
                reply_ready=count("[VOICE INPUT] 답변 가능"),
                stt_submitted=sum(event.get("event") == "stt_request" for event in performance),
                local_clarifications=sum(e.get("event") == "local_clarification_complete" for e in performance),
                stop_events=count("[STOP EVENT] type="),
                mock_started=count('[MOCK TASK] {"event": "STARTED"'),
                mock_completed=count('[MOCK TASK] {"event": "COMPLETED"'),
                mock_interrupted=count('[MOCK TASK] {"event": "INTERRUPTED"'),
                mock_unfinished=count('[MOCK TASK] {"event": "UNFINISHED_AT_EXIT"'),
                stop_pour_events=count("[STOP EVENT] type=STOP_POUR "),
                mock_releases=count("[STOP CONTROL] Mock release"),
                gpt_requests=sum(e.get("event") == "llm_request" for e in performance),
                tts_failures=count("[TTS PLAYBACK] status=failed"), audio_counters=counters,
                invalid_performance_rows=damaged, latency=metrics)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    data = summarize(folder)
    with (folder / "summary.json").open("x") as output:
        json.dump(data, output, indent=2)
        output.write("\n")
    print(f"[RUN SUMMARY] {folder / 'summary.json'}")
    print(json.dumps(data))
