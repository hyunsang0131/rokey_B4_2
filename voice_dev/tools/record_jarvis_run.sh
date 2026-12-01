#!/usr/bin/env bash
# Record a live, mock-only Jarvis session using the existing diagnostic outputs.
set -u
set -o pipefail
umask 077
# Let the foreground Python process finish its normal SIGINT cleanup.
trap ':' INT

project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd) || exit 1
extra=()
if (( $# > 0 )); then
    if (( $# != 1 )); then
        printf 'Usage: %s [mock-test-mode]\n' "$0" >&2
        exit 2
    fi
    extra=(--mock-test "$1")
fi
run_root=${JARVIS_RUN_ROOT:-"$project/voice_dev/test_runs"}
mkdir -p -- "$run_root" || exit 1
run_dir=$(mktemp -d "$run_root/jarvis-live.XXXXXXXX") || exit 1

{
    printf '[RUN DIR] %s\n' "$run_dir"
    printf '[RUN FILES] terminal=%s/run.log performance=%s/performance.jsonl audio=%s/audio/\n' \
        "$run_dir" "$run_dir" "$run_dir"
    printf '[RUN] Started %s. Mock tasks only. Type quit to finish saving the WAV.\n' "$(date -Is)"
    "$project/.venv/bin/python" -u "$project/voice_dev/main.py" run \
        --input-name "${JARVIS_INPUT_NAME:-C270}" --tts-device "${JARVIS_TTS_DEVICE:-pipewire}" --preflight \
        --enable-stop-detector --experimental-korean-stop \
        --enable-tts --tts-text-fallback --enable-llm --local-clarification --mock-workflow --debug \
        --capture-wav-dir "$run_dir/audio" --performance-log "$run_dir/performance.jsonl" "${extra[@]}"
} 2>&1 | tee -i -- "$run_dir/run.log"
statuses=("${PIPESTATUS[@]}")
printf '[RUN DIR] %s\n' "$run_dir"
if (( statuses[1] != 0 )); then
    printf '[RUN ERROR] Terminal log could not be fully saved.\n' >&2
    exit "${statuses[1]}"
fi
{
    printf '[RUN DIR] %s\n' "$run_dir"
    printf '[RUN] Exit status %s.\n' "${statuses[0]}"
} >> "$run_dir/run.log" || exit 1
printf '[RUN] Exit status %s.\n' "${statuses[0]}"
if ! python3 "$project/voice_dev/tools/summarize_jarvis_run.py" "$run_dir"; then
    printf '[RUN WARNING] Summary unavailable; inspect run.log.\n' >&2
fi
exit "${statuses[0]}"
