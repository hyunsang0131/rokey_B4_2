"""Run the voice prototype through a temporary Pulse WebRTC echo canceller."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from aec_probe import echo_devices


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Physical Pulse microphone source")
    parser.add_argument("--sink", required=True, help="Physical Pulse speaker sink")
    parser.add_argument("--seconds", type=int, help="Stop the session after this many seconds")
    parser.add_argument("run_args", nargs=argparse.REMAINDER, help="Voice run options after --")
    args = parser.parse_args()
    options = args.run_args[1:] if args.run_args[:1] == ["--"] else args.run_args
    if any(option.split("=", 1)[0] in {"--input-name", "--device-index", "--tts-device"} for option in options):
        parser.error("Input and output are both assigned by the AEC route.")
    if args.seconds is not None and args.seconds <= 0:
        parser.error("--seconds must be positive")
    entrypoint = Path(__file__).resolve().parents[1] / "main.py"
    command = [sys.executable, "-u", str(entrypoint), "run", *options,
               "--input-name", "pulse", "--tts-device", "pulse"]
    if args.seconds is not None:
        command = ["timeout", "--foreground", "-s", "INT", str(args.seconds), *command]
    with echo_devices(args.source, args.sink) as (source, sink):
        print(f"[AEC ROUTE] input={source} output={sink}", flush=True)
        env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
        env.update(PULSE_SOURCE=source, PULSE_SINK=sink)
        try:
            return subprocess.run(command, env=env, check=False).returncode
        except KeyboardInterrupt:
            return 130


if __name__ == "__main__":
    sys.exit(main())
