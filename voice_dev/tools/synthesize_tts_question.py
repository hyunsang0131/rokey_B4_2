"""Synthesize one application-formatted question in the isolated Edge TTS environment."""

import argparse
import asyncio
import shutil
from pathlib import Path

from generate_tts_assets import generate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("text")
    args = parser.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        parser.error("ffmpeg is unavailable")
    asyncio.run(generate(args.text, args.destination, ffmpeg))


if __name__ == "__main__":
    main()
