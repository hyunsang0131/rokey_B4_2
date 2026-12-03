"""Generate local Korean announcement WAVs using Edge TTS and FFmpeg."""

import argparse
import asyncio
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

VOICE = "ko-KR-SunHiNeural"
SAMPLE_RATE = 24_000
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "assets" / "tts"
ANNOUNCEMENTS = {
    "wake.wav": "네, 말씀하세요.",
    "accepted.wav": "네, 진행하겠습니다.",
    "pour_water.wav": "네, 물을 따르겠습니다.",
    "bring_cup.wav": "네, 컵을 가져다드리겠습니다.",
    "retry.wav": "다시 말씀해 주세요.",
    "unsupported.wav": "해당 작업은 수행할 수 없습니다.",
    "stop.wav": "모든 작업을 정지했습니다.",
    "stop_pour.wav": "음료 따르기를 중단했습니다.",
    "release.wav": "정지 상태가 해제되었습니다.",
    "complete.wav": "요청하신 작업을 완료했습니다.",
    "error.wav": "오류가 발생했습니다.",
    "meal_1.wav": "네, 한 명의 식사를 준비하겠습니다.",
    "meal_2.wav": "네, 두 명의 식사를 준비하겠습니다.",
    "meal_3.wav": "네, 세 명의 식사를 준비하겠습니다.",
    "meal_4.wav": "네, 네 명의 식사를 준비하겠습니다.",
    "set_seats.wav": "네, 지정하신 자리를 준비하겠습니다.",
    "ask_meal_count.wav": "몇 명 준비할까요?",
    "ask_people_or_seats.wav": "몇 명 또는 몇 번 자리를 준비할까요?",
    "people_limit.wav": "식사 준비는 네 명까지 가능합니다.",
    "meal_complete.wav": "식사 준비가 완료되었습니다.",
    "bring_plate.wav": "네, 접시를 가져다드리겠습니다.",
    "clear_plate.wav": "네, 접시를 치우겠습니다.",
    "deliver_to_seat_1.wav": "네, 일 번 자리로 가져다 드리겠습니다.",
    "deliver_to_seat_2.wav": "네, 이 번 자리로 가져다 드리겠습니다.",
    "deliver_to_seat_3.wav": "네, 삼 번 자리로 가져다 드리겠습니다.",
    "ask_delivery_object.wav": "어떤 물건을 가져다 드릴까요?",
    "ask_tissue_delivery_seat.wav": "몇 번 자리에 가져다 드릴까요?",
    "ask_water_delivery_seat.wav": "몇 번 자리에 드릴까요?",
    "ask_seat.wav": "몇 번 자리에 따라 드릴까요?",
    "ask_level.wav": "어느 정도까지 따라 드릴까요?",
    "confirm_pour.wav": "요청하신 수위까지 따를까요?",
    "seat_limit.wav": "자리 번호는 1번부터 4번까지 가능합니다.",
    "single_seat.wav": "한 번에 한 자리씩 요청해 주세요.",
    "pour_complete.wav": "음료 따르기가 완료되었습니다.",
    "confirm_meal_complete.wav": "모든 분이 식사를 마치셨나요?",
    "clear_table.wav": "네, 식탁을 정리하겠습니다.",
    "clear_hold.wav": "식탁 정리를 보류하겠습니다.",
    "clear_complete.wav": "식탁 정리가 완료되었습니다.",
    "clarify_request.wav": "조금 더 구체적으로 말씀해 주세요.",
    "cancelled.wav": "요청을 취소했습니다.",
    "timeout.wav": "응답이 없어 요청을 취소했습니다.",
    "task_failed.wav": "요청하신 작업을 완료하지 못했습니다.",
    "busy.wav": "현재 다른 작업을 진행 중입니다.",
    "stopped.wav": "현재 정지 상태입니다.",
    "multiple_intents.wav": "한 가지 작업씩 요청해 주세요.",
    "stop_requested.wav": "정지 요청을 전달했습니다.",
    "release_failed.wav": "정지 상태를 해제할 수 없습니다.",
    "confirmation_denied.wav": "요청하신 작업을 진행하지 않겠습니다.",
    "no_active_task.wav": "취소할 작업이 없습니다.",
    "stt_error.wav": "음성을 인식하지 못했습니다.",
    "llm_error.wav": "명령을 분석하지 못했습니다.",
}


def validate_wav(path: Path) -> float:
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(),
                audio.getcomptype()) != (1, 2, SAMPLE_RATE, "NONE"):
            raise ValueError("Expected 24 kHz mono PCM16 WAV")
        frames = audio.getnframes()
        if not frames or len(audio.readframes(frames)) != frames * 2:
            raise ValueError("WAV audio data is empty or truncated")
        return frames / SAMPLE_RATE


async def generate(text: str, destination: Path, ffmpeg: str) -> float:
    from edge_tts import Communicate

    if not text.strip():
        raise ValueError("Announcement text is empty")
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        mp3 = Path(directory) / "speech.mp3"
        wav = Path(directory) / "speech.wav"
        await Communicate(text, VOICE).save(str(mp3))
        if mp3.stat().st_size == 0:
            raise ValueError("Edge TTS returned an empty MP3")
        subprocess.run(
            [ffmpeg, "-nostdin", "-v", "error", "-i", str(mp3), "-vn",
             "-c:a", "pcm_s16le", "-ar", str(SAMPLE_RATE), "-ac", "1", str(wav)],
            check=True, capture_output=True, text=True,
        )
        seconds = validate_wav(wav)
        wav.replace(destination)
        return seconds


async def run(force: bool, filenames: list[str]) -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    failed = False
    for filename in filenames:
        path = OUTPUT_DIR / filename
        try:
            if path.exists() and not force:
                seconds = validate_wav(path)
                status = "kept"
            else:
                if ffmpeg is None:
                    raise RuntimeError("ffmpeg is required to generate WAV assets")
                seconds = await generate(ANNOUNCEMENTS[filename], path, ffmpeg)
                status = "generated"
            print(f"{status} {filename} {seconds:.3f}s {path.stat().st_size} bytes", flush=True)
        except Exception as exc:
            failed = True
            detail = exc.stderr.strip() if isinstance(exc, subprocess.CalledProcessError) else str(exc)
            print(f"failed {filename}: {detail or type(exc).__name__}", file=sys.stderr, flush=True)
    return int(failed)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Regenerate existing WAV files")
    parser.add_argument(
        "--only", action="append", choices=ANNOUNCEMENTS, metavar="FILENAME",
        help="Process just this asset (repeat to select multiple filenames)",
    )
    args = parser.parse_args()
    filenames = list(dict.fromkeys(args.only or ANNOUNCEMENTS))
    return asyncio.run(run(args.force, filenames))


if __name__ == "__main__":
    raise SystemExit(main())
