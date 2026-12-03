"""로컬 .env의 API 키로 물 전달 안내 WAV를 생성하는 수동 시험."""
from pathlib import Path

from dotenv import dotenv_values
from openai import OpenAI


def main():
    project_root = Path(__file__).resolve().parent
    api_key = dotenv_values(project_root / ".env").get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("API 키를 찾을 수 없습니다.")

    output_path = project_root / "pour_water.wav"
    with OpenAI(api_key=api_key) as client:
        with client.audio.speech.with_streaming_response.create(
            model="gpt-4o-mini-tts",
            voice="coral",
            input="네, 물을 따르겠습니다.",
            instructions="친절하고 차분한 한국어 안내 음성",
            response_format="wav",
        ) as response:
            response.stream_to_file(output_path)

    print(f"음성 파일 생성 완료: {output_path}")


if __name__ == "__main__":
    main()
