"""Private local process protocol for the experimental Whisper STOP decoder."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import select
import struct
import subprocess
import sys
from types import SimpleNamespace

from whisper_stop_test import Word, load_model, transcribe


class LocalWhisperProcess:
    def __init__(self, model_path):
        project = Path(__file__).resolve().parents[2]
        python = project / ".venv-opt3/bin/python"
        self.process = subprocess.Popen(
            [str(python), "-m", "voice_core.whisper_stop_process", str(model_path)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            cwd=project / "voice_dev", env=dict(os.environ, HF_HUB_OFFLINE="1"),
        )
        try:
            if not select.select([self.process.stdout], [], [], 30)[0]:
                raise RuntimeError("experimental Whisper STOP model initialization timed out")
            if self.process.stdout.readline() != b"ready\n":
                raise RuntimeError("experimental Whisper STOP model failed to initialize")
        except BaseException:
            self.close()
            self.process.stdin.close()
            self.process.stdout.close()
            raise

    def decode(self, utterance):
        self.process.stdin.write(struct.pack("<I", len(utterance.pcm)))
        self.process.stdin.write(utterance.pcm)
        self.process.stdin.flush()
        payload = self.process.stdout.readline()
        if not payload:
            raise RuntimeError("experimental Whisper STOP decoder exited")
        text, words, elapsed, segments = json.loads(payload)
        return text, [Word(**word) for word in words], elapsed, segments

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)


def serve(model_path):
    model = load_model(model_path)
    # Warm up CTranslate2 kernels before signaling readiness so the first emergency STOP is fast.
    transcribe(model, SimpleNamespace(pcm=bytes(16000)))
    print("ready", flush=True)
    while header := sys.stdin.buffer.read(4):
        size, = struct.unpack("<I", header)
        pcm = sys.stdin.buffer.read(size)
        if len(pcm) != size:
            raise ValueError("truncated experimental STOP PCM")
        text, words, elapsed, segments = transcribe(model, SimpleNamespace(pcm=pcm))
        print(json.dumps((text, [asdict(word) for word in words], elapsed, segments),
                         ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        serve(Path(sys.argv[1]))
    except KeyboardInterrupt:
        pass
