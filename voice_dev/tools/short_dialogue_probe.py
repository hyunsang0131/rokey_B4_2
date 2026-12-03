"""Compare stored PCM locally. Transcripts from this tool cannot approve tasks."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tts_stop_diag import read_pcm
from whisper_stop_test import MODEL, Utterance, load_model, transcribe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON list with wav, label, start and end samples")
    args = parser.parse_args()
    model = load_model(MODEL)
    for case in json.loads(args.manifest.read_text()):
        start, end = case["start"], case["end"]
        pcm = read_pcm(Path(case["wav"]))
        if not 0 <= start < end <= pcm.size:
            parser.error(f"invalid sample range for {case['label']}")
        utterance = Utterance(pcm[start:end].astype("<i2", copy=False).tobytes(),
                              start, end, start, end, False)
        text, words, elapsed, segments = transcribe(model, utterance)
        print(json.dumps(dict(label=case["label"], start=start, end=end, text=text,
                              segments=segments, inference_seconds=elapsed,
                              eligible_for_approval=False), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
