"""Local recovery for short, indistinct pronunciations of 자비스."""

import json
from pathlib import Path

from vosk import KaldiRecognizer, Model

JARVIS_PRONUNCIATIONS = frozenset({
    '자비스', '차비스', '하비스', '짜비스', '사비스', '자비쓰', '쟈비스',
    '쟈비쓰', '샤비스', '자비즈', '차비쓰', '하비쓰', '샤비쓰',
})
MAX_AUDIO_SECONDS = 2.4


def is_jarvis_pronunciation(text):
    return ''.join(text.split()) in JARVIS_PRONUNCIATIONS


class JarvisRecovery:
    def __init__(self, korean_model, english_model_path, sample_rate=16000):
        self.korean_model = korean_model
        self.sample_rate = sample_rate
        self.english_model = Model(str(english_model_path)) if Path(english_model_path).is_dir() else None
        self.korean_grammar = json.dumps([
            word for word in sorted(JARVIS_PRONUNCIATIONS)
            if korean_model.vosk_model_find_word(word) >= 0
        ], ensure_ascii=False)

    def matches(self, pcm):
        if self.english_model is None or not pcm or len(pcm) > self.sample_rate * 2 * MAX_AUDIO_SECONDS:
            return False
        english = KaldiRecognizer(self.english_model, self.sample_rate, '["jarvis", "[unk]"]')
        english.SetWords(True)
        result = english.Result() if english.AcceptWaveform(pcm) else english.FinalResult()
        words = json.loads(result).get('result', [])
        if len(words) == 2 and words[0]['word'] == '[unk]' and words[0]['end'] <= 0.12:
            words = words[1:]
        if len(words) != 1:
            return False
        word = words[0]
        if (word['word'] != 'jarvis' or word['conf'] < 0.55
                or not 0.25 <= word['end'] - word['start'] <= 0.95):
            return False
        if self.korean_grammar == '[]':
            return False
        korean = KaldiRecognizer(self.korean_model, self.sample_rate, self.korean_grammar)
        result = korean.Result() if korean.AcceptWaveform(pcm) else korean.FinalResult()
        return is_jarvis_pronunciation(json.loads(result).get('text', ''))
