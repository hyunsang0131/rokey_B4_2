"""호출어 '자비스'도 Whisper 로 알아듣기 (12-03).

로컬 Vosk 호출어는 '말이 끝나 조용해진 뒤 그 구간 전체가 정확히 자비스' 일 때만 잡혀서
시끄럽거나 마이크(에어팟·웹캠) 음질이 나쁘면 거의 안 잡혔다. 그래서:
  목소리 한 마디(말 시작 ~ 0.6 초 쉼)를 잘라 Whisper(한국어)로 보내고, 문장 앞이 자비스면 호출.
  "자비스, 다 치워줘" 처럼 이어 말하면 뒷부분을 바로 명령으로 쓰고(pending), "자비스" 만이면 삑 뒤에 명령을 듣는다.
voice_processing.wakeup_word.WakeupWord 와 같은 open / is_wakeup / close 모양이라 voice.py 를 고치지 않고 바꿔 끼운다.
"""
import io
import os
import re
import time

import numpy as np

SR = 16000
FRAME = 1280                       # 80 ms
PREROLL = 4                        # 말 시작 전 320 ms 도 붙임
END_QUIET = 8                      # 640 ms 조용하면 한 마디 끝
MIN_SPEECH = 4                     # 320 ms 보다 짧으면 버림 (기침·딸깍)
MAX_FRAMES = 75                    # 6 s 넘으면 자름

# Whisper 가 '자비스' 를 적는 여러 모양. 12-03 밤: 시끄러운 방에선 대화가 이어져 한 마디가 6 초로 잘리고 자비스가
#   문장 중간·끝에 옴 ('…그래 자비스', '자 미쓰') → 문장 어디든 찾고, 마지막 자비스 뒤를 명령으로
WAKE_RE = re.compile(r'(자\s*[비미삐]\s*[스쓰즈]|쟈\s*[비미]\s*[스쓰즈]|[차짜]\s*비\s*[스쓰]|jarvis|jervis|javis)', re.I)
HANGUL = re.compile(r'[가-힣]')


def split_wake(text):
    """'…그래 자비스, 다 치워줘' → (True, '다 치워줘'). 자비스가 없으면 (False, '')"""
    hits = list(WAKE_RE.finditer(text or ''))
    if not hits:
        return False, ''
    rest = re.sub(r'^\W+', '', text[hits[-1].end():]).strip()
    return True, rest if len(HANGUL.findall(rest)) >= 2 else ''


class Segmenter:
    """rms 로 목소리 구간 자르기. 주변 소음 크기(noise)를 따라가서 시끄러운 마이크에서도 동작"""

    def __init__(self):
        self.noise = None
        self.pre, self.seg, self.quiet = [], [], 0

    def push(self, pcm):
        """80 ms 조각 넣기 → 한 마디가 끝나면 그 소리(bytes), 아니면 None"""
        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        rms = float(np.sqrt(np.mean(x ** 2)))
        if self.noise is None:
            self.noise = min(rms, 400.0)                       # 말하는 중에 켜져도 소음 크기를 너무 크게 잡지 않게
        loud = rms > max(self.noise * 2.0, self.noise + 250.0, 350.0)
        if not self.seg:
            if loud:
                self.seg, self.quiet = self.pre + [pcm], 0
            else:
                self.noise = 0.95 * self.noise + 0.05 * rms     # 조용할 때만 소음 크기 갱신
                self.pre = (self.pre + [pcm])[-PREROLL:]
            return None
        self.seg.append(pcm)
        self.quiet = 0 if loud else self.quiet + 1
        if self.quiet < END_QUIET and len(self.seg) < MAX_FRAMES:
            return None
        seg, speech = self.seg, len(self.seg) - self.quiet - min(PREROLL, len(self.pre))
        self.pre, self.seg, self.quiet = [], [], 0
        return b''.join(seg) if speech >= MIN_SPEECH else None


def wav_bytes(pcm):
    import scipy.io.wavfile as wav
    buf = io.BytesIO()
    wav.write(buf, SR, np.frombuffer(pcm, dtype=np.int16))
    buf.name = 'speech.wav'
    buf.seek(0)
    return buf


class WhisperWake:
    pending = ''                    # 호출어와 같이 말한 명령 (speech2text 가 꺼내 씀)
    logger = None
    save_dir = os.path.expanduser('~/data/integ_1130/logs/voice')

    def __init__(self):
        from openai import OpenAI
        key = os.getenv('OPENAI_API_KEY')
        if not key:
            raise RuntimeError('OPENAI_API_KEY 없음 (voice_processing/resource/.env)')
        self.client = OpenAI(api_key=key)
        self.stream = None
        self.seg = Segmenter()

    def _log(self, msg):
        if WhisperWake.logger:
            WhisperWake.logger.info(msg)

    def transcribe(self, pcm):
        return self.client.audio.transcriptions.create(
            model='whisper-1', file=wav_bytes(pcm), language='ko', temperature=0).text

    def open(self):
        import sounddevice as sd
        from voice_processing.audio_device import resolve_input_device
        self.seg = Segmenter()
        self.stream = sd.RawInputStream(samplerate=SR, channels=1, dtype='int16', blocksize=FRAME,
                                        device=resolve_input_device())
        self.stream.start()

    def close(self):
        if self.stream is not None:
            s, self.stream = self.stream, None
            s.close()

    def is_wakeup(self):
        chunk, _ = self.stream.read(FRAME)
        pcm = self.seg.push(bytes(chunk))
        if pcm is None:
            return False
        try:
            text = self.transcribe(pcm)
        except Exception as e:  # noqa: BLE001
            self._log(f'[음성] Whisper 실패: {e}')
            return False
        ok, rest = split_wake(text)
        self._log(f'[음성] 한 마디 {len(pcm) / 2 / SR:.1f}s: {text!r}' + (' → 호출!' if ok else ''))
        if ok:
            self._save(pcm)
            WhisperWake.pending = rest
        return ok

    def _save(self, pcm):
        try:
            import scipy.io.wavfile as wav
            os.makedirs(self.save_dir, exist_ok=True)
            wav.write(os.path.join(self.save_dir, 'wake_' + time.strftime('%H%M%S') + '.wav'), SR,
                      np.frombuffer(pcm, dtype=np.int16))
        except Exception:  # noqa: BLE001
            pass
