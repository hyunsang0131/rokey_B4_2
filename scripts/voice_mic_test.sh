#!/bin/bash
# 12-03: 마이크만 시험 (로봇·ROS 안 씀). 삑 → N초 녹음 → 파일 저장 → Whisper(한국어) 결과 출력
#   voice_mic_test.sh            시스템 기본 마이크(에어팟 연결 시 에어팟)
#   voice_mic_test.sh 9          노트북 내장 마이크(hw:1,7) 와 비교
#   SEC=5 voice_mic_test.sh
DEV=${1:-default} SEC=${SEC:-4} python3 - <<'PY'
import os, time, numpy as np, sounddevice as sd, scipy.io.wavfile as wav
from dotenv import load_dotenv
from openai import OpenAI
load_dotenv(os.path.expanduser('~/cobot2_integrate_ws/src/cobot2/voice_processing/resource/.env'))
dev = os.environ['DEV']; dev = int(dev) if dev.isdigit() else dev; sec = int(os.environ['SEC'])
print('입력 장치:', sd.query_devices(dev)['name'])
t = np.arange(2400) / 16000; sd.play((0.3 * np.sin(2 * np.pi * 880 * t)).astype(np.float32), 16000); sd.wait()
print(f'삑! {sec}초 동안 말하세요 (예: 2번 자리에 물 놔줘)')
a = sd.rec(sec * 16000, samplerate=16000, channels=1, dtype='int16', device=dev); sd.wait()
d = os.path.expanduser('~/data/integ_1130/logs/voice'); os.makedirs(d, exist_ok=True)
f = os.path.join(d, 'test_' + time.strftime('%H%M%S') + '.wav'); wav.write(f, 16000, a)
print(f'소리 크기 rms {np.sqrt(np.mean(a.astype(float) ** 2)):.0f}, 저장: {f}  (aplay {f} 로 들어 보기)')
print('Whisper:', repr(OpenAI(api_key=os.getenv('OPENAI_API_KEY')).audio.transcriptions.create(
    model='whisper-1', file=open(f, 'rb'), language='ko', temperature=0).text))
PY
