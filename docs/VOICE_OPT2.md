# OPT 2 로컬 KWS 벤치마크

> 현재 실행 기준은 [README의 Jarvis 설정](../README.md)입니다. 이 문서의 Hello Rocky 관찰과 기존 녹음 결과는 당시 설정의 기록입니다.

- 실험 환경은 프로젝트 루트의 `.venv-opt2`다. Ubuntu 24.04 x86-64,
  CPython 3.12.3에서 sherpa-onnx 2.0.3, NumPy 2.5.5, Vosk 0.3.45,
  ONNX Runtime 1.32.0, PyYAML 6.0.4로 확인했다.
- 모델은 `sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20`이다.
  [공식 모델 안내](https://k2-fsa.github.io/sherpa/onnx/kws/pretrained_models/index.html)와
  [공식 아카이브](https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20.tar.bz2)를 사용했다.
  아카이브는 32,885,699바이트이며 SHA-256은
  `68447f4fbc67e70eee3a93961f36e81e98f47aef73ce7e7ca00885c6cd3616a6`이다.
  모델은 `/data/models` 아래에 있으며, 푼 디렉터리는 약 39MiB다.
  [모델 기여자의 공개 답변](https://github.com/k2-fsa/sherpa-onnx/issues/3802)은
  ModelScope 가중치에 Apache-2.0 표기를 추가했다고 명시한다.
  배포 시에는 사용하는 아카이브와 동봉 발음 사전의 적용 조건도 확인한다.
- `voice_dev/logs/opt2/`에 운영 환경 설치 전후 패키지 목록과 실험 환경 목록이 있다.
  결과와 실험 환경은 Git에서 제외한다.

## 모델 및 WAV 확인

```bash
env -u PYTHONPATH .venv-opt2/bin/python voice_dev/kws_benchmark.py --verify-model
env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv-opt2/bin/python voice_dev/kws_benchmark.py \
  voice_dev/tests/fixtures/c270-kws-stop/mic.wav \
  --labels voice_dev/tests/fixtures/c270-kws-stop/stop-labels.csv \
  --engine vosk fp32 int8 --vad both
```

FP32와 INT8은 같은 chunk-16 모델 계열을 사용한다. INT8은 제공되는
INT8 encoder·joiner와 FP32 decoder 조합이다. 나머지 sherpa 설정은
공식 기본값을 사용하며 CPU 스레드는 1개로 지정한다. VAD ON에서는
모든 엔진과 키워드에 동일한 기존 STOP VAD·pre-roll을 적용한다.
Vosk는 호출어와 정지용 recognizer 각각의 기존 판정을 사용한다.
오디오 끝에는 인위적으로 무음을 추가하지 않는다.
모든 검출 시각은 결과를 사용할 수 있게 된 입력 프레임 끝이다.
실시간 처리 비율은 처리 wall time / WAV 길이이며, 낮을수록 빠르다.
최대 RSS는 개별 실험 프로세스에서 모델, 파이썬 런타임 및 VAD를 포함한다.

## 실제 C270 자료 수집과 라벨

```bash
capture_root=$(mktemp -d /tmp/rokey-opt2-c270.XXXXXX)
env -u PYTHONPATH .venv/bin/python voice_dev/main.py stop-test \
  --model en --vad --repeat 1 --debug --capture-wav-dir "$capture_root/input"
```

먼저 침묵을 녹음한다. 그 뒤 `Hello Rocky` 단독과 명령을 이어 말한 발화,
단일 및 반복 `Stop`, IDLE과 POURING 각각의 단일 및 반복 `Enough`를
녹음한다. 이어서 `don't stop`, `please stop by later`, `hello` 단독,
`rocky` 단독, 일반 대화와 환경음을 녹음한다. 발화 사이에는 침묵을 두고
여러 화자, 거리, 음량을 별도 세션으로 반복한다. 모의 상태는 라벨에
기록한다. 녹음이 끝나면 Ctrl+C를 누르고 공통 입력으로 `mic.wav`를 쓴다.

```csv
start_s,end_s,window_end_s,label,state
1.00,1.65,3.00,wake,IDLE
4.00,4.40,6.00,stop,IDLE
7.00,7.55,9.00,enough,IDLE
10.00,10.55,12.00,enough,POURING
13.00,13.95,15.00,negative,IDLE
```

예시 시각은 실제 WAV에 맞춰 수정한다. 첫 두 시각은 실제 발화 시작과
종료이며, 마지막 시각은 늦은 검출을 그 발화에 귀속시킬 창의 끝이다.
인접 창의 경계 이벤트는 앞 창에 귀속된다. 합성 음성과 수동 라벨이
없는 발화는 실제 마이크 정확도 집계에 포함하지 않는다.

기존 세 열 CSV도 읽을 수 있다. 기존 CSV는 발화 종료가 없으므로
시작·종료 지연은 보고하지 않는다. 라벨 밖 이벤트는 따로 센다.
시간당 오탐은 키워드별로 라벨이 적용된 음성 대조 구간 길이로
정규화한다. STOPPED의 호출어는 모의 해제 요청으로 기록하며,
STOP 우선순위와 Enough의 POURING 제한을 산출물에 적용한다.
이 재생으로 전체 latch·세션·해제 동작을 실행하지는 않는다.

## OPT 3-A sherpa 파라미터 비교

기본 설정은 threshold 0.25, score 1, trailing blanks 1, active paths 4다.
같은 WAV에서 먼저 FP32로 한 요인씩 바꾸고, 후보 설정만 INT8 및
VAD 양쪽에서 다시 평가한다. 각 실행은 새 recognizer를 사용한다.

```bash
env -u PYTHONPATH OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv-opt2/bin/python voice_dev/kws_benchmark.py \
  voice_dev/tests/fixtures/c270-kws-stop/mic.wav \
  --labels voice_dev/tests/fixtures/c270-kws-stop/stop-labels.csv \
  --score-keywords stop --engine vosk fp32 int8 --vad both \
  --keywords-threshold 0.15 --keywords-score 3 \
  --num-trailing-blanks 1 --max-active-paths 4
```

위 설정은 Vosk에 적용되지 않는다. fixture 라벨은 STOP 음성 대조군에만
유효하므로 `--score-keywords stop`으로 채점 범위를 지정한다.
세 키워드를 모두 수동 라벨링한 평가 자료에서는 이 옵션을 생략한다.

키워드별 값은 `--keyword-override stop:3:0.15`처럼 지정한다.
이를 전역값과 비교할 때는 전역 설정도 기록한다.
`--tail-padding-ms 660`은 EOF 검증 전용이다. 인공 침묵 중 검출이
있으면 오디오 EOF의 이벤트가 되므로, 지연 비교는 기본값 0으로 한다.
VAD 끝에서 인공 침묵을 삽입하지 않는다.

출력의 `sherpa_settings`는 실제 조합, `vad_spans`는 VAD가 전달한
절대 샘플 범위를 기록한다. `sherpa_diagnostics`는 확정된 키워드의
토큰, 엔진 토큰 시각, 결과를 사용할 수 있게 된 오디오 시각을 기록한다.
검출 지연에는 엔진 내부 토큰 시각 대신 공통 샘플 시계를 사용한다.
sherpa-onnx 2.0.3의 결과에는 미확정 후보나 confidence가 없다.
