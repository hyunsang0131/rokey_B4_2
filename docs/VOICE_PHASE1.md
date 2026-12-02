# Voice Phase 1 설계 및 테스트 기록

> 현재 실행 기준은 [README의 호출어 설정](../README.md)입니다. 이 문서의 Hello Rocky 관찰과 기존 녹음 결과는 당시 설정의 기록입니다.

## 범위와 데이터 흐름

`sounddevice` 입력 콜백은 PCM 프레임 복사와 제한된 Queue 전달만 수행합니다. 별도 처리 루프가 Ring Buffer, VAD, KWS를 처리하며, Whisper 호출은 전용 Worker Thread에서 실행합니다.

```text
마이크 16 kHz / mono / int16
  -> 제한 Queue -> 3초 Ring Buffer
  -> Silero VAD (호출어 대기 중에도 로컬 추적)
  -> Vosk 영어 KWS (Grammar + stable 300ms + prefix "hello rocky")
  -> 관련 발화 구간을 메모리 WAV로 변환
  -> OpenAI transcription API
  -> 선두 호출어 제거(한국어/영어) -> 명령 텍스트 출력
```

`run`은 영어 Vosk 모델 `vosk-model-small-en-us-0.15`에 Grammar `["hello rocky", "[unk]"]`를 적용하고 stable partial 300 ms 및 prefix 검사를 사용합니다. 한국어 `kws-test` 모드는 유지됩니다. Whisper STT 언어는 계속 `ko`입니다.

호출어 후보 최초 관측 sample index에서 최대 1.5초 전부터 Ring Buffer를 복원하고, VAD 발화 시작·padding 정보로 이전 음성을 가능한 범위에서 제한합니다. 후보 sample index는 실제 호출어 발화 시작 시각과 같지 않으므로, pre-roll은 호출어 앞부분을 살리기 위한 제한된 추정치입니다. 1.5초 pre-roll 및 stable 대기 시간은 Ring Buffer 3초보다 짧아 후보 확정 시점에 명령 앞부분까지 복원할 수 있습니다. 이미 추출한 마지막 sample index를 기록해 실시간 프레임과 중복하지 않습니다. 전체 Ring Buffer를 무조건 보내지 않고, VAD가 판단한 segment end sample까지만 잘라 Whisper로 전달합니다.

호출어 이전 일반 음성은 STT API로 전송하거나 텍스트 로그에 저장하지 않습니다. 호출어 감지 후에도 API 처리 중 신규 음성은 callback 단계에서 Queue 전달이 중지됩니다. 오디오 손실/Queue 오버플로가 감지되면 진행 중 캡처를 버리고 KWS/VAD/Ring Buffer 상태를 초기화합니다. WAV 파일과 사용자 원본 음성은 디스크에 저장하지 않습니다. 호출어 오감지 시에는 관련 없는 음성이 Whisper로 전송될 수 있습니다.

VAD는 음성 구간을 찾을 뿐 화자를 식별하지 않습니다. Ring Buffer 및 캡처 오디오는 프로세스 메모리에서만 유지됩니다.

## 상태 머신

| 상황 | 상태 흐름 |
|---|---|
| 호출어와 명령 연속 발화 | `IDLE → CAPTURING → TRANSCRIBING → IDLE` |
| 호출어만 발화 | `IDLE → CAPTURING → TRANSCRIBING → WAITING_COMMAND` |
| 후속 명령 | `WAITING_COMMAND → CAPTURING → TRANSCRIBING → IDLE` |
| 오류 | `CAPTURING/TRANSCRIBING → ERROR → IDLE` |

후속 명령 대기는 Whisper에서 호출어만 인식한 결과로 `WAITING_COMMAND`에 진입하는 시점부터 5초입니다. 대기 중 새 발화가 없으면 경과 시간을 기록하고 `IDLE`로 복귀한 뒤 KWS를 다시 활성화합니다. 주변 대화가 후속 명령으로 잘못 감지될 수 있습니다. 비동기 STT 결과는 session ID와 현재 상태가 일치할 때만 적용합니다.

## 구현 모듈

- `voice_dev/voice_core/audio_input.py`: C270 이름 우선 탐색, 직접 16 kHz 입력 형식 확인, 제한 Queue, 오버플로 감지
- `voice_dev/voice_core/audio_buffer.py`: 최대 3초의 연속 PCM 구간 보관 및 절대 샘플 위치 기반 복원
- `voice_dev/voice_core/wake_detector.py`: 한국어/영어 KWS, 정확한 prefix 검사, 300 ms stable partial 및 단일 호출 이벤트. KWS 단독 CLI의 partial/stable/final 비교 기능도 유지
- `voice_dev/voice_core/vad.py`: 320-sample PCM16 프레임을 누락/중복 없이 512-sample audio window로 재조립하고, 공식 v6.3 방식의 64-sample Context를 추가해 576-sample float32 입력 및 recurrent state를 유지
- `voice_dev/voice_core/stt_client.py`: 메모리 WAV, OpenAI transcription API, 모델별 파라미터, 1회 제한 재시도 및 오류 분류
- `voice_dev/voice_core/state_machine.py`: 상태 전환, KWS 감지 세션에 한정한 호출어 접두부 제거, 후속 대기 및 오래된 응답 차단
- `voice_dev/voice_core/performance_logger.py`: 허용된 메타데이터만 JSONL로 기록
- `voice_dev/main.py`: 장치 목록, 마이크, Whisper, KWS, VAD 및 통합 CLI. `run`은 한 마이크 스트림을 Vosk KWS와 Silero VAD가 공유하고, VAD 종료 시 별도 Worker에서 Whisper를 호출합니다. `run --debug`는 상태, KWS 후보 sample/지연, Ring Buffer 구간, VAD 확률 집계, 종료 사유, STT 지연과 원문/명령을 터미널에 표시합니다. `kws-test --debug`는 Vosk 부분/최종 결과, 디코더 판정과 신규 호출 이벤트, 마이크 음량 및 PCM16 포화 통계를 터미널에만 표시합니다.
- `vad-test --debug`는 초당 오디오 입력, 전처리, ONNX 추론, 확률 분포, VAD 상태/판정 근거를 메모리에서 집계해 터미널에 출력합니다. 개인 음성이나 오디오는 파일에 기록하지 않습니다.

성능 JSONL은 `worker_queue_wait_seconds`(요청 submit부터 Worker dequeue까지)와 `stt_api_call_seconds`(Worker가 STT client 호출을 시작한 시점부터 반환/예외까지)를 별도 필드로 기록합니다. API 호출 시간에는 WAV 메모리 인코딩 및 SDK 재시도 시간이 포함될 수 있고, 순수 네트워크 전송 시간과 서버 처리 시간은 별도로 계측하지 않습니다.

### 통합 run 동작

- 시작 시 C270 입력을 한 번만 열고 동일 PCM 프레임을 Ring Buffer, Silero VAD, IDLE 상태의 Vosk KWS에 전달합니다. 오디오 callback은 복사/Queue 처리만 수행합니다.
- `run` 기본 KWS는 `wake.english` 설정의 영어 소형 모델, `["hello rocky", "[unk]"]`, stable 300 ms, prefix입니다. stable Partial이 맞으면 이벤트를 확정하고, 이후 완료 `Result()`의 불일치를 추가 필수 조건으로 사용하지 않습니다. CAPTURING, TRANSCRIBING, WAITING_COMMAND에서는 일반 KWS 감지를 하지 않습니다.
- Ring Buffer pre-roll 기본값은 후보 최초 관측 sample보다 1.5초 앞입니다. VAD active start/padding과 buffer oldest 위치를 함께 적용해 선행 음성을 줄이며, 마지막 추출 sample 이후 프레임만 이어 붙입니다. candidate observation은 실제 단어 시작점이 아니므로 실제 음성에서 앞부분 보존과 불필요한 pre-roll은 사용자가 검증해야 합니다.
- VAD 종료는 800 ms 연속 무음, 최소 명령 발화는 300 ms, 최대 발화는 15초입니다. threshold `0.5`, 200 ms padding 및 Silero Context 입력 방식은 바꾸지 않았습니다. 짧은 내부 휴지는 VAD 종료가 아니며, VAD는 화자를 구분하지 않아 강의실의 타인 음성과 이어질 수 있습니다.
- 호출어+명령은 `IDLE → CAPTURING → TRANSCRIBING → IDLE`입니다. 호출어만 Whisper가 인식하면 `WAITING_COMMAND`로 5초 대기하며, 호출어 없이 다음 VAD 발화를 수집해 같은 session ID로 후속 처리합니다.
- Whisper 결과의 선두 호출어는 KWS 이벤트가 있었던 세션에서만 제거합니다. 한국어 표기 `헬로 로키`, `헬로로키`, `헬로 루키`, `헬로루키`, `헬로우 루키`, `헬로우루키`, `헬로우 로키`, `헬로우로키`, `알로로키`와 영어 `Hello Rocky`/`hello rocky`를 지원합니다. 문장 중간 표기와 KWS 이벤트가 없던 후속 명령 텍스트는 보존합니다. Whisper에 호출어가 없더라도 KWS 결과를 거부하는 추가 검증은 하지 않으며, debug 로그에 제거 여부와 실제 표기를 표시합니다.
- Whisper prompt는 YAML에서 기본 비활성화되어 있습니다. `whisper-test`와 `run`의 `--prompt`/`--no-prompt`는 설정값을 덮어쓰고, API 요청별 prompt 사용 여부만 성능 JSONL에 기록합니다. prompt 후보에는 명령 도메인 단어가 포함되지만, STT 결과의 숫자·자리·음료량을 자동 수정하지 않습니다. prompt가 없는 결과와 동일 음성 조건으로 비교하고 환각 여부를 직접 확인해야 합니다.
- 세션 종료 및 timeout 때 `WakeWordDetector.reset()`이 Vosk recognizer, 중복 감지 플래그, stable 후보 시간을 초기화합니다. VAD reset은 절대 sample cursor를 유지하며 `next_sample`을 그 cursor에 다시 맞추므로 다음 Ring Buffer 구간은 이어지는 sample index에서 시작합니다. debug에는 reset 시점, 상태, 재활성화 여부와 sample index가 출력됩니다.
- `WAITING_COMMAND` timeout은 상태 진입 시 monotonic 시각부터 측정합니다. 5초 만료 시 실제 경과 시간을 `follow_up_timeout` JSONL 이벤트와 터미널에 기록하고, 오디오 context와 KWS를 reset한 뒤 IDLE로 복귀합니다.
- Worker Queue는 하나의 요청만 허용합니다. API 처리 동안 신규 마이크 프레임은 누적하지 않으며, Queue overflow는 STT 응답을 처리하기 전에 현재 세션을 무효화합니다. 예상하지 못한 Worker 예외, STT 오류, 빈 결과, 너무 짧거나 긴 발화는 IDLE 복구를 수행합니다. Session ID 또는 상태가 맞지 않는 늦은 응답은 새 세션에 적용하거나 로그하지 않습니다.

## 모델 및 입력 형식 확인

### Vosk 한국어 모델

- 배포처: [Vosk 공식 모델 배포 페이지](https://alphacephei.com/vosk/models)
- 모델: `vosk-model-small-ko-0.22`
- 다운로드 URL: <https://alphacephei.com/vosk/models/vosk-model-small-ko-0.22.zip>
- 압축 파일 크기: 86,914,329 bytes
- 이 환경에서 압축 해제한 크기: 약 253 MB
- 설치 경로: `/data/models/vosk/vosk-model-small-ko-0.22`
- `HCLr.fst`, `Gr.fst`, 한국어 모델 및 recognizer 초기화를 확인했습니다.

호출어 문법 제한은 적용하지 않았습니다. 코드의 판정기는 유사도/음소 유사 매칭을 하지 않고 공백·문장부호 정규화 후 정확한 `헬로 로키` 표현만 허용합니다. `로키야`, `헤이 로키`, `로키`는 자동 테스트에서 거부됩니다.

설치된 Vosk Python API의 `Model.vosk_model_find_word`로 실제 모델 어휘를 조회했습니다. 반환 ID 기준 `헬로`는 `44967`로 존재하고 `로키`는 `-1`로 발견되지 않았습니다. 이 때문에 이 모델이 호출어의 두 번째 토큰을 그대로 인식하지 못하는 것이 현재 확인된 유력 원인입니다. 실제 발화가 어떤 텍스트로 인식되는지는 마이크 테스트가 필요합니다. `kws-test --debug`는 시작 시 동일한 조회를 표시합니다.

### Vosk 영어 모델 (KWS 및 run 기본 모델)

- 배포처: [Vosk 공식 모델 배포 페이지](https://alphacephei.com/vosk/models)
- 모델: `vosk-model-small-en-us-0.15` (US English, lightweight, Apache 2.0)
- 다운로드 URL: <https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip>
- 공식 페이지 크기: 40 MB; 다운로드 파일: 41,205,931 bytes
- 다운로드 경로: `/data/downloads/vosk-model-small-en-us-0.15.zip`
- SHA-256: `30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498`
- 설치 경로: `/data/models/vosk/vosk-model-small-en-us-0.15` (약 68 MB)
- 모델 로드와 Python의 `vosk_model_find_word` 조회를 확인했습니다.
- 실제 단어 ID 결과: `hello` 134078 (존재), `rocky` 81847 (존재), `rokey` -1 (없음), `rookie` 81926 (존재), `loki` 950 (존재)
- `KaldiRecognizer` grammar 인자로 `["hello rocky"]`를 전달해 실제 모델에서 grammar FST가 생성되는 것을 확인했습니다.
- `["hello rocky", "[unk]"]`도 실제 모델에서 grammar FST 생성에 성공했습니다. Vosk `SetWords(True)` 지원을 확인했으며, 단어별 confidence는 인식 결과가 제공하는 값 그대로 출력하고 임계값으로 사용하지 않습니다.
- KWS 단독 진단에서 `--detection-mode partial|stable|final`을 선택합니다. `partial`은 기존 즉시 이벤트, `stable`은 동일 호출어 부분 결과가 설정된 시간만큼 이어진 경우에만 이벤트, `final`은 Vosk 완료 `Result()`만 이벤트로 확정합니다. 영어 모델의 안정화 기본값은 300 ms이고 비교 설정값은 200/300/500 ms입니다. `--stability-ms`로 실행별 비교값을 지정할 수 있습니다.
- KWS 단독 진단의 `stable` 후보는 부분 결과가 다른 텍스트·`[unk]`·빈 문자열로 바뀌면 취소합니다. 완료 `Result()`는 후보 취소 조건으로 사용하지 않습니다. 통합 `run`도 안정화된 Partial만으로 호출 이벤트를 확정하고, 뒤이은 완료 결과의 불일치를 추가 필수 조건으로 삼지 않습니다. 디버그에서는 후보 시작 sample, 유지 시간, 취소 텍스트/이유, 확정 시각 및 감지 지연을 출력합니다. Confidence는 임계값으로 사용하지 않습니다.
- `--match-mode contains|prefix`로 호출어 위치 판정을 선택합니다. KWS 단독 테스트의 기본 `contains`는 기존 어디서든 정확한 호출어 포함 여부를 검사합니다. `prefix`는 정규화된 토큰의 선두가 정확히 `hello rocky`인지 확인하며, 앞에 `[unk]`가 있는 경우 이를 제거하지 않고 거부합니다. 통합 `run`은 `prefix`를 사용합니다.

한국어 화자가 말하는 “헬로 로키”가 영어 모델에서 실제로 `"hello rocky"`로 인식되는지는 아직 통합 마이크 테스트가 필요합니다. 어휘 존재 및 Grammar 생성 성공은 음성 인식 성공률을 보장하지 않습니다. 한국어 Vosk 모델은 보존하고 개별 `kws-test`에서도 계속 선택할 수 있습니다. 통합 `run`은 영어 KWS를 사용하며 Whisper `language: ko` 설정은 유지합니다.

### Silero VAD ONNX

- 공식 저장소 모델 버전: v6.3, 2026-11-20 commit `57053ec6ef95ab4704d380e3ff5b98c2f093586c`
- 공식 파일: [silero_vad.onnx](https://github.com/snakers4/silero-vad/blob/57053ec6ef95ab4704d380e3ff5b98c2f093586c/src/silero_vad/data/silero_vad.onnx)
- GitHub blob SHA: `f3aa68d990e039c19832edc9c04f79e473bf71b3`
- 파일 크기: 2,204,103 bytes
- SHA-256: `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`
- 설치 경로: `/data/models/silero/silero_vad.onnx`
- 실제 ONNX Runtime 메타데이터 입력: `input` tensor(float) `[None, None]`, `state` tensor(float) `[2, None, 128]`, `sr` tensor(int64) scalar `[]`
- 실제 ONNX Runtime 메타데이터 출력: `output` tensor(float) `[batch, 1]`, `stateN` tensor(float) `[2, batch, 128]`
- 설치 파일의 Git blob SHA가 v6.3 커밋 트리의 모델 파일 SHA와 일치합니다. 해당 커밋의 [공식 `OnnxWrapper`](https://github.com/snakers4/silero-vad/blob/57053ec6ef95ab4704d380e3ff5b98c2f093586c/src/silero_vad/utils_vad.py)는 16 kHz에서 오디오 창 512 samples와 이전 오디오 Context 64 samples를 요구합니다. 따라서 ONNX에는 `Context + window`인 `(1, 576)` float32를 전달합니다. 메타데이터의 동적 길이 때문에 모델이 공식 창 크기를 요구하지 않는다고 추론할 수는 없습니다.
- 각 추론 뒤에는 recurrent `stateN`과 현재 입력의 마지막 64 samples를 다음 추론에 보존합니다. 초기화 및 오디오 Queue overflow 복구 시 Context와 recurrent state를 함께 0으로 초기화합니다. PCM16 오디오 창은 한 번 `/32768.0`으로 정규화하며, Context는 이미 정규화된 float32 샘플로 유지합니다. Context는 모델 입력 전용으로만 사용하므로 sample cursor, 발화 길이, 캡처 오디오에는 더하지 않습니다.
- 공식 저장소의 `examples/c++/aepyx.wav` (16 kHz, mono, PCM16; 2,706,432 samples)를 네트워크 응답 메모리에서만 처리해 Context 없는 기존 경로와 공식 v6.3 wrapper를 동일한 5,286개 입력 창으로 비교했습니다. 변경 전 프로젝트 경로는 확률 min/mean/max `0.000644 / 0.030149 / 0.032334`, threshold 0.5 이상 0회였습니다. 공식 Context 경로는 `0.000683 / 0.814714 / 0.999997`, threshold 이상 4,279회였습니다. 수정 후 프로젝트와 공식 경로의 평균 및 최대 절대 확률 차이는 각각 `0.000000000`이었습니다. 이 공개 샘플은 실제 C270 및 한국어 발화 검증을 대신하지 않습니다.
- 기존 사용자 마이크에서 보고된 확률 약 0.029는 실제 발화임에도 Context 누락 경로의 출력이 낮게 고정됐던 결과와 일치합니다. 같은 입력 비교로 Context 누락이 구현상 원인임을 확인했습니다. threshold 0.5, 최소 발화 300 ms, 종료 무음 800 ms, padding 및 최대 발화 설정은 변경하지 않았습니다. 통합 `run`도 이 공통 `SileroVAD`와 Context 수정 구현을 사용합니다.
- 설치된 ONNX 모델로 512 sample 입력이 실행된다는 사실만으로 공식 입력 절차가 충족되는 것은 아닙니다. 이전의 16,000-sample synthetic silence 결과(확률 약 0.0111–0.0181)는 무음 처리 확인이며, 음성 검증으로 해석하지 않습니다.

### 마이크 형식

sounddevice/PortAudio 장치 목록에서 `C270 HD WEBCAM: USB Audio`를 확인했습니다. 현재 열거된 장치 인덱스는 6이지만 코드에서는 인덱스를 고정하지 않습니다. C270의 16,000 Hz, mono, int16 형식 지원 확인도 통과했습니다. 장치 기본 표시 샘플레이트는 48,000 Hz지만 PortAudio가 16 kHz 직접 입력을 허용하므로 리샘플링은 적용하지 않습니다.

`mic-test --seconds 2`로 실제 스트림을 열어 16 kHz 입력 프레임 100개를 수신했습니다. 테스트 데이터는 저장하거나 전송하지 않았습니다.

## 설치 환경

- Ubuntu 24.04, Python 3.12.3
- 의존성은 프로젝트 `.venv`에 설치
- 설치 확인 버전: NumPy 2.5.5, sounddevice 0.5.6, Vosk 0.3.45, ONNX Runtime 1.32.0, OpenAI SDK 2.54.0, python-dotenv 1.2.4, PyYAML 6.0.4, pytest 8.4.2
- CUDA 및 PyTorch 전체 패키지는 사용하지 않음
- pip 다운로드 캐시는 `/data/downloads/rokey-pip-cache`에 지정
- 현재 셸의 `PYTHONPATH`에는 외부 ROS/ROKEY 오버레이가 포함되어 있으므로 실행 시 `env -u PYTHONPATH`로 해당 프로세스에서만 분리합니다. `.venv`의 `include-system-site-packages`는 `false`이며, 프로젝트 의존성은 가상환경에 설치했습니다. 시스템 NumPy는 설치 전후 모두 1.26.4였고 Vosk는 시스템 Python에 설치하지 않았습니다.

## 테스트 결과

### 자동/로컬 확인

- 이번 개선 후 전체 자동 테스트: **133 passed** (pytest)
- Python 컴파일 확인 (`compileall`): 통과
- `run --help`, `whisper-test --help` 확인: `--debug`, `--prompt`, `--no-prompt` 옵션 표시
- `git diff --check`: 통과
- `.env` ignore 규칙: 확인 완료. 기존 `.env` 내용은 열지 않았고 수정하지 않았습니다.
- sounddevice 장치 열거 및 16 kHz 포맷 지원 검사: 통과
- C270 실제 2초 InputStream 검사: 100 frames 수신, 통과
- Silero 실제 모델 로드 및 CPU 무음 추론: 통과
- Silero 실제 ONNX Runtime 입출력 metadata 및 512/320-sample CPU 입력 확인: 통과
- Silero 16,000-sample synthetic silence 입력: 31회 추론, 잔여 128 samples; probability 약 0.0111–0.0181 (threshold 미만)
- Vosk 실제 모델 로드 및 16 kHz recognizer 초기화: 통과
- 영어 Vosk의 `["hello rocky", "[unk]"]` Grammar 초기화 및 `SetWords(True)`: 통과
- Whisper API 자동 테스트는 Mock 사용. 실제 API 요청은 하지 않았습니다.

### 사용자 보고 실마이크/API 결과 (이번 작업에서 재실행하지 않음)

- 연속 발화 Whisper 요청 3회와 호출어 단독/후속 명령 요청 2회가 성공했다고 보고되었습니다.
- 호출어 표기는 `헬로 루키`, `헬로 로키`, `헬로우 루키` 등으로 변형되어 인식됐습니다. 명령 텍스트에는 `반만` 누락과 `따라줘`/`떨어줘` 혼동 사례가 있었습니다.
- 보고된 Whisper API 처리 시간 평균은 약 1.987초입니다. 이 값은 사용자 측 5회 측정 보고이며 이번 작업의 재측정값이 아닙니다.
- 후속 명령 수집과 IDLE 복귀는 성공했다고 보고되었으나, 후속 완료 뒤 새 호출어 이벤트가 없었다고 보고되었습니다. 코드에는 reset 및 재활성화 동작이 있었고, Mock 회귀 테스트에서 reset 후 새 세션 호출 이벤트를 확인했습니다. 실제 원인은 사용자 발화/모델 인식 가능성과 실제 장치 동작을 추가 검증해야 합니다.
- 5초 timeout은 사용자의 실제 마이크 검증이 미완료입니다. 이번 자동 테스트는 가상 monotonic 시간을 이용해 4.999초에는 대기, 5초에는 timeout 및 KWS 재활성화를 검증했습니다.
- prompt 사용 여부에 따른 정확도·환각 영향은 실제 API 비교 전이며 미확인입니다.

### 사용자 음성/외부 요청이 필요한 미실행 검증

- 사용자의 "헬로 로키" 발화 인식, 발음/어휘 호환성, 팀원별 KWS 인식률
- 실제 VAD 음성 시작·종료 및 강의실 소음 성능
- Whisper 실녹음 단독 요청과 호출어+명령 통합 API 요청
- 연속 발화의 앞부분 보존, CER, 실제 STT 지연, API 인증/결제/네트워크 오류

초기 목표(호출어 인식률 95%, CER 10%, STT 2초)는 목표치이며 측정값이 아닙니다. 실제 마이크 테스트를 실행하기 전에는 사용자가 음성 검증을 시작할 수 있도록 안내해야 합니다.

## 수동 테스트 명령

저장소 루트에서 실행합니다.

```bash
env -u PYTHONPATH .venv/bin/python voice_dev/main.py list-devices
env -u PYTHONPATH .venv/bin/python voice_dev/main.py mic-test --seconds 2
env -u PYTHONPATH .venv/bin/python voice_dev/main.py kws-test
env -u PYTHONPATH .venv/bin/python voice_dev/main.py kws-test --debug
env -u PYTHONPATH .venv/bin/python voice_dev/main.py kws-test --model en --debug
env -u PYTHONPATH .venv/bin/python voice_dev/main.py kws-test --model en --grammar --debug
env -u PYTHONPATH .venv/bin/python voice_dev/main.py kws-test --model en --grammar-unk --debug
env -u PYTHONPATH .venv/bin/python voice_dev/main.py kws-test --model en --grammar-unk --detection-mode stable --stability-ms 200 --debug
env -u PYTHONPATH .venv/bin/python voice_dev/main.py kws-test --model en --grammar-unk --detection-mode stable --stability-ms 300 --debug
env -u PYTHONPATH .venv/bin/python voice_dev/main.py kws-test --model en --grammar-unk --detection-mode stable --stability-ms 500 --debug
env -u PYTHONPATH .venv/bin/python voice_dev/main.py kws-test --model en --grammar-unk --detection-mode final --debug
env -u PYTHONPATH .venv/bin/python voice_dev/main.py kws-test --model en --grammar-unk --detection-mode stable --stability-ms 300 --match-mode contains --debug
env -u PYTHONPATH .venv/bin/python voice_dev/main.py kws-test --model en --grammar-unk --detection-mode stable --stability-ms 300 --match-mode prefix --debug
env -u PYTHONPATH .venv/bin/python voice_dev/main.py vad-test
env -u PYTHONPATH .venv/bin/python voice_dev/main.py vad-test --debug
env -u PYTHONPATH .venv/bin/python voice_dev/main.py whisper-test --seconds 3
env -u PYTHONPATH .venv/bin/python voice_dev/main.py whisper-test --seconds 3 --no-prompt
env -u PYTHONPATH .venv/bin/python voice_dev/main.py whisper-test --seconds 3 --prompt
env -u PYTHONPATH .venv/bin/python voice_dev/main.py run
env -u PYTHONPATH .venv/bin/python voice_dev/main.py run --debug
env -u PYTHONPATH .venv/bin/python voice_dev/main.py run --debug --no-prompt
env -u PYTHONPATH .venv/bin/python voice_dev/main.py run --debug --prompt
```

`whisper-test`는 실행자가 Enter를 눌러 녹음을 명시적으로 시작하며, 녹음 오디오를 메모리에서 바로 API로 전송합니다. `run`은 정확한 호출어 감지 후 관련 발화를 API로 전송하고, API 비용이 발생할 수 있습니다. 테스트 중 오류나 오버플로가 나면 해당 세션 오디오는 사용하지 않습니다.

`kws-test --debug`에서는 Vosk 부분 결과가 바뀔 때만 `[VOSK PARTIAL]`을 출력하고, Vosk `Result()` 완료 결과와 종료 시 `FinalResult()`를 각각 표시합니다. 결과마다 원문, 정규화 결과, `[KWS CHECK] MATCH`/`NO MATCH` 판정 이유를 터미널에 표시합니다. Partial/Result 모두 맞더라도 `[KWS EVENT]`는 세션마다 한 번만 발생합니다. 최종 인식 JSON에 단어별 `conf`가 있으면 임계값을 적용하지 않고 표시합니다. 매초 프레임 수, RMS/Peak dBFS, PCM16 최대/최소값 샘플의 개수와 비율도 출력합니다. 이 모드는 진단 내용을 파일에 저장하지 않고 API를 호출하지 않습니다.

`--model ko`가 기본값이며 기존 한국어 모델을 사용합니다. 영어 모델 비교 방식은 다음 세 가지입니다.

1. 일반 인식: `kws-test --model en --debug`
2. Phrase Grammar: `kws-test --model en --grammar --debug` (`["hello rocky"]`)
3. Phrase + unknown Grammar: `kws-test --model en --grammar-unk --debug` (`["hello rocky", "[unk]"]`)

두 Grammar 옵션은 동시에 지정할 수 없습니다. Grammar 생성 가능 여부만으로 한국식 발음의 실제 인식 성능을 단정할 수 없으므로, 같은 발화·거리·환경에서 세 방식을 사용자가 직접 비교해야 합니다. 현재 sounddevice 입력은 PortAudio ALSA 장치 경로이므로 PipeWire `wpctl` 소스 음량이 반영되지 않을 수 있습니다. C270의 ALSA 캡처 상태를 `amixer -c 1 sget Mic` 또는 `alsamixer -c 1`에서 확인하고, 사용자가 음량을 조절한 전후에 같은 조건으로 debug 출력의 RMS/Peak/포화 비율을 비교해 실제 반영 여부를 검증합니다. `Card 1`과 `Mic`은 현재 확인된 장치 기준이며 다른 장치 구성에서는 달라질 수 있습니다. 애플리케이션은 mixer 설정을 변경하지 않습니다.

KWS 감지 전략의 비교는 `--detection-mode partial|stable|final`로 수행합니다. `partial`은 현재 동작처럼 호출어 부분 결과에 즉시 이벤트를 발생시킵니다. `stable`에서는 정확한 호출어가 연속 유지되는 동안에만 후보가 유효하며, 부분 결과가 다른 단어·`[unk]`·빈 문자열로 바뀌면 후보를 취소합니다. 완료 `Result()`의 불일치는 안정화된 partial을 취소하지 않습니다. 기본 안정화 값은 영어 설정의 300 ms이며, 200/300/500 ms를 비교합니다. 별도 `--stability-ms` 값을 지정하지 않으면 설정값을 사용합니다. `final`은 부분 일치를 기록만 하고 완료된 `Result()`에 일치할 때 이벤트를 확정합니다. 디버그 로그에서 후보 발생 시각, 유지 시간, 취소 이유, 확정 시각과 감지 지연을 확인할 수 있습니다.

위 세 감지 전략 모두 `--match-mode contains|prefix`와 함께 사용할 수 있습니다. 기본 `contains`는 기존 정규화 후 호출어 포함 검사를 유지합니다. `prefix`는 정규화된 토큰 배열의 첫 두 토큰이 정확히 `hello`, `rocky`일 때만 호출 후보로 인정합니다. 예를 들어 `hello rocky unk`와 반복되는 `hello rocky hello rocky`는 허용하지만, `unk hello rocky`, `hello`, `rocky`, `hello rokey`, `hellorocky`는 거부합니다. `[unk]`를 제거하거나 유사 단어를 허용하지 않습니다. 디버그에는 match mode, 원본/정규화 텍스트, 선두 위치 판정, 후보 거부/취소 이유 및 실제 이벤트가 표시됩니다.

통합 실행은 마이크와 Whisper API를 실제 사용하는 수동 검증입니다. 저장소 루트에서 `env -u PYTHONPATH .venv/bin/python voice_dev/main.py run --debug`를 실행하고, (1) 호출어+짧은 명령 연속 발화, (2) 호출어 단독 후 5초 내 후속 명령, (3) 호출어 없는 일반 대화, (4) 800 ms 미만의 문장 내부 휴지, (5) 15초 초과 발화 폐기, (6) 강의실 배경 대화와 오버플로 복구를 각각 확인하세요. 실제 API 요청은 비용이 발생할 수 있고, 실사용 음성·호출어 인식률·명령 앞부분 보존·강의실 소음 성능은 아직 이 통합 변경에서 검증되지 않았습니다.

Prompt 비교 시 동일한 발화를 prompt off/on으로 각각 다시 녹음해 요청하고 결과를 수동 비교합니다. 후보 prompt에 있는 단어가 입력 음성에 없는데 출력에 추가되는지, 특히 `반만`, 음료량, 자리 번호가 누락되거나 새로 생기는지 확인하세요. 실제 API 요청은 이 작업에서 수행하지 않았습니다.
