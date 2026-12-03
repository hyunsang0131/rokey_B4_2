# 협동2 음성 통합

독립 음성 시험은 저장소 루트에서 `voice_dev/main.py`를 실행합니다. ROS 2의 미디어파이프 통합 경로는 `assist_arm`의 음성 입력과 요청 라우터를 사용합니다.

## 음성 처리 흐름

1. 마이크에서 16 kHz 모노 PCM을 읽습니다. Vosk가 호출어 `자비스` 또는 `jarvis`를 감지하고 Silero VAD가 일반 명령 발화 구간을 찾습니다. 세션과 작업 상태가 허용하면 호출어 없이 후속 명령을 받을 수 있습니다.
2. OpenAI STT가 일반 명령을 한국어로 전사합니다. 로컬 규칙이 알려진 문장과 정확한 정지 표현을 처리하며, LLM을 켜면 필요한 요청을 구조화합니다.
3. 명령 검증기가 인원수·자리·객체 등 필수 정보를 검사합니다. 대화 모듈은 누락된 정보를 묻거나 실행 전 확인을 받습니다. “물 따라줘”는 “몇 번 자리에 드릴까요?”를 안내하고 1~3번 자리 답변 뒤 물 전달 요청을 냅니다. 기본 따르기 양과 이동 경로는 작업 실행기가 담당합니다. “휴지 가져와”는 “몇 번 자리에 가져다 드릴까요?”라고 묻고 확인한 자리를 휴지 전달 요청에 담습니다. 물건 없이 “가져다 줘”라고 하면 어떤 물건인지 확인합니다. 물과 휴지의 자리 답변에 “첫 번째”, “두 번째”, “세 번째”를 사용할 수 있고, 식사 준비는 한 명부터 세 명까지 받습니다.
4. 독립 로컬 정지 감지기는 일반 명령 경로와 별도로 마이크를 읽습니다. 운영 음성 설정에서는 전체 정지 `STOP`을 사용합니다. 한국어 Whisper 정지 옵션은 별도 워커에서 동작합니다.
5. TTS는 질문·복명복창·상태 안내를 재생합니다. 독립 음성 파이프라인은 검증 결과를 표준 출력으로 전달합니다.

## 코드 위치

| 경로 | 역할 |
| --- | --- |
| [voice_dev/main.py](voice_dev/main.py) | CLI, 음성 세션, STT·의도 분석·정지·TTS 조정 |
| [voice_dev/voice_core/](voice_dev/voice_core/) | 오디오, 호출어, VAD, 명령 스키마·검증, 대화, 정지, TTS |
| [voice_config.yaml](voice_dev/config/voice_config.yaml) | 장치, 모델 경로, 언어, 대화 정책 |
| [object_vocabulary.yaml](voice_dev/config/object_vocabulary.yaml) | 물체 클래스와 음성 별칭 |
| [assist_arm/intent/voice.py](src/cobot2/assist_arm/assist_arm/intent/voice.py) | 호출어와 STT를 사용한 ROS 2 텍스트 발행 |
| [voice_dev/tests/](voice_dev/tests/) | 음성 파이프라인 단위·회귀 테스트 |

## ROS 2 인터페이스

| 토픽 | 용도 |
| --- | --- |
| `/voice/command` | 음성 노드가 전사 텍스트를 발행 |
| `/user/poke` | 미디어파이프 포인터가 식탁 좌표를 발행 |
| `/assist/request` | 요청 라우터가 작업과 인자를 발행 |
| `/assist/announce` | 요청 라우터와 실행기가 안내 텍스트를 발행 |

ROS 2 음성 노드는 기본적으로 비활성화되어 있습니다. “식사 준비해줘”에 인원이 없으면 라우터가 인원을 묻고, 답변을 받아 1번부터 지정 인원까지 `seat_setting` 요청에 담습니다. 사진 기준 자리와 좌표 보정 방법은 [식사 통합 문서](docs/VOICE_MEAL_INTEGRATION.md)를 참고하세요.

독립 음성 실행과 ROS 2·미디어파이프 실행 모두 한국어 호출어는 **자비스**입니다. ROS 2 음성 노드는 기본 경로 `/data/models/vosk/vosk-model-small-ko-0.22`의 한국어 모델을 사용합니다. 모델 위치가 다르면 `VOICE_WAKE_MODEL_PATH`에 지정합니다. `vosk`를 이 저장소의 `.venv`에 설치한 경우, ROS 2와 같은 Python 버전의 가상환경을 사용하고 아래처럼 경로를 추가합니다.

“차비스”, “짜비스”, “자비쓰”처럼 발음이 뭉개진 짧은 호출도 확인합니다. 한국어 모델이 호출어를 놓친 경우 기본 경로 `/data/models/vosk/vosk-model-small-en-us-0.15`의 보조 모델과 한국어 모델이 함께 일치할 때 호출을 받아들입니다. ROS 2에서 보조 모델 경로는 `VOICE_WAKE_RECOVERY_MODEL_PATH`로 지정할 수 있습니다.

```bash
source install/setup.bash
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
ros2 run assist_arm intent_node --ros-args -p voice_command_node:enabled:=true
```

## 로봇 연결 없이 확인하기

저장소 루트에서 Python 가상환경을 준비합니다. Linux에서 음성 입출력을 사용하려면 PortAudio와 마이크·스피커가 필요합니다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r voice_dev/requirements.txt
PYTHONPATH=voice_dev PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q voice_dev/tests
.venv/bin/python voice_dev/main.py run --help
```

인원 확인과 같은 음성 대화를 시험하려면 `run`에 `--enable-llm --enable-stop-detector --enable-tts`를 지정합니다.

마이크로 전사 및 명령 분류를 확인하려면 `voice_config.yaml`의 오디오 장치와 Vosk·Silero 모델 경로를 로컬 환경에 맞게 지정하고, 일반 STT에 사용하는 `OPENAI_API_KEY`를 환경 변수 또는 로컬 `.env`에 설정합니다.

```bash
.venv/bin/python voice_dev/main.py run --command-test --debug
```

전사와 분류만 확인할 때는 `[COMMAND TEST]`를 봅니다. 호출어부터 보완 질문과 모의 작업까지 확인하려면 아래처럼 실행한 뒤 “자비스”, “식사 준비해 줘”, “두 명” 순으로 말합니다. 장치와 모델 경로는 현재 환경에 맞게 설정합니다.

```bash
.venv/bin/python voice_dev/main.py run --enable-llm --enable-tts --enable-stop-detector --mock-workflow --debug
```

`[VIRTUAL COMMAND]`에서 검증된 명령과 인자를, `[MOCK TASK]`에서 모의 작업 시작을 확인합니다. 터미널에서 `complete` 또는 `fail`로 모의 작업을 끝내고 `quit`으로 종료합니다.

- [식사 음성 통합 설계](docs/VOICE_MEAL_INTEGRATION.md)
- [로컬 정지 감지](docs/VOICE_PHASE2.md)
- [TTS 설계](docs/VOICE_TTS_PHASE3E.md)
- [개발 및 검증 기록](docs/VOICE_AUTONOMOUS_PROGRESS.md)

## 상세 코드 구성

### 마이크 입력과 발화 구간

[audio_input.py](voice_dev/voice_core/audio_input.py)의 `AudioInput`이 PortAudio 콜백에서 PCM을 받아 큐에 넣습니다. 기본값은 16 kHz, 모노, 16비트, 20ms 프레임이며 프레임마다 샘플 위치를 추적합니다. [audio_buffer.py](voice_dev/voice_core/audio_buffer.py)의 링 버퍼는 호출어 직후 사용자가 붙여 말한 명령의 앞부분을 확보하는 데 쓰입니다.

[wake_detector.py](voice_dev/voice_core/wake_detector.py)는 Vosk의 결과로 호출어를 판정합니다. [vad.py](voice_dev/voice_core/vad.py)의 Silero VAD는 음성 확률을 계산하고, 발화 세그먼터는 유성 길이와 뒤따르는 무음을 보고 한 번의 STT 요청에 사용할 PCM을 확정합니다. 마이크 프레임을 언제 일반 인식에 넘길지, 언제 대화 응답을 기다릴지는 [main.py](voice_dev/main.py)가 세션 상태와 재생 상태를 함께 보고 결정합니다.

### 전사, 의도 분석, 명령 검증

| 단계 | 주요 코드 | 처리 결과 |
| --- | --- | --- |
| 전사 | [stt_client.py](voice_dev/voice_core/stt_client.py), [main.py](voice_dev/main.py) | 발화 PCM과 문맥 힌트를 STT에 보내 한국어 텍스트를 얻습니다. |
| 로컬 의도 해석 | [dialogue.py](voice_dev/voice_core/dialogue.py) | `exact_task_request()`가 지원하는 정형 요청과 명시값을 추출합니다. |
| LLM 의도 분석 | [llm_client.py](voice_dev/voice_core/llm_client.py), [llm_worker.py](voice_dev/voice_core/llm_worker.py), [intent_parser.py](voice_dev/voice_core/intent_parser.py) | 사용 설정이 켜진 경우 필요한 전사를 구조화합니다. |
| 데이터 계약 | [command_schema.py](voice_dev/voice_core/command_schema.py) | 해석 결과 `IntentAnalysis`와 검증된 내부 명령 `InternalCommand`를 정의합니다. |
| 최종 검증 | [command_validator.py](voice_dev/voice_core/command_validator.py) | 작업 상태, 필수 인자, 자리·인원·수위 제한을 검사하고 실행 가능 여부와 필요한 질문을 결정합니다. |
| 대화와 세션 | [dialogue.py](voice_dev/voice_core/dialogue.py), [state_machine.py](voice_dev/voice_core/state_machine.py) | 활성 질문, 응답 기한, 보완 답변, 세션 전환을 관리합니다. |

분석 결과에서 필수 정보가 비어 있으면 `PendingDialogue`에 원래 명령과 질문을 보관합니다. 예를 들어 “물 따라줘” 다음에 “2번 자리”라고 하면 자리만 원래 물 요청에 합치고 다시 검증합니다. 같은 “2번”이라도 객체 번호를 묻는 대화에서는 활성 질문에 따라 해석합니다. 객체 별칭은 [object_vocabulary.yaml](voice_dev/config/object_vocabulary.yaml)에서 읽어 로컬 해석과 안내에 사용합니다.

STT와 의도 분석 결과에는 세션 식별자가 따라갑니다. 해당 세션이 정지나 입력 오류로 무효화되면 뒤늦게 반환된 결과를 버립니다. 검증된 명령은 [main.py](voice_dev/main.py)의 `_internal_command_payload()`에서 직렬화해 표준 출력의 `[VIRTUAL COMMAND]` 줄로 전달합니다. 로봇 없이 전사 결과를 살펴보는 `--command-test`에서는 `[COMMAND TEST]` 줄을 확인합니다.

### 독립 정지와 작업 상태

[stop_audio.py](voice_dev/voice_core/stop_audio.py)와 [stop_detector.py](voice_dev/voice_core/stop_detector.py)는 일반 명령 경로와 별도로 마이크 프레임을 처리합니다. [whisper_stop_pipeline.py](voice_dev/voice_core/whisper_stop_pipeline.py)는 실험용 한국어 정지 경로에서 짧은 후보 발화를 만든 뒤 [whisper_stop_process.py](voice_dev/voice_core/whisper_stop_process.py)의 로컬 워커에 넘깁니다. 정지 경로는 현재 작업 상태와 전체 발화 판정을 이용해 전체 정지와 따르기 중지의 의미를 구분합니다.

### 안내음과 모의 작업

[tts_router.py](voice_dev/voice_core/tts_router.py)는 검증 상태를 질문이나 복명복창으로 바꾸고, [tts_player.py](voice_dev/voice_core/tts_player.py)는 WAV 재생, 우선순위, 취소, 완료 통지를 처리합니다. 배포용 고정 안내 WAV는 [voice_dev/assets/tts](voice_dev/assets/tts/)에 포함되며, 다시 생성할 때는 [generate_tts_assets.py](voice_dev/tools/generate_tts_assets.py)를 사용합니다. 입력 가드는 재생 중 들어온 안내음을 일반 호출어와 명령 입력에서 제외하며, 독립 정지 경로는 계속 입력을 받습니다.

[main.py](voice_dev/main.py)의 모의 워크플로는 시작 안내 요청과 명령을 함께 보관합니다. 요청이 정상 완료되고 대기 중인 정지 판정이 처리된 뒤 모의 작업을 시작합니다. 재생 실패나 취소가 발생하면 이 대기 명령을 무효화합니다. ROS 연동 분기에서는 검증 후 안내를 요청하고 명령을 표준 출력으로 전달하므로, 모의 작업의 재생 완료 조건을 실제 ROS 작업 시작 조건으로 해석하면 안 됩니다.

## 트러블슈팅과 수정 내역

| 증상 | 확인 방법 |
| --- | --- |
| 마이크를 열지 못하거나 호출어 감지가 안 됨 | `--preflight --debug`로 입력을 점검합니다. 설정의 장치 이름 기본값은 `C270`입니다. 다른 마이크는 `--input-name`으로 지정하고 호출어 언어에 맞는 Vosk 모델 경로를 확인합니다. |
| 호출어 반응은 있지만 전사 결과가 없음 | `--command-test --debug`에서 발화 감지와 STT 로그를 확인합니다. STT 인증 오류가 표시되면 실행 환경에 `OPENAI_API_KEY`가 로드됐는지 확인합니다. |
| 텍스트만 나오고 인원·자리 질문이 들리지 않음 | 모의 대화 명령에서 `--enable-llm --enable-tts`를 확인합니다. 질문 로그는 있는데 소리가 없으면 `--tts-device` 설정과 안내 WAV 경로를 확인합니다. |
| 입력 오버플로 뒤 명령이 누락됨 | 디버그 로그에서 오버플로 직후의 오디오 경계 복구와 이전 세션의 STT·LLM 결과 폐기 여부를 확인합니다. |
| 안내 직후 첫 음절 누락 또는 안내 중 정지 오인식 | 안내 직후 누락은 `--tts-input-tail-ms`와 입력 경계 로그를 함께 비교합니다. 안내가 정지 발화에 섞이면 `--tts-gain-db`를 낮춰 본 뒤 정지 판정 로그를 확인합니다. |

### 1. 입력 오버플로 뒤 오디오 경계가 어긋나고 늦은 전사가 남는 문제

**증상.** C270 시험에서 PortAudio 입력 오버플로 직후 독립 정지 경로에 320샘플 공백이 기록됐습니다. 한 요청은 전사 중, 다른 요청은 의도 분석 결과가 도착하기 직전에 세션이 무효화됐습니다.

**수정.** [audio_input.py](voice_dev/voice_core/audio_input.py)에서 콜백과 같은 잠금 안에 큐 폐기, 오류 플래그 해제, 복구 샘플 위치 취득을 묶었습니다. [main.py](voice_dev/main.py)는 이 위치를 기준으로 일반 KWS·VAD와 독립 정지 입력을 함께 리셋합니다. 요청 당시 세션 ID를 기준으로 늦은 STT·LLM 응답을 폐기하는 동작도 검증했습니다.

**검증.** 기록에 남은 샘플 경계를 모의 재현해 양쪽 경로가 같은 지점에서 복구되는 것을 확인했습니다. 당시 전체 회귀 710개가 통과했습니다. 장치의 입력 오버플로 발생 원인은 미확정입니다.

### 2. Silero VAD 두 세션의 CPU 경합

**증상.** 일반 명령과 독립 정지를 함께 시험할 때 두 Silero 세션의 ONNX Runtime 기본 스레드 풀이 CPU를 과도하게 사용했습니다.

**수정.** [vad.py](voice_dev/voice_core/vad.py)에서 ONNX Runtime 세션의 intra-op 스레드를 세션당 1개로 설정했습니다. 모델, 확률 임계값, 발화 종료 조건은 그대로 유지했습니다.

**검증.** 두 저장 WAV를 비교했을 때 음성 확률 최대 차이는 0이고 발화 경계도 모두 같았습니다. 동일한 40ms 입력과 모의 STT·GPT 부하에서 메인 프로세스 누적 CPU 시간이 254.505초에서 4.042초로 줄었습니다. 이 수치는 해당 통제 시험의 결과입니다.

### 3. TTS가 무음에서 멈추거나 안내 직후 첫 음절이 잘리는 문제

**증상.** C270 시험의 안내 출력이 정체되기 전에 전달된 192프레임이 모두 디지털 무음이었습니다. 별도 EarPods 시험에서는 안내 직후 이동 명령의 객체 번호 단서가 전사에서 사라졌습니다.

**수정.** [tts_player.py](voice_dev/voice_core/tts_player.py)에서 일반 우선순위 출력이 디지털 무음만 전달한 상태로 정체되면 스트림을 정리하고 같은 요청을 한 번 재시도하도록 했습니다. 이미 음성 PCM을 전달한 재생과 정지 우선 안내는 재시도 대상에서 제외했습니다. [main.py](voice_dev/main.py)는 가드가 끝난 뒤 첫 안전 프레임의 실제 샘플 위치로 일반 입력을 재동기화하고, 차단 중 프레임을 호출어 앞 버퍼에 남기지 않습니다. `--tts-input-tail-ms`로 차단 길이를 비교할 수 있고, 모의 홈 도착 안내는 문구를 줄이고 정상 재생 후 보호 시간을 최대 120ms로 줄였습니다.

**검증.** 재시도와 입력 경계는 자동 테스트로 검증했습니다. EarPods 저장 음성의 시작을 200ms 앞당겼을 때 번호 단서가 일부 나타났지만 실제 번호는 확정하지 못했습니다. 홈 안내 직후 첫 명령은 추가 실발화 검증이 필요합니다.

### 4. 안내 재생 중 정지 인식과 첫 추론 지연

**증상.** C270에서 안내가 재생되는 동안 “정지”가 “정우진”, “동진” 등으로 전사된 사례가 있었습니다. 한국어 로컬 워커가 처음 정지를 처리할 때는 첫 추론 비용도 발생했습니다.

**수정.** [main.py](voice_dev/main.py)는 일반 입력 차단 전에 독립 정지 입력을 처리합니다. [tts_player.py](voice_dev/voice_core/tts_player.py)는 `--tts-gain-db`로 앱 안내 PCM 음량을 조절할 수 있게 했습니다. [whisper_stop_process.py](voice_dev/voice_core/whisper_stop_process.py)의 `serve()`는 무음 PCM으로 첫 추론을 실행한 뒤 `ready`를 출력합니다. [whisper_stop_pipeline.py](voice_dev/voice_core/whisper_stop_pipeline.py)의 `STOP_ENDPOINT_MS`는 350ms에서 240ms로 줄였고, [main.py](voice_dev/main.py)의 실험용 정지 VAD 최소 발화 기준은 160ms로 낮췄습니다. ROS 쪽에서는 [voice.py](src/cobot2/assist_arm/assist_arm/intent/voice.py)의 `_on_assist_state()`가 작업 상태를 정지 경로에 전달합니다.

**검증.** C270 WebRTC 입력의 -12dB 시험에서 재생 중 “정지” 한 건이 발화 종료 후 약 0.735초에 판정됐고, 취소 요청에서 재생 취소 확인까지 약 3ms가 걸렸습니다. 같은 시험에 오전사 후보도 있었습니다. 이 계측은 당시 모의 시험 결과이며, 이후 워밍업과 끝점 조정의 실발화 지연은 별도 측정이 남아 있습니다.

### 5. 짧은 대답과 물컵 전달 질문이 자연스럽게 이어지지 않는 문제

**증상.** 인원 질문에 “두 명”을 답했을 때 “투명”으로 전사됐고, 짧은 유성 구간은 일반 발화 기준에서 잘리기도 했습니다. 이후 “물 따라줘” 흐름에서는 전달할 자리 외에 수위까지 물어 대화 단계가 늘어났습니다.

**수정.** [dialogue.py](voice_dev/voice_core/dialogue.py)의 `reply_transcription_prompt()`와 `exact_clarification()`이 현재 질문에 맞는 어휘와 답변을 처리하도록 보완했습니다. 보완 질문과 승인에 일반 명령과 별도의 발화 길이 기준을 둡니다. 물컵 전달은 같은 파일의 `_POUR_REQUEST`와 `_POUR_SEAT_REPLY`에서 표현을 확장했습니다. [command_validator.py](voice_dev/voice_core/command_validator.py)는 수위가 없는 일반 물 요청에서는 빠진 자리를 묻고, 명시적인 `TARGET_LEVEL` 요청에서는 수위를 검증합니다. [voice_config.yaml](voice_dev/config/voice_config.yaml)의 `pour_requires_confirmation` 설정으로 자리 확인 뒤 추가 승인 여부를 제어하며 [tts_router.py](voice_dev/voice_core/tts_router.py)가 수위 유무에 맞는 전달 문장을 만듭니다.

**검증.** 음성 회귀에서 자리 질문, 한 문장으로 요청한 수위, 승인과 보완 답변 처리를 확인했습니다. 최신 물컵 전달 문구를 포함한 실발화 검증은 남아 있습니다.

### 6. 시작 안내 도중 정지해도 모의 명령이 뒤늦게 시작할 수 있는 문제

**증상.** 작업 승인과 안내 재생은 서로 다른 이벤트이므로 재생 취소 후 도착한 완료 이벤트를 정상 완료와 구분해야 했습니다.

**수정.** [main.py](voice_dev/main.py)의 모의 실행 분기는 대기 명령과 해당 안내 요청을 함께 관리합니다. 올바른 요청의 정상 완료가 확인된 뒤에만 작업을 시작하며 정지·취소·재생 실패가 발생하면 대기 명령을 폐기합니다. 모의 이동·복귀 중에는 일반 명령을 받지 않고 독립 정지 경로에 프레임을 보냅니다.

**검증.** 자동 테스트에서 재생 완료·취소·실패 분기를 확인했습니다. C270 시험에서는 휴지 모의 작업이 안내의 완료 로그 직후 시작되고, 뒤이어 “정지”로 중단되는 흐름을 확인했습니다.

상세 계측 조건과 단계별 회귀 결과는 [개발 기록](docs/VOICE_AUTONOMOUS_PROGRESS.md)에 남아 있습니다. 이 브랜치를 처음 게시할 때 음성 회귀 851개가 통과했습니다.
