# 협동2 음성 통합

한국어 음성으로 식사 준비, 물 따르기, 식탁 정리, 얼룩 닦기, 휴지 전달, 물체 선택·이동을 요청하는 협동로봇 프로젝트입니다. Python 음성 파이프라인은 명령을 전사하고 구조화하며, ROS 2 어댑터는 검증된 명령을 작업 요청으로 변환합니다.

## 음성 처리 흐름

1. 마이크에서 16 kHz 모노 PCM을 읽습니다. Vosk가 호출어 `자비스` 또는 `jarvis`를 감지하고 Silero VAD가 일반 명령 발화 구간을 찾습니다. 세션과 작업 상태가 허용하면 호출어 없이 후속 명령을 받을 수 있습니다.
2. OpenAI STT가 일반 명령을 한국어로 전사합니다. 로컬 규칙이 알려진 문장과 정확한 정지 표현을 처리하며, LLM을 켜면 필요한 요청을 구조화합니다.
3. 명령 검증기가 인원수·자리·객체 등 필수 정보를 검사합니다. 대화 모듈은 누락된 정보를 묻거나 실행 전 확인을 받습니다. “물 따라줘”는 수위를 다시 묻지 않고 필요한 자리 번호를 받은 뒤 전달을 안내합니다.
4. 독립 로컬 정지 감지기는 일반 명령 경로와 별도로 마이크를 읽습니다. 전체 정지 `STOP`과 따르기 중지 `STOP_POUR`를 구분합니다. 한국어 Whisper 정지 옵션은 별도 워커에서 동작합니다.
5. TTS는 질문·복명복창·상태 안내를 재생합니다. ROS 2 연동 시 음성 프로세스의 검증 결과와 정지 이벤트를 어댑터가 전달합니다.

## 코드 위치

| 경로 | 역할 |
| --- | --- |
| [voice_dev/main.py](voice_dev/main.py) | CLI, 음성 세션, STT·의도 분석·정지·TTS 조정 |
| [voice_dev/voice_core/](voice_dev/voice_core/) | 오디오, 호출어, VAD, 명령 스키마·검증, 대화, 정지, TTS |
| [voice_config.yaml](voice_dev/config/voice_config.yaml) | 장치, 모델 경로, 언어, 대화 정책 |
| [object_vocabulary.yaml](voice_dev/config/object_vocabulary.yaml) | 물체 클래스와 음성 별칭 |
| [assist_arm/intent/voice.py](src/cobot2/assist_arm/assist_arm/intent/voice.py) | 음성 서브프로세스 시작 및 ROS 2 메시지 변환 |
| [voice_dev/tests/](voice_dev/tests/) | 음성 파이프라인 단위·회귀 테스트 |

## ROS 2 인터페이스

| 토픽 | 음성 노드 방향 | 용도 |
| --- | --- | --- |
| `/voice/command` | 발행 | 명령 텍스트와 정지 표현 |
| `/assist/request` | 발행 | `TaskRequest`와 구조화된 작업 인자 |
| `/assist/announce` | 구독 | 음성 안내 요청 |
| `/assist/state` | 구독 | 정지 감지기에 전달할 작업 상태 |

예를 들어 `SET_TABLE`은 `seat_setting`, `POUR`는 `pour_water`로 매핑됩니다. 전체 정지는 `정지`, 따르기 중지는 `그만 따라`로 `/voice/command`에 발행됩니다. ROS 2 음성 노드는 기본적으로 비활성화되어 있습니다.

## 로봇 연결 없이 확인하기

저장소 루트에서 Python 가상환경을 준비합니다. Linux에서 음성 입출력을 사용하려면 PortAudio와 마이크·스피커가 필요합니다.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r voice_dev/requirements.txt
PYTHONPATH=voice_dev PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q voice_dev/tests
.venv/bin/python voice_dev/main.py run --help
```

마이크로 전사 및 명령 분류를 확인하려면 `voice_config.yaml`의 오디오 장치와 Vosk·Silero 모델 경로를 로컬 환경에 맞게 지정하고, 일반 STT에 사용하는 `OPENAI_API_KEY`를 환경 변수 또는 로컬 `.env`에 설정합니다.

```bash
.venv/bin/python voice_dev/main.py run --command-test --debug
```

- [식사 음성 통합 설계](docs/VOICE_MEAL_INTEGRATION.md)
- [로컬 정지 감지](docs/VOICE_PHASE2.md)
- [TTS 설계](docs/VOICE_TTS_PHASE3E.md)
- [개발 및 검증 기록](docs/VOICE_AUTONOMOUS_PROGRESS.md)
