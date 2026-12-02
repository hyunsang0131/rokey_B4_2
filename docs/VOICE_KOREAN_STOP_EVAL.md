# 내장 마이크 한국어 정지 모의 평가

저장소 루트에서 실행한다. 내장 디지털 마이크와 내장 스피커를 Ubuntu 소리 설정에서 선택한다. 마이크 음소거를 해제하고 입력 미터가 발화에 반응하는지 확인한다. 볼륨은 세션 동안 고정하고 기록한다. 시험은 작업 제어와 연결되지 않는다.

```bash
pactl get-default-source
pactl get-source-mute @DEFAULT_SOURCE@
pactl get-source-volume @DEFAULT_SOURCE@
pactl get-default-sink
pactl list sinks | grep 'Active Port'
.venv/bin/python -m sounddevice
root=$(mktemp -d /tmp/rokey-kstop-user.XXXXXX)
printf '%s\n' "$root"
```

## 녹음

한 WAV에는 한 번의 양성 발화만 담는다. A와 B에서 각 문구를 5회씩 테스트한다. 아래 `take`의 번호를 01부터 05까지, `phrase`를 원하는 문구로 바꾸고 서로 다른 디렉터리 이름을 사용한다. `정지 정지 정지`와 `그만 따라`를 자연스럽게 한 번 말하고 추가로 말하지 않는다. 각 녹음은 발화 뒤 약 3초 이상의 여유를 남긴다.

```bash
phrase='정지 정지 정지'
take=A-stop-01
.venv/bin/python voice_dev/tts_stop_diag.py capture D --input-name pipewire \
  --seconds 7 --cue "$phrase" --output-dir "$root/$take"

take=B-stop-01
.venv/bin/python voice_dev/tts_stop_diag.py capture E --input-name pipewire \
  --tts-device pipewire --asset ask_people_or_seats --gap-seconds 4 \
  --cue "안내가 들리기 시작하면 바로 발화: $phrase" --output-dir "$root/$take"

.venv/bin/python voice_dev/tts_stop_diag.py capture C --input-name pipewire \
  --tts-device pipewire --gap-seconds 3 \
  --asset stopped --asset release --asset stopped --asset release \
  --asset stopped --asset release --output-dir "$root/C"

.venv/bin/python voice_dev/tts_stop_diag.py capture D --input-name pipewire \
  --seconds 25 --cue '일반 대화 및 유사 발화만 말하세요' --output-dir "$root/D"
```

- A는 무재생, B는 안내 동시 발화다. B 발화가 안내와 겹쳤는지 `capture.jsonl`과 WAV에서 확인하고 겹치지 않았으면 별도로 분류한다. A/B는 기존 도구의 D/E 녹음 모드를 사용한다.
- C는 사용자가 침묵한다. `stopped`와 `release` 각각 3회다.
- D는 `정지`, `정지 정지`, `정지 정지 정지 정지`, `정지하지 마`, `정지 상태입니다`, `그만`, `그만 따라 줘` 및 짧은 일반 대화를 넣는다. 각 항목 사이 2초 이상 쉰다.
- E는 A/B에서 녹음한 같은 WAV를 상태별로 다시 판정한다. IDLE, MOVING, POURING에서는 전체 STOP을 허용한다. STOP_POUR는 POURING에서만 허용한다. 이미 STOPPED라면 추가 이벤트는 기대하지 않는다.

각 take에 `mic.wav`와 `capture.jsonl`이 저장된다. `capture_summary`에서 누락 샘플, 두 overflow, 재생 실패가 모두 0이어야 한다. 저장된 WAV에서 사용자 발화의 시작과 끝을 초 단위로 확인한다. TTS 동시 발화의 경계를 확정하기 어렵다면 지연 및 성공률 채점에서 제외하고 이벤트 시점만 보고한다.

## 동일 PCM 재생 및 채점

`start`와 `end`는 발화 라벨이다. 예시 수치를 실제 라벨로 교체한다. C와 D, 상태상 차단돼야 하는 E는 `--expected none`을 주고 `--bounds`를 생략한다. 라벨 전에는 두 옵션 모두 생략한다.

```bash
take=A-stop-01
state=IDLE
expected=STOP
start=1.40
end=2.38
for engine in ko whisper en; do
  py=.venv/bin/python
  if [ "$engine" = whisper ]; then py=.venv-opt3/bin/python; fi
  PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
    "$py" voice_dev/korean_stop_eval.py "$root/$take/mic.wav" --engine "$engine" \
    --state "$state" --expected "$expected" --bounds "$start" "$end" \
    > "$root/$take/$engine-$state.jsonl"
done
```

양성 성공은 라벨 시작부터 종료 2초 뒤까지 올바른 이벤트가 한 번 발생하는 경우다. 내역의 `hits`, `misses`, `duplicates`, `false_alarms`를 같은 문구·조건끼리 합산한다. 시작 및 종료 기준 지연과 RTF, CPU 이용량도 확인한다. Whisper 지연은 프레임 위치에 오프라인 추론 시간을 더한 추정값이다. RTF와 CPU는 모델 초기화를 제외하며, 실시간 워커 큐 대기와 장치 지연은 별도로 확인한다. 영어 모델의 한국어 결과는 교차 언어 대조군으로 기록한다. 영어 모델 자체의 양성 대조는 별도 take에 `stop`을 말해 평가한다.

## F. 실제 모의 STOP 후 스트림 유지

장치 번호는 실행 시 PipeWire 이름으로 조회한다.

```bash
device=$(.venv/bin/python -c 'import sounddevice as s; print(next(i for i,d in enumerate(s.query_devices()) if d["name"].casefold()=="pipewire" and d["max_input_channels"]>0))')
.venv-opt3/bin/python voice_dev/whisper_stop_test.py mic --device "$device" \
  --state IDLE --capture "$root/F-mic.wav" | tee "$root/F-live.jsonl"
```

`ready` 뒤에 `정지 정지 정지`를 말한다. `mock_event`가 나오면 3초 동안 침묵한 다음 연속 입력 확인용으로 “마이크 확인”을 말한다. 2초 뒤 `release`를 입력하고, 다시 정지 문구를 말한다. 종료는 `quit`이다. 실제 STOP이 검출되지 않으면 그 시도는 미검출로 기록한다. `stopped`를 입력한 검사는 상태 전환 모의 시험으로 별도 기록한다. WAV에서 STOP 이후 확인 발화가 이어졌는지, 로그에서 해제 이후 샘플 커서가 전진했고 두 overflow가 0인지 확인한다. 라이브 도구에서 큐를 의도적으로 폐기한 구간으로 인한 WAV 패딩은 PortAudio의 입력 overflow와 구분한다.
