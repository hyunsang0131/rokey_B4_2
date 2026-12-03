# TTS 재입력 및 영어 STOP 진단

이 도구는 작업 상태나 래치에 연결되지 않는다. capture는 실시간으로 PCM과 재생 메타데이터만 기록하고, replay가 녹음의 판정을 계산한다. 운영 설정은 유지한다.

## 수집과 재생

프로젝트 루트에서 데스크톱 오디오 세션으로 실행한다. 캡처 디렉터리는 새 경로여야 한다. WAV와 로그에는 주변 음성이 포함될 수 있다.

```bash
diag_root=$(mktemp -d /tmp/rokey-tts-stop.XXXXXX)
diag() { env -u PYTHONPATH .venv/bin/python voice_dev/tts_stop_diag.py "$@"; }

diag capture A --output-dir "$diag_root/A"
diag capture B --output-dir "$diag_root/B" --tts-device 17
diag capture C --output-dir "$diag_root/C" --tts-device 17
diag capture D --output-dir "$diag_root/D"
diag capture E --output-dir "$diag_root/E" --tts-device 17

diag replay "$diag_root/B/mic.wav" --capture-log "$diag_root/B/capture.jsonl" --trace \
  > "$diag_root/B/replay.jsonl"
diag assets --trace > "$diag_root/assets.jsonl"
```

| 조건 | 방법 |
|---|---|
| A | 스피커 출력 없이 주변 소음만 기록한다. |
| B | wake.wav 재생과 잔향을 기록한다. 사용자 발화는 하지 않는다. |
| C | wake.wav를 제외한 모든 WAV가 순서대로 재생된다. 사용자 발화는 하지 않는다. 일부만 비교하려면 `--asset stopped --asset stop_pour`처럼 지정한다. |
| D | 스피커를 재생하지 않는다. 화면의 “Say stop now”가 나오면 기존 영어 검출기 평가용으로 한 번 발화한다. 새 디렉터리로 반복한다. |
| E | 안내 재생 전반·중반·후반에 영어 stop을 각각 발화해 반복 비교한다. 같은 안내의 음성 대조군을 C에서 선택한다. 최종 한국어 검출 평가에는 별도 테이크로 정지 정지 정지를 녹음한다. |

입력과 출력 번호는 `.venv/bin/python -m sounddevice`로 확인한다. 점검 당시 6번은 C270 직접 입력, 17번은 기본 출력이었다. 기본 입력 자동 탐색은 이름의 C270을 사용한다. 배치와 볼륨을 유지하고 같은 조건에서 반복한다.

capture.jsonl은 장치, 재생 시작·종료 단조 시각과 추정 마이크 샘플 위치, 누락·오버플로를 보존한다. 두 장치의 하드웨어 시계는 따로 움직이므로 이 연결은 콜백 시계 기준 추정이다. 파일에는 누락된 전달 슬롯을 무음으로 채워 샘플 인덱스를 보존한다. 장치 input overflow의 실제 유실 샘플 수는 알 수 없다. 손실·재생 실패·미완료 메타데이터가 있으면 라벨 채점을 건너뛴다.

## 판정과 채점

기존 영어 제한 grammar, 20ms 프레임, stable 200ms, repeat=1로 재생한다. VAD ON은 정상 종료 및 pre-roll을 그대로 사용한다. 디지털 자산은 FFmpeg로 24kHz에서 16kHz로 변환하고, 끝부분 VAD 종료를 위해 파일마다 표시된 1초 무음을 추가한다. 음향 재입력에는 스피커·반향·마이크 처리와 레벨이 포함된다.

| 정책 | 이벤트 조건 |
|---|---|
| stable | 기존 정확 부분 결과 안정화 또는 정확 Result / 정상 VAD-end FinalResult fallback |
| result | 정확한 Vosk Result만 승인 |
| vad_final | 정상 VAD 종료에서 정확한 FinalResult만 승인. 파일 끝 진단 flush와 VAD OFF는 해당하지 않는다. |
| agreement | 정확 부분 결과가 관측상 200ms 이상 연속 유지되고 같은 발화의 완료 텍스트와 일치 |

`--trace`는 원본 decoder JSON, 제공되는 단어 confidence, 후보 시간, VAD 경계, 프레임 RMS·peak, 재생 자산과 정책별 이벤트를 기록한다. 라벨 CSV 헤더는 `start_s,end_s,label`이다. 실제 청취 후 A/B/C 구간은 negative, D/E의 STOP 구간은 stop으로 표시한다. end_s에는 발화 뒤 정상 완료를 받을 여유도 포함한다. 같은 녹음으로 네 정책을 비교하며 재생 단독과 동시 발화를 따로 집계한다.

별도 `--speech-bounds` CSV는 `start_s,speech_start_s,speech_end_s` 헤더를 사용하며 첫 열로 양성 라벨 구간과 연결한다. 이 파일이 있어야 발화 시작·종료 기준 지연과 중앙값·p95가 나온다. 라벨이 없는 녹음에는 이벤트 발생 샘플만 보고한다.

```bash
diag replay "$diag_root/E/mic.wav" --capture-log "$diag_root/E/capture.jsonl" \
  --labels "$diag_root/E/labels.csv" --speech-bounds "$diag_root/E/speech.csv" --trace \
  > "$diag_root/E/replay.jsonl"
```
