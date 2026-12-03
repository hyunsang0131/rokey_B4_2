# assist_voice — 음성(보조) 연동

gesture(손동작)가 메인이고, 음성은 **두 명령만** 맡는다.

| 음성 명령 (config/voice_commands.yaml) | 보내는 요청 | 같은 손동작 |
|---|---|---|
| `table_full_setup`: "전체 세팅", "테이블 세팅", "상 차려줘", "식사 준비", "N명 준비해 줘" | `/assist/request` `seat_setting {people_count, target_seats}` (번호 상차림) | 세 손가락 콕(자리 확인만) |
| `table_full_clear`: "전체 치우기", "다 치워줘", "정리해줘" | `/assist/request` `clear_all {}` | V |

음성 요청은 손동작과 **같은 토픽·메시지**(`/assist/request`, `assist_arm_msgs/TaskRequest`, `source: voice`)로 나간다. 동작 로직은 실행기(`special_task_manager`)에만 있고 음성 쪽에는 없다.

## 노드

```
마이크 → voice_dev_bridge (voice.py 재사용: 호출어 + STT) ── /voice/stt_text ─┐
                                                                         │
시험:  ros2 topic pub /voice/text_in ──────────────────────────────────┤
                                                                        ▼
            /user/gesture, /assist/request(손동작), /assist/select_state, /assist/state
                                                                        ▼
                                                                   voice_gate ──→ /assist/request (seat_setting / clear_all)
                                                                        ├──→ /voice/command (안전 단어 문장만 → safety_monitor '멈춰' 정지)
                                                                        ├──→ /assist/announce (확인 질문·거부 안내)
                                                                        └──→ /voice/gate_log (판단 기록 JSON)
```

## 규칙

- **gesture 우선**: 확정 손동작이나 손동작 요청이 온 뒤 `gesture_priority_sec`(2 s) 동안은 음성을 거부한다. 콕으로 그릇을 고르는 중일 때도 거부한다. 음성이 일치하면 `voice_hold_sec`(0.5 s) 동안 기다렸다가 내보내고, 그 사이 손동작이 오면 음성을 거부한다.
- **동작 중 새 명령은 거부한다.** `/assist/state`가 `OBSERVING/IDLE/HOME`이 아니면 거부하고, `/voice/gate_log`와 노드 로그에 남긴다. 큐에는 쌓지 않는다. 실행기도 같은 규칙("지금 다른 일을 하고 있어요")으로 한 번 더 거부한다.
- **신뢰도**는 문구 일치 점수 × STT 신뢰도(있을 때)다. `min_confidence`(0.75)보다 낮으면 실행하지 않는다.
- 다음 경우에도 실행하지 않는다.
  - 부정 표현("치우지 마", "세팅 말고")
  - 두 명령이 비슷하게 맞는 경우
  - 같은 명령이 3 s 안에 다시 들어온 경우
- **확인 단계**: `require_confirmation:=true`이면 실행 전에 "…할까요? 네 또는 아니오"를 묻는다. 8 s 안에 대답이 없으면 하지 않는다.
- **안전**: "멈춰/정지/스톱"은 명령으로 실행하지 않는다. 마이크 원문은 `/voice/command`로 넘기고, 기존 `safety_monitor`가 정지와 '계속' 재개를 처리한다.
- **인원·자리**: 상엽 님 번호 상차림과 같다. "두 명 준비해 줘" → `{people_count: 2, target_seats: [1, 2]}`. 인원이 없으면 "몇 명 준비할까요?" 를 묻고 "세 명", "둘" 같은 대답을 기다린다(`default_people` 0, `confirm_timeout_sec`). 4명 이상은 거부한다(`max_people` 3).
- **좌표는 음성 쪽에 없다.** 실행기가 `assist_arm/config/table_layout.yaml` `numbered_seating`(사진 환산 좌표)에서 읽고, `calibrated: true` 일 때만 실물로 움직인다.
- **router 와 중복 금지**: `/voice/command` 에는 안전 단어(`safety_words`)가 든 문장만 넘긴다. router 도 이 토픽을 해석하기 때문이다.

## 실행

```bash
ros2 launch assist_special real_gesture.launch.py use_voice:=true                 # 실물 + 음성
ros2 launch assist_special real_gesture.launch.py use_voice:=true voice_mic:=false # 마이크 없이 텍스트 시험
ros2 launch assist_voice voice.launch.py mic:=false                               # 음성 gate 만 (로봇·카메라 없음)

ros2 topic pub --once /voice/text_in std_msgs/msg/String "{data: '두 명 준비해 줘'}"
ros2 topic pub --once /voice/text_in std_msgs/msg/String '{data: "{\"text\": \"다 치워줘\", \"confidence\": 0.6}"}'  # 낮은 신뢰도 → 거부
ros2 topic echo /voice/gate_log
```

마이크는 voice 브랜치 `assist_arm/intent/voice.py` 를 그대로 띄운다: `voice_processing` 호출어 + STT, `share/voice_processing/resource/.env` 의 `OPENAI_API_KEY` 가 필요하다. `voice_dev/` 는 독립 음성 시험용이다 (`docs/VOICE_README.md`).

`intent_node` 안의 `voice_command_node`는 `assist_arm.yaml`에서 `enabled: false`로 둔다. 마이크는 `voice_dev_bridge` 하나만 쓴다.
