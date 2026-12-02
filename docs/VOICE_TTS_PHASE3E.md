# Phase 3-E 안내 음성 자산과 통합 설계

이 단계는 로컬 WAV와 매핑 설계를 제공한다. `[USER NOTICE]` 생산 코드, 대화 타이머, 비동기 플레이어의 운영 연결은 후속 단계의 범위다. 재생 파일 이름은 아래에서 확장자를 포함해 표기하며, 플레이어 API에는 확장자 없는 이름을 전달한다.

## USER NOTICE 매핑

현재 이벤트에는 `event`, `session_id`, `command_id`, `intent`, `missing_fields`, `people_count`, `target_seats`, `beverage`, `target_ratio`, `message`가 있다. 출처는 [Notice 열거형](../voice_dev/voice_core/dialogue.py)과 [VoiceApplication._emit_notice](../voice_dev/main.py)다.

| 이벤트 | 자산 또는 선택 기준 |
|---|---|
| `ASK_PEOPLE_OR_SEATS` | `ask_people_or_seats.wav`. 인원과 자리 수가 충돌하는 질문이면 콘솔의 구체 질문을 유지하고 `clarify_request.wav`를 일반 안내로 사용한다. |
| `ASK_SEAT` | `ask_seat.wav` |
| `ASK_BEVERAGE` | `ask_beverage.wav` |
| `ASK_LEVEL` | `ask_level.wav` |
| `CONFIRM_POUR` | 검증된 자리·음료·수위로 만든 구체 질문이 우선이다. `confirm_pour.wav`는 같은 세부 정보가 화면이나 콘솔에 표시된 경우에만 보조 안내로 사용한다. 일반 WAV만 듣는 모드에서는 구체 질문 없이 승인을 받지 않는다. |
| `CONFIRM_MEAL_COMPLETE` | `confirm_meal_complete.wav` |
| `COMMAND_READY` | 아래 조건표를 따른다. |
| `COMMAND_REJECTED` | 아래 거부 사유표를 따른다. |
| `COMMAND_CANCELLED` | `cancelled.wav`. 음성 대기 명령이 삭제된 시점의 안내이며, 실행 중 작업 취소 안내는 작업 계층의 확인 후에 사용한다. |
| `CONFIRMATION_DENIED` | `CLEAR_TABLE`이면 `clear_hold.wav`, 그 외에는 `confirmation_denied.wav` |
| `DIALOGUE_TIMEOUT` | `timeout.wav` |

### COMMAND_READY 선택

`READY`는 검증이 끝난 가상 후보 상태다. 독립 모의 실행에서는 아래 음성을 재생할 때 콘솔에 모의 안내임을 명시한다. 실제 시스템에서는 후보 단계에서 아래의 작업 수행 안내를 재생하지 않고, 작업 계층이 해당 명령을 수락했을 때만 같은 매핑을 적용한다. 완료 음성은 별도의 작업 결과로 선택한다.

| 조건 | 자산 |
|---|---|
| `SET_TABLE`, `target_seats`가 비어 있지 않음 | `set_seats.wav`. 인원수와 자리가 같이 있으면 자리 안내를 우선한다. |
| `SET_TABLE`, 자리 없음, `people_count=1, 2, 3, 4` | 각각 `meal_1.wav`, `meal_2.wav`, `meal_3.wav`, `meal_4.wav` |
| `POUR`, `WATER` | `pour_water.wav` |
| `POUR`, `GRAPE_JUICE` | `pour_grape.wav` |
| `POUR`, `ORANGE_JUICE` | `pour_orange.wav` |
| `CLEAR_TABLE` | `clear_table.wav` |
| 그 외 | 명시적으로 정의한 모의 접수에만 `accepted.wav`. 제어 intent, 예기치 못한 조합 또는 식별 불가 이벤트는 재생을 생략한다. |

### COMMAND_REJECTED 선택

현재 [CommandValidator](../voice_dev/voice_core/command_validator.py)는 사유를 한국어 문자열에 담고, 재질문 거부도 같은 이벤트를 사용한다. 후속 구현에서는 검증 분기에서 허용된 기계 판독용 사유 코드를 부여한다. 코드 추가 전에 모의 매핑이 필요한 경우에는 아래 분기의 알려진 메시지만 명시적으로 매칭하며, 임의의 `message`를 TTS에 넘기지 않는다.

| 실제 분기 또는 상태 | 권장 사유 코드 | 자산 |
|---|---|---|
| 인원수가 1–4명 범위를 벗어남 | `PEOPLE_LIMIT` | `people_limit.wav` |
| 자리 번호가 1–4 범위를 벗어남 | `SEAT_LIMIT` | `seat_limit.wav` |
| 한 POUR 요청에 자리 둘 이상 | `SINGLE_SEAT` | `single_seat.wav` |
| 한 발화에 독립 작업 둘 이상 | `MULTIPLE_INTENTS` | `multiple_intents.wav` |
| MOVING 또는 POURING에서 신규 작업 거부 | `BUSY` | `busy.wav` |
| 정지 래치로 일반 명령 차단 | `STOPPED` | `stopped.wav` |
| 연결 가능한 취소 대상 없음 | `NO_ACTIVE_TASK` | `no_active_task.wav` |
| 대기 질문과 무관한 답변 | `INVALID_DIALOGUE_REPLY` | `retry.wav` 또는 기존 질문을 한 번 재생. 중복 안내와 기존 마감 연장 방지. |
| 모호한 요청에 대한 구체화 필요 | `CLARIFY_REQUEST` | `clarify_request.wav` |
| 미지원 작업·음료·단위, 범위 밖 수위, 안전 차단 등 | `UNSUPPORTED` 또는 일반 거부 | `unsupported.wav`. 새로 받은 잘못된 수위를 다시 묻는 정책이 확정되면 `ask_level.wav`를 선택할 수 있다. |

## 자산 사용 조건

공통 질문과 안내 WAV는 고정 문구 자산으로 사용할 수 있다. 아래 그룹은 이벤트 계약이 확인된 뒤 사용한다.

| 그룹 | 동작 조건 |
|---|---|
| `bring_plate.wav`, `clear_plate.wav`, `bring_cup.wav` | 개별 물품 명령과 작업 계약이 확정되기 전에는 미사용. |
| `meal_complete.wav`, `pour_complete.wav`, `clear_complete.wav`, `complete.wav`, `task_failed.wav` | 작업 ID에 대응하는 실제 결과나 명시적 모의 결과가 확인된 뒤에만 사용. `complete.wav`는 결과 종류별 파일이 없는 경우의 완료 안내다. |
| `stop_requested.wav` | 정지 요청을 제어 계층에 전달한 뒤 사용 가능. 정지 완료 의미를 부여하지 않는다. |
| `stop.wav`, `stop_pour.wav`, `release.wav` | 해당 요청 세대의 정지·중단·해제 확인 뒤에만 사용. 독립 CLI에서는 모의 확인을 콘솔에 표시한다. |
| `release_failed.wav`, `stt_error.wav`, `llm_error.wav`, `error.wav` | 해제 실패 또는 확정된 오류 이벤트에서만 선택. API 진단 메시지 자체는 재생하지 않는다. |

## 가변 확인 질문

| 방식 | 장점 | 제약 |
|---|---|---|
| 전체 질문별 고정 WAV | 로컬 동작, 짧고 예측 가능한 재생 지연 | 자리·음료·수위 조합에 따라 파일 수 증가. 지원 비율이 0 초과 1 이하이므로 정해진 몇 개 수위만으로 전체 범위를 표현할 수 없다. |
| 음성 조각 연결 | 한정된 조각으로 오프라인 조합 | 조사·억양·호흡 경계가 부자연스러울 수 있다. 자리 목록·비율 발음 및 순서 검증이 필요하다. |
| 동적 TTS | 검증된 값으로 문장 전체를 자연스럽게 읽음 | 첫 합성의 지연과 장애 처리 필요. 온라인 엔진을 쓰면 사용 조건, 네트워크, 전송 범위를 확인해야 한다. |
| 동적 TTS와 캐시 | 빈번한 템플릿 재사용과 자연스러운 문장 출력 | 캐시 미스와 초기화 실패 대비 필요. 모델·템플릿·정규화 값에 따라 제한된 크기로 관리한다. |

권장 방식은 **고정 안내 WAV와 검증된 템플릿 기반 동적 질문 캐시**다. 질문은 LLM 진단 문장이 아니라 검증된 자리, 음료 열거형, 목표 비율로 조립한다. 예를 들어 `2번 자리에 물을 50% 수위까지 따를까요?`, `3번 자리에 포도주스를 30% 수위까지 따를까요?`처럼 출력하고, 실제 값과 읽는 값이 달라지지 않도록 숫자 형식을 정한다. `1번과 3번 자리를 준비할까요?`는 해당 확인 정책이 도입되는 경우의 템플릿 예이며, 현재 `SET_TABLE`의 승인 요건을 변경하지 않는다.

캐시 키에는 음성·템플릿 버전과 정규화된 파라미터를 사용한다. 캐시에 없거나 합성·재생에 실패하면 구체 내용을 텍스트로 표시하고 텍스트 안내 모드로 전환한다. 표시 경로도 없으면 승인 대기를 취소한다. 정지 처리는 동적 합성과 캐시에 의존하지 않는다.

## 다음 단계 통합 순서

1. 대화에서 질문을 만든 뒤 재생 접수 상태를 추적한다. `session_id`, `command_id`, 질문 턴과 플레이어 `generation_id`를 연관시킨다. 기존 20초 마감의 시작점은 **현재 질문의 정상 재생 완료 이벤트 이후**로 옮긴다. 플레이어가 재생하지 못한 경우 텍스트 안내 완료 시점을 기준으로 시작하거나 세션을 취소한다. 큐 거부, 실패, 취소, 재생 완료 이벤트 유실에 대비해 별도의 유한 재생 대기 한도를 둔다. 현재 코드의 타이머는 아직 변경되지 않았다.
2. 재생 대기·재생 구간에서는 마이크 전체를 멈추지 않는다. 독립 STOP 입력에 같은 마이크 프레임을 계속 보내고, 일반 KWS와 일반·후속 STT 캡처만 재생 구간과 짧은 잔향 구간에서 억제한다. 재개 시 일반 캡처/VAD 문맥을 동기화해 안내 오디오가 다음 STT pre-roll로 들어가지 않게 한다. 사용자의 일반 명령 끼어들기 정책은 별도 검증이 필요하다.
3. STOP 제어 요청을 재생보다 먼저 처리한다. 동시에 `begin_stop()`으로 현재 출력과 일반 대기 음성을 폐기하고 세대를 올린다. 대화 종료나 해제 후에는 이전 세대의 늦은 질문, 완료 이벤트, 재생 요청을 버린다. 정지 제어 확인 뒤에만 `confirm_stop()`과 해당 완료 음성을 사용한다. 물리적 비상정지 및 해제 승인은 별도 안전 경로를 유지한다.
4. C270과 스피커로 안내 단독 재생, 안내 중 사용자 STOP 발화, 큰 볼륨·반향, 재생 취소 후 재활성화, 출력 오류·타임아웃을 검증한다. 특히 `stopped.wav`, `stop_requested.wav`, `stop.wav`, `stop_pour.wav`를 포함해 안내가 로컬 STOP으로 오인되는지, 사용자 STOP이 가려지는지 측정한다. 녹음으로 실제 오탐을 확인하기 전에 키워드를 변경하거나 독립 STOP을 차단하지 않는다.

## 재생 명령

프로젝트 루트에서 `.venv/bin/python voice_dev/tts_test.py`를 실행하고 `list`, `play ask_seat`, `play meal_3`, `play stop_pour`, `status`, `quit`를 사용한다. `--device <번호 또는 이름>`으로 출력 장치를 지정할 수 있다. `play stop_pour`는 CLI 내부의 모의 정지 확인 뒤 재생을 요청한다.

## 전체 WAV 검증 결과

47개 합계는 **149.664초**, **7,187,538 B**다. 파일 크기는 WAV 헤더를 포함한다.

| 파일 | 시간(초) | 크기(B) | 상태 |
|---|---:|---:|---|
| `accepted.wav` | 2.832 | 136,014 | 유지 |
| `ask_beverage.wav` | 2.760 | 132,558 | 신규 |
| `ask_level.wav` | 2.880 | 138,318 | 신규 |
| `ask_people_or_seats.wav` | 5.832 | 280,014 | 신규 |
| `ask_seat.wav` | 2.760 | 132,558 | 신규 |
| `bring_cup.wav` | 3.288 | 157,902 | 유지 |
| `bring_plate.wav` | 3.480 | 167,118 | 신규 |
| `busy.wav` | 3.336 | 160,206 | 신규 |
| `cancelled.wav` | 2.496 | 119,886 | 신규 |
| `clarify_request.wav` | 3.192 | 153,294 | 신규 |
| `clear_complete.wav` | 3.072 | 147,534 | 신규 |
| `clear_hold.wav` | 2.976 | 142,926 | 신규 |
| `clear_plate.wav` | 3.120 | 149,838 | 신규 |
| `clear_table.wav` | 3.288 | 157,902 | 신규 |
| `complete.wav` | 3.168 | 152,142 | 유지 |
| `confirm_meal_complete.wav` | 3.000 | 144,078 | 신규 |
| `confirm_pour.wav` | 2.928 | 140,622 | 신규 |
| `confirmation_denied.wav` | 3.504 | 168,270 | 신규 |
| `error.wav` | 2.496 | 119,886 | 유지 |
| `llm_error.wav` | 2.952 | 141,774 | 신규 |
| `meal_1.wav` | 3.696 | 177,486 | 신규 |
| `meal_2.wav` | 3.744 | 179,790 | 신규 |
| `meal_3.wav` | 3.672 | 176,334 | 신규 |
| `meal_4.wav` | 3.696 | 177,486 | 신규 |
| `meal_complete.wav` | 3.120 | 149,838 | 신규 |
| `multiple_intents.wav` | 3.120 | 149,838 | 신규 |
| `no_active_task.wav` | 2.712 | 130,254 | 신규 |
| `people_limit.wav` | 3.528 | 169,422 | 신규 |
| `pour_complete.wav` | 3.096 | 148,686 | 신규 |
| `pour_grape.wav` | 3.264 | 156,750 | 신규 |
| `pour_orange.wav` | 3.432 | 164,814 | 신규 |
| `pour_water.wav` | 2.904 | 139,470 | 유지 |
| `release.wav` | 2.928 | 140,622 | 유지 |
| `release_failed.wav` | 3.096 | 148,686 | 신규 |
| `retry.wav` | 2.376 | 114,126 | 유지 |
| `seat_limit.wav` | 4.056 | 194,766 | 신규 |
| `set_seats.wav` | 3.792 | 182,094 | 신규 |
| `single_seat.wav` | 3.072 | 147,534 | 신규 |
| `stop.wav` | 2.928 | 140,622 | 유지 |
| `stop_pour.wav` | 2.952 | 141,774 | 수정 |
| `stop_requested.wav` | 2.904 | 139,470 | 신규 |
| `stopped.wav` | 2.640 | 126,798 | 신규 |
| `stt_error.wav` | 2.952 | 141,774 | 신규 |
| `task_failed.wav` | 3.576 | 171,726 | 신규 |
| `timeout.wav` | 3.336 | 160,206 | 신규 |
| `unsupported.wav` | 3.216 | 154,446 | 유지 |
| `wake.wav` | 2.496 | 119,886 | 유지 |
