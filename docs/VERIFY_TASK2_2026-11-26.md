# 작업 2 혼합 식기 정리와 세팅 검증

2026-11-26, 브랜치 `feat/v2.2-planner-db`.

## 구현

- `stack_on`에 따라 같은 종류 더미, 호환 더미, 빈 임시 자리를 모두 후보로 만든다. 실제 맨 위 종류, 최대 개수, 도달 범위를 확인한다.
- 세팅은 DB의 실제 맨 위 식기부터 꺼낸다. 필요한 식기가 묻혔으면 위 식기를 다른 더미나 임시 자리로 옮긴다. 위 식기도 필요한 종류이면 바로 자리에 놓을 수 있다.
- `Action.kind=relocate`는 자리 세팅 완료 이력에 넣지 않는다. 혼합 더미 높이는 아래 식기별 높이를 합산한다.
- 실패 후 복구는 비어 있고 도달 가능한 임시 자리를 선택해 재고를 기록한다. 세팅 실패 시 추가 음식 배치를 중단한다.
- 세팅으로 놓인 식기도 가짜 검출에 추가해 세팅 이후 정리를 반복해서 시험할 수 있다.

## 결과

- L1 단위 시험 **66개 통과**, ROS 패키지 **4개 빌드 완료**.
- 고정 시드 26으로 생성한 혼합 상태 1,000개가 모두 DONE. 최대 7동작. 매 단계에서 맨 위 집기, 재고 보존, 상태 반복 여부를 확인했다.
- L5 dry_run과 L6 두산 에뮬레이터에서 각각 혼합 더미 세팅 → 정리 **10사이클** 완료.
- 각 사이클의 초기 더미를 컵이 위를 막는 경우와 밥그릇이 국그릇 위에 있는 경우로 번갈아 재설정했다. 컵은 임시 자리로 옮겼으며, 밥그릇은 바로 세팅하고 국그릇을 꺼냈다. 정리 뒤 식기 종류별 총개수가 초기 재고와 같음을 확인했다.
- 추가 시험에서 밥그릇 더미가 가득 차면 국그릇 더미 위를 사용했고, 더미가 모두 가득 차면 임시 자리를 사용했다.
- 임시 자리까지 가득 찬 세팅은 가능한 밥그릇 1개를 놓은 뒤 국그릇을 꺼내기 전에 BLOCKED로 끝났다.
- 에뮬레이터의 도달 범위 알람 1206은 0건. 세팅은 약 31초 또는 컵 임시 이동 포함 42.5초, 정리는 약 35.3초였다.

## 실행 환경과 범위

ROS_DOMAIN_ID는 dry_run 79, 에뮬레이터 87이며 LOCALHOST 검색 범위를 사용했다. ASSIST_ARM_DB는 각 검증 폴더의 임시 DB다. sod2 환경과 저장소 install을 불러온 뒤 sodvir의 mode=virtual, host와 rt_host=127.0.0.1, camera=false를 사용했다. RViz를 함께 띄웠다.

시험용 자리 템플릿은 밥그릇·국그릇 2종, 자리 좌표 [650, 0]으로 설정했다. 테스트 설정과 DB 초기화는 검증 폴더에만 적용했다. 물체·카메라 검출은 가짜 데이터다. 실물 파지와 접촉의 확인은 이후 실물 단계에 해당한다.

재현 스크립트와 원본 로그는 `/home/lhs/rokey_B4_2-review-task2`에 있다. ROS 패키지 디렉터리에서 새 DB 경로를 준비하고 `bash /home/lhs/rokey_B4_2-review-task2/run.sh dry` 또는 `emu`로 실행한다. 기존 검증 결과 보존을 위해 복사한 폴더에서 실행한다.

## dry_run inventory.py episodes 24

```text
#24 2026-11-26T18:57:56 set_table (rule) → BLOCKED 동작 1 seat1:soup_bowl:no_space
   ✓ pick         rice_bowl  stack_B →  OK
   ✓ place        rice_bowl  stack_B → seat1:rice_bowl OK
#23 2026-11-26T18:57:55 clear (rule) → DONE 동작 1
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place        soup_bowl  seat1 → temp_1 OK
#22 2026-11-26T18:57:54 clear (rule) → DONE 동작 1
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_A OK
#21 2026-11-26T18:57:53 set_table (rule) → DONE 동작 2
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
#20 2026-11-26T18:57:51 clear (rule) → DONE 동작 2
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_B OK
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place_stack  soup_bowl  seat1 → stack_A OK
#19 2026-11-26T18:57:51 set_table (rule) → DONE 동작 2
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
#18 2026-11-26T18:57:49 clear (rule) → DONE 동작 2
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_B OK
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place_stack  soup_bowl  seat1 → stack_A OK
#17 2026-11-26T18:57:48 set_table (rule) → DONE 동작 3
   ✓ pick         cup        stack_A →  OK
   ✓ place        cup        stack_A → temp_1 OK
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
#16 2026-11-26T18:57:46 clear (rule) → DONE 동작 2
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_B OK
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place_stack  soup_bowl  seat1 → stack_A OK
#15 2026-11-26T18:57:46 set_table (rule) → DONE 동작 2
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
#14 2026-11-26T18:57:44 clear (rule) → DONE 동작 2
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_B OK
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place_stack  soup_bowl  seat1 → stack_A OK
#13 2026-11-26T18:57:43 set_table (rule) → DONE 동작 3
   ✓ pick         cup        stack_A →  OK
   ✓ place        cup        stack_A → temp_1 OK
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
#12 2026-11-26T18:57:41 clear (rule) → DONE 동작 2
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_B OK
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place_stack  soup_bowl  seat1 → stack_A OK
#11 2026-11-26T18:57:41 set_table (rule) → DONE 동작 2
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
#10 2026-11-26T18:57:39 clear (rule) → DONE 동작 2
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_B OK
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place_stack  soup_bowl  seat1 → stack_A OK
#9 2026-11-26T18:57:38 set_table (rule) → DONE 동작 3
   ✓ pick         cup        stack_A →  OK
   ✓ place        cup        stack_A → temp_1 OK
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
#8 2026-11-26T18:57:36 clear (rule) → DONE 동작 2
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_B OK
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place_stack  soup_bowl  seat1 → stack_A OK
#7 2026-11-26T18:57:36 set_table (rule) → DONE 동작 2
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
#6 2026-11-26T18:57:33 clear (rule) → DONE 동작 2
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_B OK
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place_stack  soup_bowl  seat1 → stack_A OK
#5 2026-11-26T18:57:33 set_table (rule) → DONE 동작 3
   ✓ pick         cup        stack_A →  OK
   ✓ place        cup        stack_A → temp_1 OK
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
#4 2026-11-26T18:57:31 clear (rule) → DONE 동작 2
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_B OK
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place_stack  soup_bowl  seat1 → stack_A OK
#3 2026-11-26T18:57:30 set_table (rule) → DONE 동작 2
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
#2 2026-11-26T18:57:28 clear (rule) → DONE 동작 2
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_B OK
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place_stack  soup_bowl  seat1 → stack_A OK
#1 2026-11-26T18:57:28 set_table (rule) → DONE 동작 3
   ✓ pick         cup        stack_A →  OK
   ✓ place        cup        stack_A → temp_1 OK
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
```

## 에뮬레이터 inventory.py episodes 24

```text
#24 2026-11-26T19:11:35 set_table (rule) → BLOCKED 동작 1 seat1:soup_bowl:no_space
   ✓ pick         rice_bowl  stack_B →  OK
   ✓ place        rice_bowl  stack_B → seat1:rice_bowl OK
#23 2026-11-26T19:11:16 clear (rule) → DONE 동작 1
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place        soup_bowl  seat1 → temp_1 OK
#22 2026-11-26T19:10:58 clear (rule) → DONE 동작 1
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_A OK
#21 2026-11-26T19:10:27 set_table (rule) → DONE 동작 2
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
#20 2026-11-26T19:09:51 clear (rule) → DONE 동작 2
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_B OK
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place_stack  soup_bowl  seat1 → stack_A OK
#19 2026-11-26T19:09:20 set_table (rule) → DONE 동작 2
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
#18 2026-11-26T19:08:44 clear (rule) → DONE 동작 2
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_B OK
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place_stack  soup_bowl  seat1 → stack_A OK
#17 2026-11-26T19:08:01 set_table (rule) → DONE 동작 3
   ✓ pick         cup        stack_A →  OK
   ✓ place        cup        stack_A → temp_1 OK
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
#16 2026-11-26T19:07:26 clear (rule) → DONE 동작 2
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_B OK
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place_stack  soup_bowl  seat1 → stack_A OK
#15 2026-11-26T19:06:54 set_table (rule) → DONE 동작 2
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
#14 2026-11-26T19:06:18 clear (rule) → DONE 동작 2
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_B OK
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place_stack  soup_bowl  seat1 → stack_A OK
#13 2026-11-26T19:05:36 set_table (rule) → DONE 동작 3
   ✓ pick         cup        stack_A →  OK
   ✓ place        cup        stack_A → temp_1 OK
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
#12 2026-11-26T19:05:00 clear (rule) → DONE 동작 2
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_B OK
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place_stack  soup_bowl  seat1 → stack_A OK
#11 2026-11-26T19:04:29 set_table (rule) → DONE 동작 2
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
#10 2026-11-26T19:03:53 clear (rule) → DONE 동작 2
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_B OK
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place_stack  soup_bowl  seat1 → stack_A OK
#9 2026-11-26T19:03:10 set_table (rule) → DONE 동작 3
   ✓ pick         cup        stack_A →  OK
   ✓ place        cup        stack_A → temp_1 OK
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
#8 2026-11-26T19:02:34 clear (rule) → DONE 동작 2
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_B OK
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place_stack  soup_bowl  seat1 → stack_A OK
#7 2026-11-26T19:02:03 set_table (rule) → DONE 동작 2
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
#6 2026-11-26T19:01:27 clear (rule) → DONE 동작 2
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_B OK
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place_stack  soup_bowl  seat1 → stack_A OK
#5 2026-11-26T19:00:44 set_table (rule) → DONE 동작 3
   ✓ pick         cup        stack_A →  OK
   ✓ place        cup        stack_A → temp_1 OK
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
#4 2026-11-26T19:00:08 clear (rule) → DONE 동작 2
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_B OK
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place_stack  soup_bowl  seat1 → stack_A OK
#3 2026-11-26T18:59:37 set_table (rule) → DONE 동작 2
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
#2 2026-11-26T18:59:01 clear (rule) → DONE 동작 2
   ✓ pick         rice_bowl  seat1 →  OK
   ✓ place_stack  rice_bowl  seat1 → stack_B OK
   ✓ pick         soup_bowl  seat1 →  OK
   ✓ place_stack  soup_bowl  seat1 → stack_A OK
#1 2026-11-26T18:58:18 set_table (rule) → DONE 동작 3
   ✓ pick         cup        stack_A →  OK
   ✓ place        cup        stack_A → temp_1 OK
   ✓ pick         rice_bowl  stack_A →  OK
   ✓ place        rice_bowl  stack_A → seat1:rice_bowl OK
   ✓ pick         soup_bowl  stack_A →  OK
   ✓ place        soup_bowl  stack_A → seat1:soup_bowl OK
```
