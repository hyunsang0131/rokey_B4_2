# rokey_B4_2


이 PC에서 돌린 식사 도우미 로봇(ROS2 Jazzy, 두산 M0609) 최종 스택 실행 로그로 리허설 성공률을 세 줘. 파일은 읽기만 하고 아무것도 수정·삭제·실행하지 마.
1. 팀 저장소 rokey_B4_2의 ho_finalfinal / ho_finalfinal_rl 클론 위치를 찾고, scripts/run_two_stack.sh와 launch 파일에서 로그가 어디에 쌓이는지 확인해(logs/ 폴더, ~/.ros/log 등).
2. 12-03 이후 실물 실행 회차를 날짜·시각별로 나열해.
3. 회차마다 지휘자(assist_conductor)가 받은 작업(seat_setting, pour_water, bring_tissue, wipe, move_dish, clear_all, stop)과 각 결과(성공/실패/중단)와 실패 원인 한 줄을 표로 정리해.
4. 마지막에 작업별로 "n회 시도 중 m회 성공" 요약을 줘. 로그로 확인되지 않는 건 추정하지 말고 "근거 없음"으로 적어.







로그 파일을 읽기만 해서 셌어요. 팀 저장소의 어떤 파일도 고치거나 지우거나 실행하지 않았고, 분석 스크립트는 제 임시 폴더에서만 돌렸어요.

1. 클론 위치와 로그 위치

클론 위치 (둘 다 hyunsang0131/rokey_B4_2)

브랜치	클론 위치	비고
ho_finalfinal	~/cobot2_integrate_ws	체크아웃 브랜치 integrate/conductor(42e75cd1). origin/ho_finalfinal과 같은 커밋이에요
ho_finalfinal_rl	~/cobot2_rl_ws	체크아웃 브랜치 integrate/rl-stack(17a404af). origin/ho_finalfinal_rl과 같은 커밋이에요

~/cobot2_rl_ws에는 지난번에 제가 넣은 RL 판단 기록 변경이 아직 커밋 안 된 채로 있어요. 이 변경은 12-07 이후에 생겼으니, 아래 로그를 만든 코드와는 상관없어요. ~/corecode/rokey_B4_2도 같은 저장소 클론이지만 실물 실행에는 쓰지 않았어요.

로그 위치 (scripts/run_two_stack.sh 15~19, 37, 47번째 줄)

손동작 스택 + 지휘자: ~/data/integ_1130/logs/two_<월일_시분초>_<move|dry>.log. ros2 launch assist_conductor two_stack.launch.py 출력을 그대로 저장해요(tee).
RL 스택: ~/data/integ_1130/logs/rl_<같은 시각>_….log
최근 실행: latest.log, latest_rl.log가 마지막 실행 로그를 가리켜요.
ROS 기본 로그: launch 파일의 노드는 모두 output='screen'이라 위 파일에 함께 담겨요. ROS 기본 로그는 따로 ~/.ros/log/에도 쌓여요.
RL 결과: rl_stack.launch.py가 ~/data/assist_arm_rl/assist_arm.db에도 기록해요.
2. 12-03 이후 실물 실행 회차

로그는 모두 60회이고, 전부 move(실제 동작)예요. dry 실행은 없어요.

작업이 있었던 회차: 29회. 아래 3번 표에 나와요.
작업 기록이 없는 회차: 31회. 대부분 몇십 초 만에 끝난 재시작이에요.
12-03: 16:40(4.6분, 안전 정지 1회만), 17:46, 18:11, 19:11(16분), 19:32, 19:37, 19:43, 19:48, 19:54, 20:45, 21:02, 21:07
12-04: 10:41, 15:00, 15:04
12-05: 12:49, 12:51, 13:19, 13:31, 13:32, 13:32, 13:38, 14:08, 14:12, 14:22, 14:31
12-06: 13:59, 14:03, 14:55, 15:38, 16:51
3. 회차별 작업과 결과

결과 판정 기준

RL 작업(seat_setting, move_dish, clear_all): 지휘자 로그 RL <작업> → done이면 성공, blocked나 failed면 실패예요.
손동작 스택 작업(pour_water, bring_tissue, wipe): 실행기의 완료 안내("드세요" / "여기 있어요" / "다 닦았어요")가 나오면 성공이에요.
중단: 결과 줄이 나오기 전에 안전 정지가 걸렸거나 로그가 끝난 경우예요.
이 판정은 로그 신호 기준이에요. 실제로 물건이 제대로 놓였는지를 사람이 확인한 기록은 아니에요.
회차	시각	작업	요청 경로	결과	실패 원인
12-03 16:39	16:39:41	stop	생존 신호(pose_node)	정지됨	
	16:40:06	seat_setting	음성	중단	정지 신호
12-03 16:45	16:48:49	seat_setting	손동작	실패	포크를 3번 못 쥠(빈손, 손가락 폭 36.9 mm)
	16:52:24	wipe	손동작	성공	
	16:54:52	bring_tissue	손동작	성공	
	16:56:00	pour_water	손동작	성공	
	17:00:56	clear_all	근거 없음	실패	fork:uncertain
	17:03:54	move_dish	콕	성공	
	17:28:40	wipe	손동작	중단	결과 줄 없이 실행 종료
12-03 17:30	17:33:50	seat_setting	손동작	실패	수저 자리 미확인, 그릇 재고 부족(out_of_stock)
12-03 17:49	17:52:52	seat_setting	근거 없음	성공	
	18:00:07	move_dish	콕	실패	목적지에 손이 닿지 않아요
	18:02:16	move_dish	콕	실패	목적지가 임시 칸과 겹쳐요
	18:04:39	bring_tissue	손동작	성공	
	18:06:21	pour_water	손동작	실패	목표 자세 미도달 77.7 mm
12-03 18:12	18:17:15	seat_setting	근거 없음	성공	
	18:24:06	move_dish	콕	실패	목적지 근처에 다른 물체가 있어요
	18:25:44	move_dish	콕	성공	
	18:27:53	pour_water	손동작	실패	따르는 자세가 안 나옴(팔이 안 닿음)
	18:31:06 / 18:34:45	pour_water ×2	손동작	성공 ×2	
	18:38:43	clear_all	근거 없음	성공	
12-03 20:04	20:07:37	seat_setting	음성	성공	
	20:12:46	bring_tissue	손동작	성공	
	20:14:59	pour_water	음성	성공	
	20:18:53	move_dish	콕	성공	
	20:20:28	wipe	손동작	성공	
	20:23:07	clear_all	근거 없음	실패	PERCEPTION_FAIL
12-03 20:39 (치우기 연습)	20:43:45	clear_all	근거 없음	실패	두산 관절 이동 명령 실패
12-03 20:47 (치우기 연습)	20:50:13	clear_all	근거 없음	성공	
	21:00:18	wipe	손동작	성공	
	21:02:13	stop	엄지척	정지됨	
12-03 21:07	21:10:59	seat_setting	음성	성공	
	21:16:17	bring_tissue	손동작	성공	
	21:18:17	pour_water	음성	성공	
	21:21:40	move_dish	콕	성공	
	21:24:07	clear_all	음성	성공	
	21:34:01	wipe	손동작	성공	
	21:36:06	stop	엄지척	정지됨	
12-04 09:53	09:56~10:20	seat_setting, bring_tissue ×2, pour_water, clear_all, wipe	음성/손동작	6개 모두 성공	
12-04 10:23	10:26~10:37	seat_setting, move_dish, clear_all, wipe	음성/콕/손동작	4개 모두 성공	
12-04 10:53	10:56:23	seat_setting	음성	성공	
	11:01:56	bring_tissue	손동작	성공	
	11:04:18	pour_water	음성	성공	
	11:09:03	move_dish	콕	실패	가리킨 곳 근처에 그릇이 없어요
	11:10:48	pour_water	음성	성공	
	11:14:44	clear_all	음성	성공	
	11:28:43	wipe	손동작	성공	
12-04 11:50	11:52~12:13	seat_setting, bring_tissue, pour_water, clear_all, wipe	음성/손동작	5개 모두 성공	
	12:16:06	stop	엄지척	정지됨	
12-04 12:26	12:29:40	stop	엄지척	정지됨	
	12:32:26	seat_setting	음성	성공	
	12:36:04	pour_water	음성	성공	
	12:40:11	move_dish	콕	실패	가리킨 곳 근처에 그릇이 없어요
	12:41:36	move_dish	콕	성공	
	12:43:41	clear_all	음성	성공	
	12:49:26	wipe	손동작	성공	
	12:52:17	stop	엄지척	정지됨	
12-04 14:02	14:05~14:31	seat_setting, bring_tissue, pour_water, move_dish, clear_all, wipe	음성/콕/손동작	6개 모두 성공	
	14:34:54	stop	엄지척	정지됨	
12-04 15:10	15:13:24	seat_setting	음성	성공	
	15:19:10	pour_water	음성	성공	
	15:22:56	bring_tissue	손동작	성공	
	15:26:02	move_dish	콕	실패	목적지 근처에 다른 물체가 있어요
	15:27:43	move_dish	콕	성공	
	15:30:03	clear_all	음성	성공	
	15:41:27	wipe	손동작	성공	
	15:43:34	stop	엄지척	정지됨	
12-05 13:22	13:25:55	seat_setting	음성	중단	결과 줄 없이 실행 종료(원인 근거 없음)
12-05 13:39	13:42~13:53	seat_setting, pour_water, bring_tissue, move_dish	음성/손동작/콕	4개 모두 성공	
12-05 14:16	14:19:21	seat_setting	근거 없음	중단	결과 줄 없이 실행 종료(원인 근거 없음)
12-05 14:26	14:28:54	seat_setting	음성	중단	결과 줄 없이 실행 종료(원인 근거 없음)
12-05 14:31	14:34~15:03	seat_setting, pour_water, bring_tissue ×2, move_dish, clear_all, wipe	음성/손동작/콕	7개 모두 성공	
	15:05:30 / 15:06:53	stop ×2	엄지척	정지됨 ×2	
12-06 14:16	14:20~14:32	seat_setting, pour_water, bring_tissue, move_dish	음성/손동작/콕	4개 모두 성공	
	14:35:44	clear_all	음성	실패	fork:out_of_reach
	14:46:02	clear_all	음성	실패	fork:out_of_reach
12-06 14:58	15:01:07	seat_setting	음성	중단	결과 줄 없이 실행 종료(원인 근거 없음)
12-06 15:03	15:07~15:22	seat_setting, pour_water, bring_tissue, move_dish, clear_all	음성/손동작/콕	5개 모두 성공	
	15:32:48	wipe	손동작	실패	닦는 중 위아래 힘 +5.6 N, 닿은 것으로 보고 멈춤
12-06 15:56	16:01~16:14	seat_setting, pour_water, bring_tissue, move_dish	음성/손동작/콕	4개 모두 성공	
	16:17:44	clear_all	음성	실패	soup_bowl:uncertain
	16:30:22	wipe	손동작	성공	
	16:32:31	stop	엄지척	정지됨	
12-06 16:55	16:58~17:14	seat_setting, pour_water, bring_tissue, move_dish ×2	음성/손동작/콕	5개 모두 성공	
12-06 17:19	17:22~17:34	seat_setting, pour_water, bring_tissue, move_dish	음성/손동작/콕	4개 모두 성공	
	17:39:32	clear_all	음성	실패	손끝 높이 하한(TCP z 69.7 mm)
12-07 08:24	08:27~08:38	seat_setting, pour_water, bring_tissue, move_dish	음성/손동작/콕	4개 모두 성공	
	08:41:06	clear_all	음성	중단	결과 줄 없이 실행 종료(원인 근거 없음)
12-07 08:48	08:50~09:15	seat_setting, pour_water, bring_tissue, move_dish, clear_all, wipe	음성/손동작/콕	6개 모두 성공	
	09:17:13	stop	엄지척	정지됨	
요청 경로 "근거 없음": 그 회차 로그에 요청 줄(음성 인식이나 손동작 인식)이 없는 경우예요. 예를 들어 clear_now.sh로 보냈을 수 있지만, 확인할 수 없어요.
지휘자가 거절했거나 무시한 요청 26건은 시도로 세지 않았어요. 단계가 맞지 않아 거절한 게 16건이고, 이미 다른 작업 중이라 무시한 게 10건이에요(대부분 닦기 요청).
4. 작업별 요약
작업	결과
seat_setting	27회 시도 중 20회 성공 (실패 2, 중단 5. 중단 중 4회는 결과 줄 없이 실행 종료, 원인 근거 없음)
pour_water	23회 시도 중 21회 성공 (실패 2, 둘 다 12-03 자세 문제)
bring_tissue	20회 시도 중 20회 성공
wipe	16회 시도 중 14회 성공 (실패 1, 중단 1)
move_dish	24회 시도 중 18회 성공 (실패 6: 목적지에 물체 있음 2, 가리킨 곳에 그릇 없음 2, 손 안 닿음 1, 임시 칸과 겹침 1)
clear_all	21회 시도 중 13회 성공 (실패 7, 중단 1)
stop	지휘자 기준: 근거 없음. 정지는 지휘자를 거치지 않고 안전 감시 노드(safety_monitor)가 처리해요. 안전 감시 기준으로는 정지 13회(엄지척 11, 생존 신호 끊김 2)이고, 13회 모두 실행기가 "/safety/stop 수신 → 현재 작업 중단"을 기록했어요

참고할 점

12-04와 12-07 08:48처럼 전체 시나리오(세팅 → 물 → 휴지 → 옮기기 → 정리 → 닦기)를 끝까지 한 회차는 작업이 모두 성공했어요.
실패는 12-03 초기 회차와 12-06의 clear_all(포크·국그릇 인식, 높이 하한)에 몰려 있어요.
