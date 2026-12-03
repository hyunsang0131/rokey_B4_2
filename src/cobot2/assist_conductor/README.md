# assist_conductor — 지휘자 (손동작 스택 + RL 스택)

한 로봇에서 **RL 상차림 → 식사 중 손동작 작업 → RL 정리**를 차례로 하도록 요청을 나눈다.
두 스택의 코드는 섞지 않는다 (각자 실물에서 맞춘 값 그대로).

| 단계 | 받는 요청 | 실행기 | RealSense |
|---|---|---|---|
| READY / DONE | seat_setting (음성 "N명 세팅", 세 손가락 콕) | RL (`rl_task_manager`) | 1280x720 30fps |
| MEAL | 물·휴지·wipe·bring_dish 등 손동작 작업 | 손동작 (`task_manager`, ho_final) | 640x480 15fps |
| MEAL | move_dish (콕 → 두 손가락) | RL (그릇별 잡기) | 그 동안만 1280x720 |
| MEAL | clear_all (V / "전체 치우기") | RL | 1280x720 |

- RL 작업 동안 손동작 비전 컨테이너(vision-final)는 `docker pause`, 끝나면 되돌리고 손동작 실행기에 `resume`
  (홈 → 손 관찰 자세, RealSense 손동작 다시 켜짐).
- 한 번에 한 실행기만 움직인다. 바쁠 때 온 요청은 버린다 (음성이면 "지금 다른 일을 하고 있어요").
- 안전 정지(`/safety/stop`)는 두 실행기가 직접 받는다.

## 실행 (두 작업공간)

```bash
# 터미널 1: 손동작 스택 + 지휘자 (~/cobot2_integrate_ws, 브랜치 integrate/conductor)
ros2 launch assist_conductor two_stack.launch.py use_voice:=true
# 터미널 2: RL 스택 (~/cobot2_rl_ws, 브랜치 integrate/rl-stack)
ros2 launch assist_arm rl_stack.launch.py
```

`scripts/run_two_stack.sh` 가 두 터미널 환경(소스 순서)을 맞춰 준다.

## 시험 전에 확인할 것 (카메라 필요)
- RealSense 해상도 실행 중 변경: `ros2 param set /camera rgb_camera.color_profile 1280x720x30` 이 되는지.
  안 되면 지휘자 로그에 "해상도 변경 거부"가 나오고 해상도는 그대로 진행한다.
- RL 인식 컨테이너: `~/cobot2_rl_ws/scripts/rl_vision_container.sh` (한 번).
