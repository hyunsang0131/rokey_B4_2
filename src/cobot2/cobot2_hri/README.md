# cobot2_hri

팀 설계 v1.1 HRI 패키지 (고정 웹캠 손동작 `gesture_node`, 컵 수위 `pour_level_node`, 시험용 `fake_skill_server`·`fake_task_manager`).
실물 실행(`assist_special/launch/real_gesture.launch.py`)에서는 쓰지 않는다. 손동작 실행 경로는 `assist_arm` 의 `intent_node` 이다.

> 통합 브랜치(integrate/gesture-voice) 메모: `setup.py` 의 data_files 가 이 파일을 설치하도록 되어 있는데
> ho_final 에 파일이 없어 전체 `colcon build` 가 실패했다. 코드는 고치지 않고 이 문서 파일만 추가했다.
