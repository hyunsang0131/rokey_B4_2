"""지휘자 규칙 (ROS 없이 시험 가능한 순수 로직).

단계 (시나리오: 음성 세팅 → 식사 중 손동작 → 정리)
  READY  시작. 상차림(seat_setting)만 받음
  SETUP  RL 상차림 중
  MEAL   식사 중. 손동작 스택 작업 전부 + move_dish(RL 잡기) + clear_all(RL 정리)
  CLEAR  RL 정리 중
  DONE   정리 끝. 다시 상차림만 받음

누가 실행하나
  rl       seat_setting, clear_all, move_dish  (RealSense 1280x720 30fps)
  gesture  나머지 전부 (물 따르기·휴지·wipe·bring_dish·…)  (RealSense 640x480 15fps, 손동작 학습 조건)
"""
import math

READY, SETUP, MEAL, CLEAR, DONE = 'READY', 'SETUP', 'MEAL', 'CLEAR', 'DONE'
RL_TASKS = ('seat_setting', 'clear_all', 'move_dish')
# 로봇을 움직이지 않는 손동작 쪽 요청 (단계와 관계없이 넘김)
PASS_ANY_PHASE = ('cancel', 'resume')


def route(task, phase, allow_gesture_any_phase=False, source='', voice_only=(), after_done=()):
    """→ (대상, 이유). 대상: 'rl' | 'gesture' | 'both' | 'reject'. 이유는 reject 일 때 사람에게 할 말
    voice_only: 손동작으로 오면 무시할 작업 (12-03: 물은 음성 "N번 자리에 물 놔줘" 로만 — 🤙 오인식으로 물을 또 따랐음)
    after_done: 정리 끝(DONE) 뒤에도 받을 손동작 작업 (12-03: 다 치운 뒤 식탁 닦기)"""
    if task in voice_only and source == 'gesture':
        return 'reject', ''
    if task == 'cancel':
        return 'both', ''
    if task in PASS_ANY_PHASE:
        return 'gesture', ''
    if phase in (SETUP, CLEAR):
        return 'reject', '지금 상을 ' + ('차리는' if phase == SETUP else '치우는') + ' 중이에요'
    if task == 'seat_setting':
        if phase in (READY, DONE):
            return 'rl', ''
        return 'reject', '이미 상을 차렸어요. 다 드시면 치워 드릴게요'
    if task == 'clear_all':
        if phase == MEAL or allow_gesture_any_phase:
            return 'rl', ''
        return 'reject', '아직 차린 상이 없어요' if phase == READY else '이미 치웠어요'
    if phase == MEAL or allow_gesture_any_phase:
        return ('rl' if task == 'move_dish' else 'gesture'), ''
    if phase == DONE and task in after_done:
        return 'gesture', ''
    return 'reject', '먼저 상을 차려 주세요' if phase == READY else '오늘 식사는 끝났어요'


def seat_numbers(args, presets):
    """seat_setting 인자 → 자리 번호 목록.
    voice: {people_count, target_seats} 그대로. 손동작(세 손가락 콕): {seats: [[x,y],...]} → 가장 가까운 배치도 자리"""
    nums = args.get('target_seats')
    if not nums and args.get('people_count'):
        nums = list(range(1, int(args['people_count']) + 1))
    if not nums and args.get('seats'):
        nums = []
        for xy in args['seats']:
            n = min(presets, key=lambda k: math.dist(presets[k][:2], xy[:2]))
            if n not in nums:
                nums.append(n)
        nums.sort()
    return [int(n) for n in nums or []]


def after_rl(task, state):
    """RL 결과 → 다음 단계. state: done / blocked / failed / cancelled / aborted"""
    ok = state == 'done'
    if task == 'seat_setting':
        return MEAL if ok or state == 'blocked' else READY   # 일부만 놓였어도(blocked) 식사는 진행
    if task == 'clear_all':
        return DONE if ok else MEAL
    return MEAL                                                # move_dish


def gesture_busy(state_text):
    """ho_final 실행기 /assist/state 문자열 → 바쁜지. 'IDLE', 'OBSERVING …', 'DONE …', 'SAFETY_STOP …' 은 쉬는 중"""
    head = (state_text or '').split(' ', 1)[0]
    return head not in ('', 'IDLE', 'OBSERVING', 'DONE', 'SAFETY_STOP')
