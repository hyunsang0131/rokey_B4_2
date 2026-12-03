from assist_conductor import routing as R

P = {1: [400.0, -265.0], 2: [400.0, 265.0], 3: [670.0, 0.0]}


def test_scenario_order():
    assert R.route('seat_setting', R.READY) == ('rl', '')
    assert R.route('pour_water', R.READY)[0] == 'reject'           # 상차림 전 손동작 작업 안 함
    assert R.route('pour_water', R.MEAL) == ('gesture', '')
    assert R.route('bring_tissue', R.MEAL) == ('gesture', '')
    assert R.route('wipe_table', R.MEAL) == ('gesture', '')
    assert R.route('move_dish', R.MEAL) == ('rl', '')                # 그릇 옮기기는 RL 쪽 잡기
    assert R.route('clear_all', R.MEAL) == ('rl', '')
    assert R.route('seat_setting', R.MEAL)[0] == 'reject'            # 식사 중 다시 차리기 안 함
    assert R.route('pour_water', R.DONE)[0] == 'reject'
    assert R.route('seat_setting', R.DONE) == ('rl', '')


def test_busy_phases_reject_everything_but_cancel():
    for ph in (R.SETUP, R.CLEAR):
        for t in ('seat_setting', 'clear_all', 'move_dish', 'pour_water'):
            assert R.route(t, ph)[0] == 'reject'
        assert R.route('cancel', ph) == ('both', '')


def test_allow_any_phase_for_gesture_only_tests():
    assert R.route('pour_water', R.READY, allow_gesture_any_phase=True) == ('gesture', '')
    assert R.route('move_dish', R.READY, allow_gesture_any_phase=True) == ('rl', '')


def test_seat_numbers():
    assert R.seat_numbers({'people_count': 2, 'target_seats': [1, 2]}, P) == [1, 2]
    assert R.seat_numbers({'people_count': 3}, P) == [1, 2, 3]
    assert R.seat_numbers({'seats': [[650, 20], [390, -250], [660, -10]]}, P) == [1, 3]
    assert R.seat_numbers({}, P) == []


def test_after_rl():
    assert R.after_rl('seat_setting', 'done') == R.MEAL
    assert R.after_rl('seat_setting', 'blocked') == R.MEAL
    assert R.after_rl('seat_setting', 'failed') == R.READY
    assert R.after_rl('clear_all', 'done') == R.DONE
    assert R.after_rl('clear_all', 'failed') == R.MEAL
    assert R.after_rl('move_dish', 'failed') == R.MEAL


def test_gesture_busy():
    assert not R.gesture_busy('IDLE')
    assert not R.gesture_busy('OBSERVING — 손동작 기다리는 중')
    assert not R.gesture_busy('SAFETY_STOP — reset')
    assert R.gesture_busy('POUR_WATER {} (gesture)')
    assert not R.gesture_busy('')


def test_voice_only_and_after_done():
    vo, ad = ['pour_water'], ['wipe_table']
    assert R.route('pour_water', R.MEAL, False, 'gesture', vo, ad)[0] == 'reject'
    assert R.route('pour_water', R.MEAL, False, 'voice', vo, ad)[0] == 'gesture'
    assert R.route('wipe_table', R.DONE, False, 'gesture', vo, ad)[0] == 'gesture'
    assert R.route('bring_tissue', R.DONE, False, 'gesture', vo, ad)[0] == 'reject'
