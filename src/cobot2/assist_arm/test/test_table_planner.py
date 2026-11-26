"""table_planner 단위 시험 (ROS·로봇 없이): python3 -m pytest test/ -q   (assist_arm 패키지 폴더에서)"""
import os
import sys
from copy import deepcopy

import pytest
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from assist_arm.execution.table_planner import (  # noqa: E402
    ACT, BLOCKED, DONE, EATING, PERCEPTION_FAIL, SEAT_DONE, History, TablePlanner, seat_slots)

LAYOUT = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), '..', 'config', 'table_layout.yaml')))
WORKSPACE = LAYOUT['planner_workspace']
SEAT1 = [600.0, -150.0]
SEAT2 = [600.0, 150.0]


def det(cls, x, y):
    return {'cls': cls, 'xyz': [x, y, 0.0], 'score': 0.9, 'fill': 0.0}


def slot(seat, item):
    return next(xy for it, xy in seat_slots(LAYOUT, seat) if it == item)


@pytest.fixture
def planner():
    return TablePlanner(LAYOUT, WORKSPACE)


def test_done_when_nothing_to_clear(planner):
    r = planner.next_action([det('water_bottle', 500, 0)], {}, mode='clear')   # 물병은 정리 대상 아님
    assert r.status == DONE


def test_detect_failure(planner):
    assert planner.next_action(None, {}).status == PERCEPTION_FAIL


def test_holding_blocks_planning(planner):
    r = planner.next_action([det('rice_bowl', 500, 0)], {}, holding='rice_bowl')
    assert r.status == BLOCKED and r.reason.startswith('holding')


def test_rice_bowl_goes_to_its_stack(planner):
    r = planner.next_action([det('rice_bowl', 500, -100)], {})
    assert r.status == ACT
    a = r.action
    assert a.item == 'rice_bowl' and a.dst == 'stack_B' and a.dst_site == 'stack' and a.dst_count == 0


def test_stack_count_and_top_from_inventory(planner):
    r = planner.next_action([det('soup_bowl', 500, -100)], {'stack_A': ['soup_bowl', 'soup_bowl']})
    assert r.action.dst == 'stack_A' and r.action.dst_count == 2 and r.action.dst_top_type == 'soup_bowl'


def test_bowl_classified_by_seat_template(planner):
    seats = {1: {'xy': SEAT1, 'state': SEAT_DONE}}
    xy = slot(SEAT1, 'rice_bowl')
    r = planner.next_action([det('bowl', xy[0] + 20, xy[1])], {}, seats=seats)
    assert r.action.item == 'rice_bowl' and r.action.dst == 'stack_B'


def test_unknown_bowl_goes_to_temp(planner):
    r = planner.next_action([det('bowl', 450, 300)], {})
    assert r.status == ACT and r.action.item == 'bowl' and r.action.dst_site == 'temp'


def test_eating_seat_is_not_touched(planner):
    seats = {1: {'xy': SEAT1, 'state': EATING}, 2: {'xy': SEAT2, 'state': SEAT_DONE}}
    near1 = slot(SEAT1, 'rice_bowl')
    near2 = slot(SEAT2, 'rice_bowl')
    r = planner.next_action([det('rice_bowl', *near1), det('rice_bowl', *near2)], {}, seats=seats)
    assert r.action.src == 'seat2'
    r = planner.next_action([det('rice_bowl', *near1)], {}, seats=seats)
    assert r.status == DONE          # 먹는 중인 자리 것만 남음 → 이번 작업 대상 없음


def test_blocked_when_out_of_workspace(planner):
    r = planner.next_action([det('rice_bowl', 1500, 0)], {})
    assert r.status == BLOCKED and 'out_of_workspace' in r.reason


def test_blocked_when_storage_full(planner):
    full = {'stack_A': ['plate'], 'stack_B': ['rice_bowl'] * 4, 'stack_C': ['plate'],
            'temp_1': ['x'], 'temp_2': ['x'], 'temp_3': ['x'], 'temp_4': ['x']}
    r = planner.next_action([det('rice_bowl', 500, 0)], full)
    assert r.status == BLOCKED and 'no_space' in r.reason


def test_full_stack_falls_back_to_temp(planner):
    r = planner.next_action([det('rice_bowl', 500, 0)], {'stack_B': ['rice_bowl'] * 4})
    assert r.action.dst_site == 'temp'


def test_vanished_without_pick_is_perception_fail(planner):
    h = History(prev_dets=[det('rice_bowl', 500, 0)])
    assert planner.next_action([], {}, history=h).status == PERCEPTION_FAIL


def test_vanished_with_pick_record_is_done(planner):
    h = History(prev_dets=[det('rice_bowl', 500, 0)], picked=[('rice_bowl', [500, 0])])
    assert planner.next_action([], {}, history=h).status == DONE


def test_rule_picks_closest_to_robot(planner):
    r = planner.next_action([det('rice_bowl', 700, 0), det('soup_bowl', 400, 0)], {})
    assert r.action.item == 'soup_bowl'


def test_policy_hook_overrides_rule(planner):
    planner.policy = lambda obs, cands: 0          # 후보는 검출 순서 → 0번 = 먼 rice_bowl (규칙이면 soup_bowl)
    r = planner.next_action([det('rice_bowl', 700, 0), det('soup_bowl', 400, 0)], {})
    assert r.action.item == 'rice_bowl'


def test_set_table_far_seat_first_then_done(planner):
    seats = {1: {'xy': [450.0, -100.0], 'state': 'EMPTY'}, 2: {'xy': [650.0, 100.0], 'state': 'EMPTY'}}
    storage = {'stack_B': ['rice_bowl'] * 4, 'stack_C': ['plate'] * 4, 'holder_spoon': ['spoon'] * 4,
               'holder_fork': ['fork'] * 4}
    LAYOUT_SET = dict(LAYOUT)
    LAYOUT_SET['seat_layout'] = [{'item': 'rice_bowl', 'offset': [80.0, -60.0], 'from': 'rack'},
                                 {'item': 'spoon', 'offset': [20.0, -150.0], 'from': 'rack'}]
    p = TablePlanner(LAYOUT_SET, WORKSPACE)
    h = History()
    order = []
    for _ in range(10):
        r = p.next_action([], storage, seats=seats, mode='set_table', history=h)
        if r.status != ACT:
            break
        k = int(r.action.dst.split(':')[0][4:])
        order.append(k)
        h.placed.add((k, r.action.item))
    assert r.status == DONE and order[:2] == [2, 2] and len(order) == 4


def test_set_table_out_of_stock_blocks(planner):
    seats = {1: {'xy': SEAT1, 'state': 'EMPTY'}}
    r = planner.next_action([], {}, seats=seats, mode='set_table')
    assert r.status == BLOCKED and 'out_of_stock' in r.reason


def test_unknown_mode_raises(planner):
    with pytest.raises(ValueError):
        planner.next_action([], {}, mode='dance')


def test_clear_exposes_same_compatible_and_temp_candidates(planner):
    captured = []
    planner.policy = lambda obs, candidates: captured.extend(candidates) or 0
    planner.next_action([det('rice_bowl', 550, 0)],
                        {'stack_A': ['soup_bowl'], 'stack_B': ['rice_bowl']})
    assert {a.dst for a in captured} == {'stack_A', 'stack_B', 'stack_C', 'temp_1', 'temp_2', 'temp_3', 'temp_4'}
    assert captured[0].dst == 'stack_B'
    assert captured[-1].dst == 'stack_C'                 # 다른 종류의 빈 더미는 마지막 후보


@pytest.mark.parametrize(('item', 'below', 'expected'), [
    ('rice_bowl', 'soup_bowl', True),
    ('soup_bowl', 'rice_bowl', False),
    ('plate', 'rice_bowl', False),
    ('rice_bowl', 'plate', False),
    ('spoon', 'spoon', False),
])
def test_stack_compatibility_uses_actual_top(planner, item, below, expected):
    destinations = planner.destinations(item, {'stack_A': [below]})
    assert any(dst[0] == 'stack_A' for dst in destinations) == expected


def test_full_stacks_and_unreachable_destinations_are_excluded(planner):
    inv = {'stack_A': ['soup_bowl'] * 4, 'stack_B': ['rice_bowl'] * 4, 'stack_C': ['plate']}
    assert {dst[1] for dst in planner.destinations('rice_bowl', inv)} == {'temp'}
    planner.workspace = {'min': [400, -450], 'max': [800, 450]}
    assert planner.destinations('rice_bowl', inv) == []


def test_custom_stack_on_and_legacy_default():
    layout = deepcopy(LAYOUT)
    del layout['storage']['stack_on']
    assert TablePlanner(layout).destinations('rice_bowl', {'stack_A': ['soup_bowl']})[1][0] == 'stack_A'
    layout['storage']['stack_on'] = {'rice_bowl': ['rice_bowl']}
    assert all(dst[0] != 'stack_A' for dst in TablePlanner(layout).destinations(
        'rice_bowl', {'stack_A': ['soup_bowl']}))


def test_set_table_offers_top_blocker_directly_to_needed_seat():
    layout = deepcopy(LAYOUT)
    layout['seat_layout'] = [{'item': 'soup_bowl'}, {'item': 'rice_bowl', 'offset': [0, 120]}]
    p = TablePlanner(layout, WORKSPACE)
    result = p.next_action([], {'stack_A': ['soup_bowl', 'rice_bowl']},
                           seats={1: {'xy': SEAT1}}, mode='set_table')
    assert result.action.item == 'rice_bowl'
    assert result.action.dst == 'seat1:rice_bowl' and result.action.kind == 'move'


def test_set_table_cannot_relocate_without_free_compatible_place():
    layout = deepcopy(LAYOUT)
    layout['seat_layout'] = [{'item': 'soup_bowl'}]
    p = TablePlanner(layout, WORKSPACE)
    inv = {'stack_A': ['soup_bowl', 'cup'], 'stack_B': ['rice_bowl'], 'stack_C': ['plate'],
           **{name: ['cup'] for name in p._places('temp_slots')}}
    result = p.next_action([], inv, seats={1: {'xy': SEAT1}}, mode='set_table')
    assert result.status == BLOCKED and 'no_space' in result.reason


def test_empty_other_type_stack_is_last_resort(planner):
    """임시 자리가 모두 차면 다른 종류의 빈 더미를 임시로 쓴다 (검토 4번)"""
    temps = {name: ['cup'] for name in planner._places('temp_slots')}
    r = planner.next_action([det('cup', 500, 0)], {**temps, 'stack_A': ['soup_bowl']})
    assert r.status == ACT and r.action.dst_site == 'stack' and r.action.dst in ('stack_B', 'stack_C')
    r = planner.next_action([det('cup', 500, 0)], {'stack_A': ['soup_bowl']})
    assert r.action.dst_site == 'temp'                    # 임시 자리가 있으면 빌리지 않음


def test_set_table_dead_end_uses_empty_other_stack():
    layout = deepcopy(LAYOUT)
    layout['seat_layout'] = [{'item': 'plate'}]
    p = TablePlanner(layout, WORKSPACE)
    inv = {'stack_A': ['plate', 'cup'], **{name: ['soup_bowl'] for name in p._places('temp_slots')}}
    r = p.next_action([], inv, seats={1: {'xy': SEAT1}}, mode='set_table')
    assert r.status == ACT and r.action.kind == 'relocate' and r.action.item == 'cup'
    assert r.action.dst in ('stack_B', 'stack_C')


def _slot(item, seat=SEAT1):
    return next(xy for it, xy in seat_slots(LAYOUT, seat, rack_only=False) if it == item)


def test_set_table_skips_dishes_already_on_table(planner):
    """이미 놓인 식기는 다시 놓지 않는다 (검토 3번)"""
    inv = {'stack_B': ['rice_bowl'], 'stack_C': ['plate'], 'holder_spoon': ['spoon'], 'holder_fork': ['fork']}
    xy = _slot('rice_bowl')
    dets = [det('bowl', xy[0], xy[1])]                   # 종류 모르는 그릇도 자리 위치로 판정
    seats = {1: {'xy': SEAT1}}
    h = History()
    items = []
    while True:
        r = planner.next_action(dets, inv, seats=seats, mode='set_table', history=h)
        if r.status != ACT:
            break
        a = r.action
        inv[a.src].pop()
        h.placed.add((1, a.item))
        items.append(a.item)
    assert r.status == DONE and 'rice_bowl' not in items and sorted(items) == ['fork', 'plate', 'spoon']


def test_set_table_does_not_place_on_occupied_slot(planner):
    xy = _slot('plate')
    inv = {'stack_C': ['plate']}
    layout_seats = {1: {'xy': SEAT1}}
    p = TablePlanner({**LAYOUT, 'seat_layout': [{'item': 'plate', 'offset': [80.0, 70.0]}]}, WORKSPACE)
    r = p.next_action([det('cup', xy[0] + 20, xy[1])], inv, seats=layout_seats, mode='set_table')
    assert r.status == BLOCKED and 'seat1:plate:occupied_by_cup' in r.reason
    far = [det('cup', xy[0] + 200, xy[1])]                # 자리에서 먼 물체는 상관없음
    assert p.next_action(far, inv, seats=layout_seats, mode='set_table').status == ACT


def test_set_table_without_observation_is_perception_fail(planner):
    r = planner.next_action(None, {'stack_B': ['rice_bowl']}, seats={1: {'xy': SEAT1}}, mode='set_table')
    assert r.status == PERCEPTION_FAIL
