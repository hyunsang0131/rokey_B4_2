"""최소 쉴드: 포갠 식기·손가락 틈 (3f+, Claude). 위험한 동작은 막고 해결 순서는 고르지 않는다."""

from pathlib import Path

import yaml

from assist_arm.execution.table_planner import ACT, BLOCKED, TablePlanner

LAYOUT = yaml.safe_load((Path(__file__).resolve().parents[1] / 'config' / 'table_layout.yaml').read_text())
EMPTY = {'stack_A': [], 'stack_B': [], 'stack_C': [], **{f'U{i}': [] for i in range(1, 7)}}
SEATS = {1: {'xy': [340.0, 80.0]}}


def det(i, cls, xy, z=0.0):
    return {'id': i, 'cls': cls, 'xyz': [float(xy[0]), float(xy[1]), float(z)], 'fill': 0.0}


def clear(dets):
    return TablePlanner(LAYOUT, LAYOUT['planner_workspace']).next_action(dets, EMPTY, SEATS, mode='clear')


def test_stacked_bowls_with_unknown_height_are_not_picked():
    r = clear([det(1, 'soup_bowl', (420, 60)), det(2, 'rice_bowl', (423, 62))])
    assert r.status == BLOCKED and 'stacked_unknown' in r.reason


def test_stacked_bowls_pick_the_higher_one_first():
    for low, high in (('soup_bowl', 'rice_bowl'), ('rice_bowl', 'soup_bowl')):
        r = clear([det(1, low, (420, 60), 20), det(2, high, (423, 62), 50)])
        assert r.status == ACT and r.action.item == high


def test_plate_under_bowl_is_never_picked_first():
    r = clear([det(1, 'plate', (420, 60)), det(2, 'rice_bowl', (440, 80))])
    assert r.status == ACT and r.action.item == 'rice_bowl'


def test_rim_grip_needs_clearance_on_the_base_side():
    bowl = det(1, 'rice_bowl', (420, -40))
    # 베이스 쪽 테두리 파지점 바로 앞에 숟가락
    r = clear([bowl, det(2, 'spoon', (370, -35))])
    assert r.action is None or r.action.item != 'rice_bowl' or r.status == BLOCKED
    # 옆으로 맞닿은 그릇은 파지점 쪽이 비어 있으면 집는다
    r = clear([bowl, det(3, 'soup_bowl', (420, 60))])
    assert r.status == ACT


def _clear_real(dets):
    p = TablePlanner(LAYOUT, LAYOUT['planner_workspace'])
    p.nest_by_size = True                                   # 실행기(실물)만 켠다
    return p.next_action(dets, EMPTY, SEATS, mode='clear')


def test_rice_in_soup_with_same_height_picks_rice_on_real_robot_12_02():
    """12-02 실물: 국그릇 안 밥그릇이 둘 다 보였는데 검출 높이 차가 5 mm 미만이라 '위아래 모름'으로 막힘.
    실물에서는 다른 종류 그릇이 포개져 둘 다 보이면 작은 그릇(밥)이 위."""
    dets = [det(1, 'soup_bowl', (420, 60), 22), det(2, 'rice_bowl', (423, 62), 20)]
    r = _clear_real(dets)
    assert r.status == ACT and r.action.item == 'rice_bowl'
    assert clear(dets).status == BLOCKED                    # 시뮬레이터·학습(기본)은 예전 규칙 그대로


def test_clear_height_difference_still_wins_over_size_when_not_concentric_12_02():
    # 중심이 25 mm 어긋나 밥그릇 일부가 보일 수 있는 자리 → 높이 차를 따른다 (밥그릇 위 국그릇, 11-28 실측 조합)
    r = _clear_real([det(1, 'soup_bowl', (420, 60), 50), det(2, 'rice_bowl', (445, 60), 20)])
    assert r.status == ACT and r.action.item == 'soup_bowl'


def test_small_bowl_inside_big_one_is_top_even_if_big_one_reads_higher_12_02():
    """12-02 실물 (2): 밥그릇이 든 국그릇은 인식 z 가 고리 깊이라 밥그릇보다 31 mm 높게 나와 '밥그릇 위 국그릇'으로 보고
    국그릇을 허공(49 mm 위)에서 집었다. 작은 그릇이 큰 그릇 테두리 안에 다 들어가 있으면 높이와 상관없이 작은 쪽이 위."""
    r = _clear_real([det(1, 'soup_bowl', (464, 73), 40.6), det(2, 'rice_bowl', (458, 66), 9.6)])
    assert r.status == ACT and r.action.item == 'rice_bowl'



def test_clear_reach_checks_only_the_pick_point_on_real_robot_12_03():
    """12-03 실물: (622, 176) 국그릇 안 밥그릇이 정리에서 안 쓰는 '선반에서 쥔 쪽' 접근점 때문에 out_of_reach.
    실행기는 실제로 집는 베이스 쪽 테두리만 본다 (학습·평가 기본은 그대로)."""
    dets = [det(1, 'rice_bowl', (622, 176), 10.0)]
    p = TablePlanner(LAYOUT, LAYOUT['planner_workspace'])
    seats = {2: {'xy': [400.0, 265.0]}}
    assert 'out_of_reach' in p.next_action(dets, EMPTY, seats, mode='clear').reason
    p.clear_pick_reach_only = True
    r = p.next_action(dets, EMPTY, seats, mode='clear')
    assert r.status == ACT and r.action.item == 'rice_bowl'
