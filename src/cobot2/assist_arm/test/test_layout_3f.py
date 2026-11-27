from copy import deepcopy

import pytest

from assist_arm.execution.executor import run_plan
from assist_arm.execution.table_planner import TablePlanner, temp_slot_gap
from test_executor import FakeTM, db
from test_layout_3e import LAYOUT


@pytest.mark.parametrize('seats', [
    ((605, -175), (615, 225)),
    ((605, -175), (615, 225), (700, 25)),
])
def test_center_plate_clears_empty_or_occupied_table_temp_slots(seats):
    planner = TablePlanner(LAYOUT, LAYOUT['planner_workspace'])
    center = planner.center_xy({i: {'xy': seat} for i, seat in enumerate(seats, 1)})
    assert center is not None
    for slot in planner.table_keepouts:
        assert temp_slot_gap(LAYOUT, 'plate', center, slot) >= 20


def test_center_search_avoids_base_keepout_and_far_side():
    """3f(Claude): 직선 당김 → 2D 탐색. 예전에는 1인 (340, 80)에서 받침 위 (125.8, 29.6),
    (605, −175)·3인 배치에서 None 이었다."""
    import numpy as np
    from assist_arm.execution.table_planner import seat_slots
    planner = TablePlanner(LAYOUT, LAYOUT['planner_workspace'])
    for seats in (((340, 80),), ((605, -175),), ((605, -175), (615, 225), (340, 80))):
        table = {i: {'xy': xy} for i, xy in enumerate(seats, 1)}
        center = planner.center_xy(table)
        assert center is not None
        c = np.mean(seats, axis=0)
        assert np.linalg.norm(center) >= LAYOUT['center_min_base_mm']
        assert np.dot(np.subtract(center, c), -c) >= -1e-6          # 자리 중앙보다 로봇 쪽
        assert center[1] - 112.5 >= LAYOUT['table_edge_y_mm']
        for slot in planner.table_keepouts:
            assert temp_slot_gap(LAYOUT, 'plate', center, slot) >= 20
        for k in table:
            for _, xy in seat_slots(LAYOUT, table[k]['xy'], rack_only=False):
                assert np.linalg.norm(np.subtract(center, xy)) >= LAYOUT['center_clearance_mm']


def test_seat_template_keepout_blocks_without_picking(db):
    layout = deepcopy(LAYOUT)
    layout['center_layout'] = []
    layout['seat_layout'] = [{'item': 'spoon', 'offset': [0, 0]}]
    tm = FakeTM(db, [])
    tm.layout = layout
    tm.planner = TablePlanner(layout, layout['planner_workspace'])
    for name in ('U1', 'U2', 'U3'):
        assert db.inventory_set(name, ['spoon'] if name == 'U1' else [])
    assert run_plan(tm, 'set_table', seats={1: {'xy': (320, -245)}}) == 'BLOCKED'
    assert tm.moves == []
    assert db.query('SELECT reason FROM episodes') == [{'reason': 'seat1:spoon:keepout'}]
