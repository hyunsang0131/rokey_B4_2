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


def test_center_keeps_valid_previous_choice_and_blocks_conflicting_aux_demo():
    planner = TablePlanner(LAYOUT, LAYOUT['planner_workspace'])
    assert planner.center_xy({1: {'xy': (340, 80)}}) == pytest.approx([125.8482236, 29.6113467])
    assert planner.center_xy({1: {'xy': (605, -175)}}) is None
    assert planner.center_xy({i: {'xy': xy} for i, xy in enumerate(
        ((605, -175), (615, 225), (340, 80)), 1)}) is None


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
