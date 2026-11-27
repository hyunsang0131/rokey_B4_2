from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from assist_arm.execution.executor import run_plan, stack_top_offset
from assist_arm.execution.robot_io import RobotIO, TaskFailed
from assist_arm.execution.table_planner import TablePlanner
from test_executor import FakeTM, db, det

LAYOUT = yaml.safe_load((Path(__file__).parents[1] / 'config/table_layout.yaml').read_text())


def test_pairwise_stack_top_height():
    tm = FakeTM(None, [])
    tm.layout = LAYOUT
    assert stack_top_offset(tm, ['rice_bowl'] * 3) == 37
    assert stack_top_offset(tm, ['soup_bowl'] * 3) == 53
    assert stack_top_offset(tm, ['soup_bowl', 'rice_bowl']) == 8
    assert stack_top_offset(tm, ['soup_bowl', 'soup_bowl', 'rice_bowl']) == 34.5
    with pytest.raises(TaskFailed, match='포갬 높이'):
        stack_top_offset(tm, ['rice_bowl', 'soup_bowl'])


def test_rim_pick_and_place_preserve_the_item_center():
    io = RobotIO()
    io.layout = LAYOUT
    io.table_z = LAYOUT['table_z_mm']
    io.speed = lambda _: 100.0
    io.holding = None
    moves, grips = [], []
    io.movel = lambda pos, speed: moves.append(pos)
    io.grip = lambda close, width=None: grips.append((close, width))
    io.pick('plate', [480, -477, 0], -3)
    held_offset, held_orientation = io.held_rim
    assert list(held_offset) == [0, 110]
    assert held_orientation == [0, 180, 90]
    assert moves[1] == pytest.approx([480, -367, 75.2, 0, 180, 90])
    assert grips[0] == (False, 280)
    io.place('plate', [400, 0])
    assert list(moves[4][:2] - held_offset) == [400, 0]
    assert moves[4] == pytest.approx([400, 110, 78.2, 0, 180, 90])
    table_offset, _ = io.rim_pose([400, 0], LAYOUT['items']['plate']['rim'])
    assert list(table_offset) == [-112.5, 0]


def test_uncertain_fixed_slot_blocks_then_confirmed_empty_receives_utensil(db):
    tm = FakeTM(db, [det(1, 'spoon', [540, 0])])
    tm.layout = LAYOUT
    tm.planner = TablePlanner(LAYOUT, LAYOUT['planner_workspace'])
    assert run_plan(tm, 'clear', seats={}) == 'BLOCKED'
    assert tm.said[-1] == '수저를 정해진 칸에 놓아 주세요'
    assert not tm.moves
    for name in ('U1', 'U2', 'U3'):
        assert db.inventory_set(name, [])
    assert db.inventory() == {}
    assert run_plan(tm, 'clear', seats={}) == 'DONE'
    assert db.inventory() == {'U1': ['spoon']}


def test_one_item_per_fixed_utensil_slot_and_measured_gap():
    storage = deepcopy(LAYOUT['storage'])
    planner = TablePlanner(LAYOUT, LAYOUT['planner_workspace'])
    assert [target[0] for target in planner.destinations('fork', {'U4': ['fork']})
            if target[1] == 'holder'] == ['U5', 'U6']
    xs = [slot['pos'][0] for slot in storage['holders'].values()]
    assert min(b - a - 12 for a, b in zip(xs, xs[1:])) == 38
    assert min(b - a - 35 for a, b in zip(xs, xs[1:])) == 15
    assert all(slot['pos'][1] == -539 and slot['handle_toward'] == [0, 1] for slot in storage['holders'].values())
    assert storage['temp_slots']['temp_2']['pos'] == [320, -245]
