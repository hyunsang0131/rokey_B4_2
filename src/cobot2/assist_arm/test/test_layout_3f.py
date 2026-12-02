from copy import deepcopy

import pytest

from assist_arm.execution.executor import run_plan
from assist_arm.execution.table_planner import TablePlanner, temp_slot_gap
from test_executor import FakeTM, db
from test_layout_3e import LAYOUT


@pytest.mark.parametrize('seats', [
    ((400, -265), (400, 265)),                # 12-02: 11-30 확정 자리(배치도 1·2·3)로. 예전 3f 자리
    ((400, -265), (400, 265), (670, 0)),      #   ((605, −175), (615, 225)…)는 temp_2 (190, 70) 에서 가운데 자리가 없음
    ((412, -253), (388, 277), (658, 12)),     #   자리 흔들림(±12)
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
    for seats in (((670, 0),), ((400, -265),), ((400, -265), (400, 265), (670, 0))):   # 11-30 실제 식탁 자리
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
            for it, xy in seat_slots(LAYOUT, table[k]['xy'], rack_only=False):    # 테두리 간격 (반경 합 + 여유)
                need = planner.footprint_radius('plate') + planner.footprint_radius(it) + LAYOUT.get('center_clearance_margin_mm', 20.0)
                assert np.linalg.norm(np.subtract(center, xy)) >= need - 1e-6


def test_seat_template_keepout_blocks_without_picking(db):
    layout = deepcopy(LAYOUT)
    layout['center_layout'] = []
    layout['seat_layout'] = [{'item': 'spoon', 'offset': [0, 0]}]
    tm = FakeTM(db, [])
    tm.layout = layout
    tm.planner = TablePlanner(layout, layout['planner_workspace'])
    for name in ('U1', 'U2', 'U3'):
        assert db.inventory_set(name, ['spoon'] if name == 'U1' else [])
    assert run_plan(tm, 'set_table', seats={1: {'xy': (190, 70)}}) == 'BLOCKED'       # temp_2 자리 (12-02 (190, 70))
    assert tm.moves == []
    assert db.query('SELECT reason FROM episodes') == [{'reason': 'seat1:spoon:keepout'}]


def test_three_seat_place_settings_do_not_overlap_and_order_is_rice_soup_spoon_fork():
    """11-30 사용자 확정 상차림: 사람이 봤을 때 왼쪽부터 밥그릇 → 국그릇 → 숟가락 → 포크. 세 자리(양옆 x 400)와
    공용 접시가 서로 겹치지 않는다(예전 배치는 +x 자리 숟가락과 +y 자리 국그릇이 19 mm 겹쳤음)."""
    import numpy as np
    from assist_arm.execution.table_planner import seat_frame, seat_slots
    from tools.rl.table_env import SEAT_ANCHORS
    planner = TablePlanner(LAYOUT, LAYOUT['planner_workspace'])
    radius = {'rice_bowl': 55.0, 'soup_bowl': 69.5}

    def seg(p, a, b):
        t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        return float(np.linalg.norm(p - (a + t * (b - a))))

    seats = {i: {'xy': planner.fit_seat(xy)} for i, xy in enumerate(SEAT_ANCHORS, 1)}
    shapes = []
    for k, v in seats.items():
        _, u, vv = seat_frame(v['xy'], LAYOUT)
        slots = dict(seat_slots(LAYOUT, v['xy']))
        order = sorted(slots, key=lambda it: -float(np.dot(np.subtract(slots[it], v['xy']), vv)))   # 왼쪽(+v) 부터
        assert order == ['rice_bowl', 'soup_bowl', 'spoon', 'fork'], (k, order)
        for it, xy in slots.items():
            xy = np.asarray(xy, float)
            shapes.append((k, ('c', xy, radius[it]) if it in radius else ('l', xy - 71 * u, xy + 71 * u)))
    shapes.append(('center', ('c', np.asarray(planner.center_xy(seats), float), 114.0)))

    def gap(a, b):
        if a[0] == b[0] == 'c':
            return float(np.linalg.norm(a[1] - b[1])) - a[2] - b[2]
        if a[0] == b[0] == 'l':
            return min(seg(a[1], b[1], b[2]), seg(a[2], b[1], b[2]), seg(b[1], a[1], a[2]), seg(b[2], a[1], a[2])) - 35
        c, l = (a, b) if a[0] == 'c' else (b, a)
        return seg(c[1], l[1], l[2]) - c[2] - 17.5
    worst = min(gap(a[1], b[1]) for i, a in enumerate(shapes) for b in shapes[i + 1:] if a[0] != b[0])
    assert worst >= 10.0, worst
