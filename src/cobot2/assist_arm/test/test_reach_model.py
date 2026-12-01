"""플래너 도달 판정(reach_model)이 실행기 IK 사전 검사와 같은 결론을 내는지 고정한다."""

from pathlib import Path

import yaml

from assist_arm.execution.table_planner import BLOCKED, TablePlanner

LAYOUT = yaml.safe_load((Path(__file__).resolve().parents[1] / 'config' / 'table_layout.yaml').read_text())

# 작업 3f 에뮬레이터(GripperDA_v1, 수직 하향, 숟가락 접근 TCP z 190.2) 관찰 자세→접근점 이동 결과.
# 1 = 도달, 0 = 사전 차단·1206. 출처: review-task3f/emu.task3f.gnVSO6/approaches.jsonl
EMULATOR_APPROACH_190 = [
    (505, -275, 1), (505, -225, 1), (505, -175, 1), (505, -125, 1), (505, -75, 1),
    (555, -275, 1), (555, -225, 1), (555, -175, 1), (555, -125, 1), (555, -75, 1),
    (605, -275, 1), (605, -225, 1), (605, -175, 1), (605, -125, 1), (605, -75, 1),
    (655, -275, 0), (655, -225, 1), (655, -175, 1), (655, -125, 1), (655, -75, 1),
    (705, -275, 0), (705, -225, 0), (705, -175, 0), (705, -125, 0), (705, -75, 0),
    (515, 125, 1), (515, 175, 1), (515, 225, 1), (515, 275, 1), (515, 325, 1),
    (565, 125, 1), (565, 175, 1), (565, 225, 1), (565, 275, 1), (565, 325, 1),
    (615, 125, 1), (615, 175, 1), (615, 225, 1), (615, 275, 1), (615, 325, 1),
    (665, 125, 1), (665, 175, 1), (665, 225, 0), (665, 275, 0), (665, 325, 0),
    (715, 125, 0), (715, 175, 0), (715, 225, 0), (715, 275, 0), (715, 325, 0),
    (240, -20, 1), (240, 30, 1), (240, 80, 1), (240, 130, 1), (240, 180, 1),
    (290, -20, 1), (290, 30, 1), (290, 80, 1), (290, 130, 1), (290, 180, 1),
    (340, -20, 1), (340, 30, 1), (340, 80, 1), (340, 130, 1), (340, 180, 1),
    (390, -20, 1), (390, 30, 1), (390, 80, 1), (390, 130, 1), (390, 180, 1),
    (440, -20, 1), (440, 30, 1), (440, 80, 1), (440, 130, 1), (440, 180, 1),
]


def planner(margin=None):
    layout = dict(LAYOUT)
    if margin is not None:
        layout['reach_model'] = dict(LAYOUT['reach_model'], margin_mm=margin)
    return TablePlanner(layout, workspace=LAYOUT['planner_workspace'])


def test_model_matches_emulator_without_margin():
    p = planner(margin=0.0)
    mismatch = [(x, y, ok) for x, y, ok in EMULATOR_APPROACH_190 if p._ik_reach([x, y], 190.2) != bool(ok)]
    assert mismatch == []


def test_margin_only_removes_points():
    exact, margined = planner(margin=0.0), planner()
    for x, y, _ in EMULATOR_APPROACH_190:
        if margined._ik_reach([x, y], 190.2):
            assert exact._ik_reach([x, y], 190.2)


def test_item_heights_follow_executor_tip_model():
    p = planner()
    # 숟가락: 식탁 −2.8 + 손끝 2 + 72 (조작점), +120 (접근점)
    assert p._tcp_heights('spoon') == [71.2, 191.2]   # grasp_z 2 (11-29 실물 보정)
    # 테두리 식기: 림 높이 − 집는 깊이
    assert p._tcp_heights('rice_bowl') == [109.2, 229.2]   # 58 − 18 (2026-11-29 실물 보정)


def test_far_points_blocked_near_points_open():
    p = planner()
    assert not p.reachable([705, -275], 'spoon')
    assert p.reachable([340, 80], 'spoon')
    assert p.reach_failure([705, -275], 'spoon') == 'out_of_reach'
    assert p.reach_failure([900, 0], 'spoon') == 'out_of_workspace'
    # item 없이 부르면 상자 검사만 (보관 칸은 에뮬레이터로 별도 검증)
    assert p.reachable([705, -275])


def test_rim_items_check_both_grip_offsets():
    p = planner()
    points = p._grip_points('soup_bowl', __import__('numpy').array([600.0, 0.0]))
    assert len(points) == 2
    assert points[0][0] < 600.0                        # 베이스 쪽 테두리 (집기)
    assert points[1][1] > 0.0                          # 선반에서 쥔 오프셋 (놓기)


def test_unreachable_seat_template_is_not_planned():
    from assist_arm.execution.table_planner import seat_slots
    p = planner()
    seat = [760.0, 0.0]
    far = {item for item, xy in seat_slots(LAYOUT, seat, rack_only=False) if p.reach_failure(xy, item)}
    assert far                                         # 이 자리에는 손이 닿지 않는 템플릿 칸이 있다
    storage = {'U1': ['spoon'], 'U2': ['spoon'], 'U3': ['spoon'], 'U4': ['fork'], 'U5': ['fork'], 'U6': ['fork'],
               'stack_A': ['soup_bowl'], 'stack_B': ['rice_bowl'], 'stack_C': ['plate']}
    result = p.next_action([], storage, {1: {'xy': seat}}, mode='set_table')
    if result.status == BLOCKED:
        assert 'out_of_reach' in result.reason
    else:
        assert result.action.item not in far


def test_rim_place_offset_is_checked_for_storage_destinations():
    """식탁 왼쪽 앞에서 베이스 쪽 테두리로 잡은 접시는 그 오프셋 그대로 stack_C 에 놓으면 닿지 않는다."""
    p = planner()
    assert not p.place_reachable('plate', [117.0, 299.0], False, [480.0, -477.0], extra_z=60.0)
    assert p.place_reachable('plate', [450.0, -150.0], False, [480.0, -477.0], extra_z=60.0)
    from assist_arm.execution.table_planner import BLOCKED
    storage = {'stack_A': [], 'stack_B': [], 'stack_C': [], **{f'U{i}': [] for i in range(1, 7)}}
    plate = {'id': 1, 'cls': 'plate', 'xyz': [117.0, 299.0, 0.0], 'fill': 0.0}
    r = p.next_action([plate], storage, {1: {'xy': [340.0, 80.0]}}, mode='clear')
    assert r.status == BLOCKED or r.action.dst != 'stack_C'
