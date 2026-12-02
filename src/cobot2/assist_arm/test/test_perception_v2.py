"""인식 v2 연동 (노션 '인식 v2 출력 형식 제안', 2026-11-28): 결과 읽기, 선반 수저 가상 칸, 쉴드, 다시 보기."""
import math
import os

import numpy as np
import pytest
import yaml

from assist_arm.execution import perception_v2 as pv
from assist_arm.execution.executor import run_plan, utensil_zone
from assist_arm.execution.table_planner import TablePlanner
from test_executor import CFG, FakeTM, db, det  # noqa: F401  (db fixture)

LAYOUT = yaml.safe_load(open(os.path.join(CFG, 'table_layout.yaml')))
HOLDERS = LAYOUT['storage']['holders']


def U(i, cls, xy, yaw=90.0, **kw):
    return {'id': i, 'cls': cls, 'xyz': [xy[0], xy[1], -3.0], 'score': 0.9, 'fill': 0.0, 'yaw': yaw, 'size': 140.0, **kw}


# ---------------------------------------------------------------- 순수 함수
def test_parse_v2_reads_ten_fields_and_handle_direction():
    flat = [10, 20, 30, 0.9, 1, 0.0, 0.0, 140, 1, 0,          # fork, 카메라 x축 방향 손잡이, 위에 걸침
            -5, 5, 60, 0.8, 0, -1.0, 0.0, 110, 0, 1]          # rice_bowl, 애매
    to_base = lambda c: np.array([c[1], -c[0], c[2]], float)   # 카메라 x → 베이스 −y (90° 회전)  # noqa: E731
    out = pv.parse_v2(flat, ['rice_bowl', 'fork'], to_base)
    assert [d['cls'] for d in out] == ['fork', 'rice_bowl']
    assert out[0]['stack_state'] == 1 and not out[0]['uncertain'] and out[0]['size'] == 140
    assert out[0]['yaw'] == pytest.approx(-90.0)              # 카메라 x축 = 베이스 −y
    assert 'yaw' not in out[1] and out[1]['uncertain']
    assert pv.parse_v2(flat[:9], ['rice_bowl', 'fork'], to_base) == []     # 10개가 안 되면 버림


def test_grip_yaw_matches_holder_convention():
    assert pv.grip_yaw_for_handle(90.0) == pytest.approx(0.0)      # 보관 칸: 손잡이 +y → yaw 0
    assert abs(pv.grip_yaw_for_handle(0.0)) == pytest.approx(90.0)
    assert pv.grip_yaw_for_handle(45.0) == pytest.approx(45.0)     # c ≡ 90 − θ
    assert pv.grip_yaw_for_handle(-90.0) == pytest.approx(0.0)     # 손잡이 방향이 반대여도 같은 집기


def test_grip_point_from_head_end():
    # 손잡이가 +y(yaw 90), 길이 142, 머리 끝에서 73 → 중심에서 손잡이 쪽으로 2
    p = pv.utensil_grip_point({'xyz': [100.0, -550.0, 0.0], 'yaw': 90.0, 'size': 142.0}, from_head_mm=73.0)
    assert p == pytest.approx([100.0, -548.0])


def test_grip_point_is_35_percent_from_handle_end():
    p = pv.utensil_grip_point({'xyz': [100.0, -550.0, 0.0], 'yaw': 90.0, 'size': 140.0})
    assert p == pytest.approx([100.0, -550.0 + 21.0])           # 중심에서 손잡이 쪽으로 0.15 × 140


def test_assign_shelf_utensils_by_type_not_position():
    dets = [U(1, 'fork', [95, -540]), U(2, 'spoon', [150, -545]), U(3, 'spoon', [260, -530]),
            U(4, 'fork', [310, -550], stack_state=1), U(5, 'spoon', [312, -552], stack_state=2),
            U(6, 'fork', [200, -600], uncertain=True), U(7, 'spoon', [700, -540])]          # 7: 구역 밖
    inv, poses, blocked, reason = pv.assign_shelf_utensils(dets, HOLDERS, utensil_zone(LAYOUT))
    assert inv == {'U1': ['spoon'], 'U2': ['spoon'], 'U3': [], 'U4': ['fork'], 'U5': ['fork'], 'U6': []}
    assert poses['U1']['id'] == 2 and poses['U2']['id'] == 3 and poses['U4']['id'] == 1 and poses['U5']['id'] == 4
    assert blocked == 2 and reason == ''
    too_many = [U(i, 'spoon', [80 + 40 * i, -540]) for i in range(4)]
    assert pv.assign_shelf_utensils(too_many, HOLDERS)[3] == 'shelf_utensil_overflow'
    unknown = [U(1, 'spoon', [100, -540], stack_state=3), U(2, 'fork', [102, -541], stack_state=3)]
    assert pv.assign_shelf_utensils(unknown, HOLDERS)[3] == 'shelf_utensil_unknown_overlap'


def test_check_shelf_stacks_against_db():
    stacks = LAYOUT['storage']['stacks']
    items, heights = LAYOUT['items'], LAYOUT['storage']['stack_height_mm']
    surface = LAYOUT['table_z_mm'] + stacks['stack_A']['z_mm']
    inv = {'stack_A': ['soup_bowl', 'rice_bowl'], 'stack_B': [], 'stack_C': ['plate']}
    top_a = surface + 55.0 + 11.0                           # 국그릇 위 밥그릇 = 66 mm
    ok = [{'cls': 'rice_bowl', 'xyz': [*stacks['stack_A']['pos'], top_a]},
          {'cls': 'plate', 'xyz': [*stacks['stack_C']['pos'], surface + 20.0]}]
    assert pv.check_shelf_stacks(ok, stacks, inv, items, heights, surface) == []
    wrong_top = [dict(ok[0], cls='soup_bowl'), ok[1]]
    assert pv.check_shelf_stacks(wrong_top, stacks, inv, items, heights, surface) == ['stack_A:top_soup_bowl_db_rice_bowl']
    too_high = [dict(ok[0], xyz=[*stacks['stack_A']['pos'], top_a + 18.0]), ok[1]]
    assert pv.check_shelf_stacks(too_high, stacks, inv, items, heights, surface) == ['stack_A:height_+17mm']
    extra = ok + [{'cls': 'soup_bowl', 'xyz': [*stacks['stack_B']['pos'], surface + 55.0]}]
    assert pv.check_shelf_stacks(extra, stacks, inv, items, heights, surface) == ['stack_B:not_empty']


def test_merge_reobserve_replaces_only_unsure_objects():
    first = [{'cls': 'rice_bowl', 'xyz': [500, 0, 60], 'stack_state': 3},
             {'cls': 'spoon', 'xyz': [450, 100, 5], 'uncertain': True},
             {'cls': 'plate', 'xyz': [400, -100, 20], 'stack_state': 0}]
    second = [{'cls': 'rice_bowl', 'xyz': [505, 4, 66], 'stack_state': 1},
              {'cls': 'spoon', 'xyz': [600, 100, 5], 'uncertain': False},         # 너무 멀다 → 그대로
              {'cls': 'cup', 'xyz': [300, 0, 50]}]                                  # 두 번째에만 → 넣지 않음
    out = pv.merge_reobserve(first, second)
    assert out[0]['stack_state'] == 1 and out[1]['uncertain'] and out[2] is first[2] and len(out) == 3
    assert pv.needs_reobserve(first) and not pv.needs_reobserve(out[:1] + out[2:])


# ---------------------------------------------------------------- 쉴드 (플래너)
def _planner():
    return TablePlanner(LAYOUT, workspace=LAYOUT['planner_workspace'])


def _clear_targets(dets):
    empty_holders = {name: [] for name in HOLDERS}            # 수저 칸이 비어 있음을 확인한 상태
    res = _planner().next_action(dets, empty_holders, seats={}, mode='clear', use_policy=False)
    return res


def test_shield_skips_utensil_under_another_and_uncertain():
    spoon = {'id': 1, 'cls': 'spoon', 'xyz': [520.0, 150.0, 5.0], 'stack_state': 2}
    fork = {'id': 2, 'cls': 'fork', 'xyz': [525.0, 152.0, 15.0], 'stack_state': 1}
    res = _clear_targets([spoon, fork])
    assert res.action.det is fork                                       # 위에 걸친 포크부터
    res = _clear_targets([dict(spoon, stack_state=3), dict(fork, stack_state=3)])
    assert res.status == 'BLOCKED' and 'utensil_stack_unknown' in res.reason
    res = _clear_targets([{'id': 3, 'cls': 'rice_bowl', 'xyz': [520.0, 0.0, 58.0], 'uncertain': True}])
    assert res.status == 'BLOCKED' and 'uncertain' in res.reason


def test_shield_uses_perceived_stack_order_when_heights_are_equal():
    # 기하(높이 차 5 mm 미만)만으로는 '위아래 모름'이지만 인식이 위·아래를 알려 주면 그대로 쓴다
    bottom = {'id': 1, 'cls': 'soup_bowl', 'xyz': [520.0, 0.0, 30.0], 'stack_state': 2}
    top = {'id': 2, 'cls': 'rice_bowl', 'xyz': [522.0, 2.0, 32.0], 'stack_state': 1}
    res = _clear_targets([bottom, top])
    assert res.action.det is top and res.action.pick_z_offset == pytest.approx(9.0)   # 국그릇 위 밥그릇 실측 (11-29 국그릇 높이 56)
    assert _clear_targets([dict(bottom, stack_state=None), dict(top, stack_state=None)]).status == 'BLOCKED'


# ---------------------------------------------------------------- 실행기 (선반 수저 인식 세팅, 다시 보기)
class V2TM(FakeTM):
    unmeasured_stack_grasp_allowed = True

    def __init__(self, db, dets, shelf=(), alt=(), **flags):
        super().__init__(db, dets)
        self.layout = LAYOUT
        self.planner = TablePlanner(LAYOUT, workspace=LAYOUT['planner_workspace'])
        self.params.update({'perception_v2': False, 'shelf_perception': False, 'shelf_stack_check': False, **flags})
        self.shelf, self.alt, self.picks, self.shelf_calls = list(shelf), list(alt), [], 0

    def detect_shelf(self, classes, view):
        self.shelf_calls += 1
        self.at_observe = False
        return [d for d in self.shelf if d['cls'] in classes and d['id'] not in self.dry_removed]

    def observe_table_alt(self):
        self.at_observe = True

    def detect_all_alt(self, classes):
        return [d for d in self.alt if d['cls'] in classes]

    def pick(self, item, xyz, z_offset=0.0, handle_yaw=None):
        self.picks.append((item, [round(float(v), 1) for v in xyz[:2]], handle_yaw))
        super().pick(item, xyz, z_offset)


def _stock(db, **extra):
    for name in LAYOUT['storage']['holders']:
        db.inventory_set(name, [])
    db.inventory_set('stack_A', ['soup_bowl', 'soup_bowl'])
    db.inventory_set('stack_B', ['rice_bowl', 'rice_bowl'])
    db.inventory_set('stack_C', ['plate'])
    for k, v in extra.items():
        db.inventory_set(k, v)


def test_set_table_picks_shelf_utensils_at_perceived_pose(db):
    _stock(db)
    shelf = [U(11, 'fork', [100, -560], yaw=80.0), U(12, 'spoon', [230, -545], yaw=100.0)]
    tm = V2TM(db, [], shelf=shelf, shelf_perception=True)
    assert run_plan(tm, 'set_table', seats={1: {'xy': [670.0, 0.0], 'state': 'EMPTY'}}) == 'DONE'
    utensil = {item: (xy, yaw) for item, xy, yaw in tm.picks if item in ('spoon', 'fork')}
    shape = LAYOUT['storage']['utensil_shape']        # 11-29 실측: 머리 끝에서 무게중심까지
    exp_fork = pv.utensil_grip_point(shelf[0], default_len=shape['length_mm'],
                                     from_head_mm=shape['grip_from_head_mm']['fork'])
    exp_spoon = pv.utensil_grip_point(shelf[1], default_len=shape['length_mm'],
                                      from_head_mm=shape['grip_from_head_mm']['spoon'])
    assert utensil['fork'][0] == pytest.approx(list(np.round(exp_fork, 1))) and utensil['fork'][1] == 80.0
    assert utensil['spoon'][0] == pytest.approx(list(np.round(exp_spoon, 1))) and utensil['spoon'][1] == 100.0
    assert tm.shelf_calls == 1


def test_shelf_reobserved_after_taking_utensil_lying_on_top(db):
    _stock(db)
    fork_top = U(21, 'fork', [150, -550], stack_state=1)
    spoon_under = U(22, 'spoon', [152, -551], stack_state=2)
    tm = V2TM(db, [], shelf=[fork_top, spoon_under], shelf_perception=True)

    original = tm.detect_shelf

    def detect_shelf(classes, view):          # 포크를 집은 뒤에는 숟가락이 드러난다
        if 21 in tm.dry_removed or any(p[0] == 'fork' for p in tm.picks):
            spoon_under['stack_state'] = 0
            tm.shelf = [spoon_under]
        return original(classes, view)
    tm.detect_shelf = detect_shelf
    assert run_plan(tm, 'set_table', seats={1: {'xy': [670.0, 0.0], 'state': 'EMPTY'}}) == 'DONE'
    order = [p[0] for p in tm.picks if p[0] in ('spoon', 'fork')]
    assert order.index('fork') < order.index('spoon') and tm.shelf_calls == 2


def test_shelf_overflow_and_stack_mismatch_stop_before_motion(db):
    _stock(db)
    too_many = [U(30 + i, 'spoon', [80 + 40 * i, -540]) for i in range(4)]
    tm = V2TM(db, [], shelf=too_many, shelf_perception=True)
    assert run_plan(tm, 'set_table', seats={1: {'xy': [670.0, 0.0]}}) == 'BLOCKED'
    assert not tm.picks and tm.said[-1] == '선반 수저 구역에 수저가 너무 많아요'

    _stock(db)
    stacks = LAYOUT['storage']['stacks']
    surface = LAYOUT['table_z_mm'] + stacks['stack_A']['z_mm']
    wrong = [{'id': 40, 'cls': 'rice_bowl', 'xyz': [*stacks['stack_A']['pos'], surface + 81.5]},   # DB 는 국그릇 2개
             {'id': 41, 'cls': 'rice_bowl', 'xyz': [*stacks['stack_B']['pos'], surface + 76.5]},
             {'id': 42, 'cls': 'plate', 'xyz': [*stacks['stack_C']['pos'], surface + 20.0]}]
    tm = V2TM(db, [], shelf=[U(43, 'spoon', [100, -540]), U(44, 'fork', [250, -540])] + wrong,
              shelf_perception=True, shelf_stack_check=True)
    assert run_plan(tm, 'set_table', seats={1: {'xy': [670.0, 0.0]}}) == 'BLOCKED'
    assert not tm.picks and tm.said[-1] == '선반 그릇 더미가 기록과 달라요. 확인해 주세요'
    reason = db.query('SELECT reason FROM episodes ORDER BY id DESC LIMIT 1')[0]['reason']
    assert reason == 'shelf_stack_mismatch:stack_A:top_rice_bowl_db_soup_bowl'


def test_uncertain_table_object_is_reobserved_from_second_view(db):
    unsure = {'id': 1, 'cls': 'rice_bowl', 'xyz': [520.0, 0.0, 58.0], 'uncertain': True, 'stack_state': 0}
    sure = {'id': 1, 'cls': 'rice_bowl', 'xyz': [522.0, 1.0, 58.0], 'uncertain': False, 'stack_state': 0}
    tm = V2TM(db, [unsure], alt=[sure], perception_v2=True)
    assert run_plan(tm, 'clear', seats={}, max_actions=1) == 'DONE'
    assert tm.picks[0][0] == 'rice_bowl'
    tm = V2TM(db, [dict(unsure, id=2)], alt=[], perception_v2=True)          # 다시 봐도 애매 → 집지 않음
    assert run_plan(tm, 'clear', seats={}) == 'BLOCKED' and not tm.picks


def test_flags_off_keeps_fixed_holder_pick(db):
    _stock(db, U1=['spoon'], U4=['fork'])
    tm = V2TM(db, [], shelf=[U(50, 'spoon', [230, -545])])                    # 선반 인식 꺼짐 → 무시
    assert run_plan(tm, 'set_table', seats={1: {'xy': [670.0, 0.0], 'state': 'EMPTY'}}) == 'DONE'
    spoon = next(p for p in tm.picks if p[0] == 'spoon')
    assert spoon[1] == pytest.approx(HOLDERS['U1']['pos']) and spoon[2] is None and tm.shelf_calls == 0


def test_shelf_utensils_with_3d_line_are_picked_by_line_plan(db):
    """11-30: 선반 수저를 grasp: (3D 축)로 보면 식탁 수저와 같은 pick_utensil_line 으로 집는다 (고정 칸 위치가 아니라)."""
    _stock(db)
    line_f = {'head': np.array([120.0, -500.0, -8.0]), 'axis': np.array([0.17, -0.985, 0.0]), 'length': 142.0}
    line_s = {'head': np.array([250.0, -505.0, -8.0]), 'axis': np.array([-0.26, -0.966, 0.0]), 'length': 142.0}
    shelf = [U(61, 'fork', [132, -570], line=line_f, stack_state=0, uncertain=False),
             U(62, 'spoon', [232, -574], line=line_s, stack_state=0, uncertain=False)]
    tm = V2TM(db, [], shelf=shelf, shelf_perception=True)
    lines = []

    def pick_utensil_line(item, d, dets):
        lines.append((item, d['id']))
        tm.holding = item
    tm.pick_utensil_line = pick_utensil_line
    assert run_plan(tm, 'set_table', seats={1: {'xy': [670.0, 0.0], 'state': 'EMPTY'}}) == 'DONE', tm.said
    assert sorted(lines) == [('fork', 61), ('spoon', 62)]
    assert not [p for p in tm.picks if p[0] in ('spoon', 'fork')]         # 고정 칸 집기는 쓰지 않음
    assert all(db.inventory(name) == [] for name in HOLDERS)


def test_detect_shelf_uses_table_detection_and_reports_cut_utensils():
    """12-02: 선반도 식탁과 같은 인식(_detect_here: alle: + 수저 3D 축). 교시 자세 이름(teach_views)도 받고,
    화면 끝에 걸린 수저는 shelf_cut 에 둔다. perception_v2 가 켜져 있을 때만 shelf2:."""
    from types import SimpleNamespace
    from assist_arm.execution.robot_io import RobotIO
    calls = []

    def here(cls, edges=False):
        calls.append(('here', cls, edges))
        fake.last_edge_dets = [{'cls': 'fork', 'xyz': [200, -630, 0]}, {'cls': 'soup_bowl', 'xyz': [130, -400, 0]}]
        return [{'cls': 'spoon'}]
    fake = SimpleNamespace(wp={'teach_views': {'shelf_top': [1] * 6}}, at_observe=True,
                           movej=lambda q: calls.append(('movej', q)), g=lambda k: 0.0,
                           use_fake_detections=lambda: False, flag=lambda k: False, _detect_here=here,
                           _detect_v2=lambda prefix, cls: calls.append((prefix, cls)) or [])
    out = RobotIO.detect_shelf(fake, ['spoon', 'fork'], 'shelf_top')
    assert out == [{'cls': 'spoon'}] and ('movej', [1] * 6) in calls and fake.view_name == 'shelf_top'
    assert ('here', ['spoon', 'fork'], True) in calls and [e['cls'] for e in fake.shelf_cut] == ['fork']
    fake.flag = lambda k: k == 'perception_v2'
    RobotIO.detect_shelf(fake, ['rice_bowl'], 'shelf_top')
    assert ('shelf2:', ['rice_bowl']) in calls


# ---------------------------------------------------------------------- 12-02 선반 그릇 더미 인식
def _layout():
    import os
    import yaml
    return yaml.safe_load(open(os.path.join(os.path.dirname(__file__), '..', 'config', 'table_layout.yaml')))


def _stack_case(seen_cls_z, stack='stack_A'):
    from assist_arm.execution.perception_v2 import infer_stack
    L = _layout()
    st = L['storage']
    cfg = st['stacks'][stack]
    surface = L['table_z_mm'] + cfg['z_mm']
    dets = [{'cls': c, 'xyz': [cfg['pos'][0] + dx, cfg['pos'][1], z]} for c, z, dx in seen_cls_z]
    return infer_stack(dets, cfg, L['items'], st['stack_height_mm'], surface, st['stack_on'])


def _floor(stack, top, L=None):
    from assist_arm.execution.perception_v2 import expected_stack_top_z
    L = L or _layout()
    st = L['storage']
    surface = L['table_z_mm'] + st['stacks']['stack_A']['z_mm']
    return expected_stack_top_z(stack, L['items'], st['stack_height_mm'], surface) - L['items'][top]['rim']['inner_depth_mm']


def test_infer_stack_three_soups_without_rice():
    S = 'soup_bowl'
    got, _ = _stack_case([(S, _floor([S, S, S], S) + 3, 0)])
    assert got == [S, S, S]


def test_infer_stack_rice_inside_top_soup():
    S, R = 'soup_bowl', 'rice_bowl'
    z = _floor([S, S, S, R], R)
    got, desc = _stack_case([(R, z - 4, 0), (S, z + 20, 5)])
    assert got == [S, S, S, R] and '국그릇 안' in desc
    got, _ = _stack_case([(R, _floor([S, S, R], R) + 2, 0), (S, 0.0, 3)])
    assert got == [S, S, R]


def test_infer_stack_rice_on_rice_and_empty_and_unknown():
    R = 'rice_bowl'
    got, _ = _stack_case([(R, _floor([R, R], R) + 1, 0)], stack='stack_B')
    assert got == [R, R]
    assert _stack_case([], stack='stack_B')[0] == []
    assert _stack_case([(R, 300.0, 0)], stack='stack_B')[0] is None          # 맞는 높이가 없으면 모름


def test_held_tilt_shift_moves_center_away_from_grip():
    import numpy as np
    from assist_arm.execution.robot_io import held_tilt_shift
    s = held_tilt_shift({'radius_mm': 114, 'hold_sag_mm': 75}, np.array([-114.0, 0.0]), {'place_tilt_slide_ratio': 1.0})
    th = np.arcsin(75 / 228)
    assert s[0] == pytest.approx(2 * 114 * (1 - np.cos(th))) and abs(s[1]) < 1e-9
    assert not held_tilt_shift({'radius_mm': 55}, np.array([0.0, 55.0]), {}).any()   # 처짐을 안 쟀으면 보정 없음


def test_free_utensil_x_avoids_existing_utensils_12_02():
    from assist_arm.execution.perception_v2 import free_utensil_x, utensil_segment
    zone = ((72.5, 357.5), (-652.0, -470.0))
    straight = lambda x: (np.array([x, -490.0]), np.array([x, -632.0]))
    # 칸 U6 자리(x 340)에 이미 포크가 있음 → 그 옆 빈자리
    x = free_utensil_x(zone, -490.0, 142.0, 340.0, [straight(90), straight(140), straight(340)])
    assert x is not None and abs(x - 340) >= 48 and abs(x - 140) >= 48
    # 비스듬히 놓인 숟가락(머리 (200,−490) → 손잡이 끝 (260,−620))도 피한다
    tilted = utensil_segment({'xyz': [230, -555, 0], 'line': {'head': [200, -490, 0], 'axis': [60 / 143.2, -130 / 143.2, 0],
                                                            'length': 143.2}})
    x = free_utensil_x(zone, -490.0, 142.0, 240.0, [tilted])
    assert x is not None and x <= 200 - 48 + 1 or x >= 260 + 48 - 1
    # 꽉 차면 None
    assert free_utensil_x(zone, -490.0, 142.0, 200.0, [straight(v) for v in range(100, 360, 40)]) is None


def test_free_utensil_x_relaxes_to_36_and_keeps_room_for_rest_12_02():
    """12-02 실물: 선반 수저가 불규칙해 48 mm 자리가 없어 실패 → 36 mm 까지 허용. reserve 로 뒤에 올 수저 자리도 남김."""
    from assist_arm.execution.perception_v2 import free_utensil_x, pack_count
    zone = ((72.5, 357.5), (-652.0, -470.0))
    s = lambda x: (np.array([x, -490.0]), np.array([x, -632.0]))
    shelf = [s(x) for x in (96, 175, 262, 330)]
    assert free_utensil_x(zone, -490.0, 142.0, 140.0, shelf) is None                   # 48 만이면 없음
    x = free_utensil_x(zone, -490.0, 142.0, 140.0, shelf, min_gap_mm=36.0)
    assert x is not None and min(abs(x - v) for v in (96, 175, 262, 330)) >= 36
    # 남은 두 개를 위해 자리를 남기는 x 만
    two = [s(x) for x in (96, 200)]
    x = free_utensil_x(zone, -490.0, 142.0, 150.0, two, min_gap_mm=36.0, reserve=2)
    rest = pack_count(zone, -490.0, 142.0, two + [s(x)], 36.0)
    assert rest >= 2


def test_plan_shelf_arrangement_moves_only_off_slot_utensils():
    from assist_arm.execution.perception_v2 import plan_shelf_arrangement
    s = lambda x: (np.array([x, -490.0]), np.array([x, -632.0]))
    slots = [90.0, 140.0, 190.0, 240.0, 290.0, 340.0]
    moves = plan_shelf_arrangement(slots, -490.0, 142.0, [s(90), s(165), s(215), s(340)])
    assert sorted(x for _, x in moves) == [140.0, 190.0] and {i for i, _ in moves} == {1, 2}


def test_plan_local_space_moves_only_neighbours_12_02():
    from assist_arm.execution.perception_v2 import _new_seg, plan_local_space
    zone = ((72.5, 357.5), (0.0, 0.0))
    segs = lambda xs: [_new_seg(x, -490.0, 142.0) for x in xs]
    spots, moves = plan_local_space(zone, -490.0, 142.0, segs((87, 140, 190, 290, 335)), 190.0)
    assert moves == [] and abs(spots[0] - 240.0) < 5.0                    # 이미 있는 빈자리 (안 옮김)
    spots, moves = plan_local_space(zone, -490.0, 142.0, segs((95, 150, 200, 250, 300, 345)), 190.0)
    assert 0 < len(moves) <= 3 and 0 not in [i for i, _ in moves]        # 끝(95)은 그대로
    xs = {i: x for i, x in enumerate((95, 150, 200, 250, 300, 345))}
    xs.update(dict(moves))
    assert all(abs(spots[0] - x) >= 48.0 - 1e-6 for x in xs.values())
    v = sorted(xs.values())
    assert all(b - a >= 36.0 - 2.0 - 1e-6 for a, b in zip(v, v[1:]))     # 2 mm 안 차이는 안 옮김
    left = [x for i, x in moves if x < (95, 150, 200, 250, 300, 345)[i]]
    assert left == sorted(left)                                           # 왼쪽으로 비키는 것은 왼쪽부터
    assert plan_local_space(zone, -490.0, 142.0, segs((87, 140, 190, 290, 335)), 190.0, count=2) is None
