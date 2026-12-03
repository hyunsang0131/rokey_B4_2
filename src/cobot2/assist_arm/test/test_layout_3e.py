from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from assist_arm.execution.executor import run_plan, stack_top_offset
from assist_arm.execution.robot_io import RobotIO, held_tilt_shift, TaskFailed
from assist_arm.execution.table_planner import TablePlanner
from test_executor import FakeTM, db, det

LAYOUT = yaml.safe_load((Path(__file__).parents[1] / 'config/table_layout.yaml').read_text())


def test_pairwise_stack_top_height():
    tm = FakeTM(None, [])
    tm.layout = LAYOUT
    assert stack_top_offset(tm, ['rice_bowl'] * 3) == 37
    assert stack_top_offset(tm, ['soup_bowl'] * 3) == 53
    assert stack_top_offset(tm, ['soup_bowl', 'rice_bowl']) == 9   # 11-29 국그릇 높이 실측 56
    assert stack_top_offset(tm, ['soup_bowl', 'soup_bowl', 'rice_bowl']) == 35.5   # 11-29 국그릇 높이 실측 56
    assert stack_top_offset(tm, ['rice_bowl', 'soup_bowl']) == 49        # 2026-11-28 실측 105 mm, 11-29 국그릇 높이 56 (보관에는 stack_on 으로 금지)
    with pytest.raises(TaskFailed, match='포갬 높이'):
        stack_top_offset(tm, ['rice_bowl', 'plate'])                     # 미측정 조합


def test_rim_pick_and_place_preserve_the_item_center():
    io = RobotIO()
    io.layout = LAYOUT
    io.table_z = LAYOUT['table_z_mm']
    io.speed = lambda _: 100.0
    io.holding = None
    moves, grips = [], []
    io.movel = lambda pos, speed: moves.append(pos)
    io.move_approach = lambda pre, target, speed: moves.append(pre)
    io.grip = lambda close, width=None: grips.append((close, width))
    io.pick('plate', [480, -477, 0], LAYOUT['storage']['stacks']['stack_C']['z_mm'])
    held_offset, held_orientation = io.held_rim
    assert list(held_offset) == [0, 115]   # 2026-11-29 실물 보정 shelf_grip_radius_mm
    assert held_orientation == [0, 180, 90]
    assert moves[1] == pytest.approx([480, -362, 66.2, 0, 180, 90])   # 선반 면 −10.8 + 림 22 − 깊이 17 + 72
    assert grips[0] == (False, 190)                    # 11-30 미리 좁힘: 테두리 3 + 여유 8×2
    io.place('plate', [400, 0])
    # 12-03: 접시는 쥔 반대쪽이 15.1° 내려간 채 들림 → 처짐 xy 보정 대신 쥔 점(손끝)은 그대로 두고 손목을 돌려 수평으로
    import numpy as np
    from scipy.spatial.transform import Rotation
    shift = held_tilt_shift(LAYOUT['items']['plate']['rim'], held_offset, LAYOUT)
    assert list(shift) == [0.0, 0.0]
    r = Rotation.from_euler('ZYZ', moves[4][3:], degrees=True)
    tip = np.asarray(moves[4][:3]) + r.apply([0.0, 0.0, 72.0])
    # 12-03: 기울기 보정 식기는 쥔 쪽을 받침 쪽으로 돌려 놓음 → (400, 0) 에서 받침 쪽 115 mm
    assert tip == pytest.approx([285, 0, 2.2])                   # 식탁 −2.8 (11-29 네오프렌) + 22 − 17
    assert np.degrees(np.arccos(-r.apply([0, 0, 1])[2])) == pytest.approx(15.1, abs=0.05)
    table_offset, _ = io.rim_pose([400, 0], LAYOUT['items']['plate']['rim'])
    assert list(table_offset) == [-114.0, 0]   # 11-29 접시 지름 실측 228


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
    assert all(slot['pos'][1] == {'spoon': -563, 'fork': -568}[slot['type']] and slot['handle_toward'] == [0, -1]
               for slot in storage['holders'].values())   # 11-29 실물 보정: 머리 +y, 무게중심 집기
    assert storage['temp_slots']['temp_2']['pos'] == [190, 70]        # 12-02 (160, 80) → (190, 70): 수저 놓기 J3 136° (실물 제한 135°)


def test_guest_footprints_protect_temp_slots_through_scene_jitter():
    pytest.importorskip('gymnasium')
    from assist_arm.execution.table_planner import seat_slots
    from tools.rl.table_env import ITEM_JITTER_MM, TableEnv, temp_slot_gap

    alternative = {'pos': [350, -245], 'diameter_mm': 140}             # 예전 temp_2 자리
    guest = dict(seat_slots(LAYOUT, (400, -265)))                      # 11-30 −y 쪽 자리 (상차림 확정 뒤)
    assert min(temp_slot_gap(LAYOUT, it, guest[it], alternative) for it in guest) < 0   # 예전 temp_2 자리는 겹침
    for scenario in ('mixed_partial', 'original', 'contained', 'ood_full', 'ood_inventory', 'ood_small'):
        env = TableEnv(scenario=scenario)
        for seed in range(12):
            env.reset(seed=seed)
            assert all(not env._overlaps_temp(d['cls'], d['xyz'][:2]) for d in env.detections)
            for _, item, xy in env.planner.table_slots(env.seats):
                assert not env._overlaps_temp(item, xy)
                if scenario != 'ood_small':
                    assert not env._overlaps_temp(item, xy, ITEM_JITTER_MM)
            assert all(len(stock) <= env.planner.location(slot).get('max', 1)
                       for slot, stock in env.storage.items())
            if scenario == 'ood_inventory':
                assert 'temp_1' in env.storage and 'temp_2' not in env.storage


def test_new_layout_encodes_all_eleven_storage_slots():
    pytest.importorskip('gymnasium')
    from assist_arm.execution.planner_features import TASK3E_FEATURE_VERSION, candidate_width, global_width
    from tools.rl.table_env import TableEnv

    env = TableEnv(scenario='mixed_partial')
    obs, _ = env.reset(seed=3, options={'demo_seat': (670, 0)})
    assert env.feature_version == TASK3E_FEATURE_VERSION
    assert len(env.planner.fixed_utensil_slots) == 6
    assert obs.shape == (global_width(TASK3E_FEATURE_VERSION) + env.K * candidate_width(TASK3E_FEATURE_VERSION),)


def test_place_releases_to_grasp_width_then_lifts_then_opens_12_02():
    """12-02 사용자 요청: 놓을 때 다 벌리지 않고 잡을 때 폭만큼만 벌린 채 올라간 뒤 다 연다."""
    io = RobotIO()
    io.layout = LAYOUT
    io.table_z = LAYOUT['table_z_mm']
    io.speed = lambda _: 100.0
    io.holding = None
    seq = []
    io.movel = lambda pos, speed: seq.append(('move', round(pos[2], 1)))
    io.move_approach = lambda pre, target, speed: seq.append(('approach',))
    io.grip = lambda close, width=None: seq.append(('grip', close, width))
    io.pick('soup_bowl', [400, 0, 0])
    io.holding = 'soup_bowl'
    seq.clear()
    io.place('soup_bowl', [500, 100])
    grips = [s for s in seq if s[0] == 'grip']
    assert grips[0][2] is not None and grips[-1] == ('grip', False, None)   # 좁게 벌림 → … → 다 엶
    i_narrow, i_full = seq.index(grips[0]), seq.index(grips[-1])
    lifts = [s for s in seq[i_narrow:i_full] if s[0] == 'move']
    assert lifts and lifts[-1][1] > seq[i_narrow - 1][1]                      # 그 사이에 위로 올라감


def test_place_rotates_hold_away_from_neighbor_dish_12_02():
    """12-02 실물: 선반에서 +y 테두리를 쥔 밥그릇을 자리 3(국그릇이 +y 바로 옆)에 그대로 놓아 그리퍼가 국그릇을 침
    → 쥔 모양을 그릇 가운데 기준으로 돌려, 그리퍼가 국그릇 외곽에서 20 mm 이상 떨어지게 놓는다."""
    import numpy as np
    from assist_arm.execution.robot_io import neighbor_gap
    io = RobotIO()
    io.layout = LAYOUT
    io.table_z = LAYOUT['table_z_mm']
    io.get_logger = lambda: type('L', (), {'info': lambda *_: None})()
    rim = LAYOUT['items']['rice_bowl']['rim']
    offset, ori = io.rim_pose([300.0, -400.0], rim)            # 선반 더미 B: +y 테두리
    io.holding, io.held_rim = 'rice_bowl', (offset, ori)
    rice, soup = [600.0, -90.0], {'xy': [600.0, 45.0], 'radius': LAYOUT['items']['soup_bowl']['rim']['radius_mm']}
    io.place_neighbors = None
    io.layout = {**io.layout, 'hold_tilt_compensation': False}   # 12-03 손목 기울기 보정은 따로 시험 (여기는 돌림만)
    tgt0, _ = io.place_pose('rice_bowl', rice)
    assert neighbor_gap(tgt0[:2], soup) < 20.0                  # 그대로면 닿음 (10 mm)
    io.place_neighbors = [soup]
    tgt, pre = io.place_pose('rice_bowl', rice)
    assert neighbor_gap(tgt[:2], soup) >= 20.0
    u = (np.asarray(tgt[:2]) - rice) / np.linalg.norm(np.asarray(tgt[:2]) - rice)
    assert neighbor_gap(np.asarray(tgt[:2]) + (1.5 + 8 + 10) * u, soup) >= 10.0   # 바깥 손가락 끝도
    assert np.hypot(tgt[0] - rice[0], tgt[1] - rice[1]) == pytest.approx(float(np.linalg.norm(offset)), abs=1e-6)
    turned = (ori[2] - tgt[5])                                  # 돌린 각 φ (베이스 yaw = −c)
    r = np.radians(turned)
    rot = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]]) @ offset
    assert tgt[:2] == pytest.approx((np.asarray(rice) + rot).tolist())
    assert abs(turned) <= 180 and pre[2] > tgt[2]
    # 사방이 막히면 놓지 않음
    io.place_neighbors = [{'xy': [600.0 + 90 * np.cos(a), -90.0 + 90 * np.sin(a)], 'radius': 30.0}
                          for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
    with pytest.raises(TaskFailed):
        io.place_pose('rice_bowl', rice)


def test_place_rotates_hold_when_joint_limit_is_hit_12_02():
    """식탁에서 로봇 쪽 테두리를 쥔 국그릇을 temp_2 에 그대로 놓으면 손이 로봇 받침 가까이(J3 > 135°) →
    쥔 쪽을 돌려 도달 모델(관절 한계) 안으로. 플래너도 돌린 자세를 포함해 '닿음'으로 본다."""
    import numpy as np
    from assist_arm.execution.table_planner import TablePlanner
    io = RobotIO()
    io.layout = LAYOUT
    io.table_z = LAYOUT['table_z_mm']
    io.planner = TablePlanner(LAYOUT, LAYOUT['planner_workspace'])
    io.get_logger = lambda: type('L', (), {'info': lambda *_: None})()
    rim = LAYOUT['items']['soup_bowl']['rim']
    offset, ori = io.rim_pose([490.0, 195.0], rim)               # 자리 2 국그릇: 로봇 쪽 테두리
    io.holding, io.held_rim, io.place_neighbors = 'soup_bowl', (offset, ori), None
    temp2 = LAYOUT['storage']['temp_slots']['temp_2']['pos']
    straight = np.asarray(temp2) + offset
    lift = LAYOUT['items']['soup_bowl'].get('pre_lift', 120.0)
    tgt, _ = io.place_pose('soup_bowl', temp2)
    assert not io.planner._ik_reach(straight, tgt[2])           # 그대로는 관절 한계
    assert io.planner._ik_reach(tgt[:2], tgt[2]) and io.planner._ik_reach(tgt[:2], tgt[2] + lift)
    assert np.hypot(*tgt[:2]) > np.hypot(*straight)              # 손이 로봇에서 더 멀어짐
    assert io.planner.place_reachable('soup_bowl', [490.0, 195.0], False, temp2)


def test_tilt_compensated_plate_is_held_on_base_side_when_placed_12_03():
    """12-03 실물: 3인 세팅에서 선반에서 +y 테두리를 쥔 접시를 가운데에 수평 보정(손목 15°)해 놓으니 그리퍼 몸통이
    쥔 쪽으로 기울어 자리 2 그릇에 닿음. 기울기 보정하는 식기는 쥔 쪽을 로봇 받침 쪽으로 돌려 놓는다."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    io = RobotIO()
    io.layout = LAYOUT
    io.table_z = LAYOUT['table_z_mm']
    io.get_logger = lambda: type('L', (), {'info': lambda *_: None})()
    rim = LAYOUT['items']['plate']['rim']
    offset, ori = io.rim_pose([490.0, -477.0], rim)            # 선반 더미 C: +y 테두리
    assert offset[1] > 0
    io.holding, io.held_rim = 'plate', (offset, ori)
    center = np.array([450.0, 20.0])
    io.place_neighbors = [{'xy': [400.0, 265.0 - 70.0], 'radius': 55.0}]   # 자리 2 쪽 그릇
    tgt, _ = io.place_pose('plate', center)
    r = Rotation.from_euler('ZYZ', tgt[3:], degrees=True)
    tip = np.asarray(tgt[:3]) + r.apply([0.0, 0.0, 72.0])
    grip = tip[:2] - center
    toward_base = -center / np.linalg.norm(center)
    assert grip @ toward_base == pytest.approx(np.linalg.norm(grip), rel=1e-3)   # 쥔 점이 받침 쪽
    lean = np.asarray(tgt[:2]) - tip[:2]                          # TCP 가 손끝보다 기운 방향 = 받침 쪽
    assert lean @ toward_base > 0
