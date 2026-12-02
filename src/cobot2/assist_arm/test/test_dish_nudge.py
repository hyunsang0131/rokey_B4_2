"""국그릇 안 밥그릇 밀기 (execution/dish_nudge.py) — 2026-11-30."""
import os

import numpy as np
import yaml

from assist_arm.execution import dish_nudge as dn

CFG = os.path.join(os.path.dirname(__file__), '..', 'config', 'table_layout.yaml')
LAYOUT = yaml.safe_load(open(CFG))
ITEMS = LAYOUT['items']
RI, RO = ITEMS['rice_bowl']['rim'], ITEMS['soup_bowl']['rim']
C = {**LAYOUT['nested_push'], 'outer_wall_mm': RO['thickness_mm'], 'inner_wall_mm': RI['thickness_mm']}
WALL = RO['radius_mm'] - RO['thickness_mm']


def test_gap_depends_on_where_inner_bowl_sits():
    soup = np.array([450.0, 0.0])
    centred = dn.near_gap(soup, soup, RI['radius_mm'], WALL)
    assert abs(centred - (WALL - RI['radius_mm'])) < 1e-6
    toward_robot = dn.near_gap(soup - [8.0, 0.0], soup, RI['radius_mm'], WALL)
    away = dn.near_gap(soup + [8.0, 0.0], soup, RI['radius_mm'], WALL)
    assert toward_robot < centred < away
    assert abs(dn.room_far(soup, soup, RI['radius_mm'], WALL) - (WALL - RI['radius_mm'])) < 1e-6


def test_push_plan_moves_inner_bowl_away_from_robot_and_opens_gap():
    soup = np.array([450.0, 0.0])
    rice = soup - [8.0, 0.0]                                # 로봇 쪽으로 쏠림 → 틈 약 2 mm
    pl = dn.plan_inside_push(rice, soup, RI['radius_mm'], RO['radius_mm'], C)
    assert pl['push'] and pl['gap_before'] < C['need_mm']
    assert np.allclose(pl['u'], [1.0, 0.0])                 # 베이스에서 먼 쪽 (반지름 방향)
    assert pl['gap_after'] > pl['gap_before'] + 10
    assert pl['mm'] <= C['max_push_mm']
    # 11-30 실물: 벽 가까이 내려가다 테두리에 걸림 → 밥그릇 중앙으로 내려가 먼 쪽 벽까지 수평 이동 후 민다
    assert np.allclose(pl['start'], rice)
    assert abs((pl['end'][0] - rice[0]) - (pl['reach'] + pl['mm'])) < 1e-6
    c2 = {**C, 'inner_slope': 0.35, 'depth_below_rim_mm': 36.0}
    pl2 = dn.plan_inside_push(rice, soup, RI['radius_mm'], RO['radius_mm'], c2)
    assert pl2['wall_at_tip'] < RI['radius_mm'] - RI['thickness_mm'] and pl2['reach'] < pl['reach']   # 깊을수록 벽이 안쪽


def test_no_push_when_gap_is_enough_and_pairs_found():
    soup = np.array([450.0, 0.0])
    far = soup + [dn.room_far(soup, soup, RI['radius_mm'], WALL), 0.0]
    assert dn.plan_inside_push(far, soup, RI['radius_mm'], RO['radius_mm'], C)['gap_before'] > 20
    dets = [{'cls': 'soup_bowl', 'xyz': [450, 0, 20]}, {'cls': 'rice_bowl', 'xyz': [445, 3, 30]},
            {'cls': 'rice_bowl', 'xyz': [300, 200, 10]}]
    pairs = dn.nested_pairs(dets, ITEMS)
    assert len(pairs) == 1 and pairs[0][0] is dets[1] and pairs[0][1] is dets[0]


def test_sideways_offset_is_pushed_diagonally_to_far_wall():
    """11-30 실물: 밥그릇이 국그릇 안에서 옆(y)으로 12 mm 쏠림 → 반지름 방향만으로는 밀 데가 없었다."""
    soup = np.array([510.5, -55.9])
    rice = np.array([510.5, -43.6])
    pl = dn.plan_inside_push(rice, soup, RI['radius_mm'], RO['radius_mm'], C)
    assert pl['push'] and pl['gap_before'] < C['need_mm'] <= pl['gap_after'] + 1e-6
    assert pl['u'][1] < -0.5 and pl['u'][0] > 0                   # 옆 쏠림을 되돌리며 먼 쪽으로
    assert np.allclose(pl['start'], rice)
