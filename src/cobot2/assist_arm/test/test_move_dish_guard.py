"""move_dish 목적지 외곽 간격과 담긴 그릇 차단 (3f, Claude)."""

from pathlib import Path

import yaml

from assist_arm.execution.table_planner import ACT, BLOCKED, TablePlanner

LAYOUT = yaml.safe_load((Path(__file__).resolve().parents[1] / 'config' / 'table_layout.yaml').read_text())


def det(i, cls, xy):
    return {'id': i, 'cls': cls, 'xyz': [float(xy[0]), float(xy[1]), 0.0], 'fill': 0.0}


def planner():
    return TablePlanner(LAYOUT, LAYOUT['planner_workspace'])


def test_soup_bowl_cannot_land_next_to_another_soup_bowl_within_footprint():
    p = planner()
    bowl, other = det(1, 'soup_bowl', (420, 60)), det(2, 'soup_bowl', (420, -100))
    # 중심 70 mm(예전 60 mm 기준 통과) — 지름 140 두 개는 겹침
    near = p.plan_move_dish(bowl, [bowl, other], {}, {}, 'point', to_xy=[420.0, -30.0])
    assert near.status == BLOCKED and near.reason == 'destination_occupied'
    far = p.plan_move_dish(bowl, [bowl, other], {}, {}, 'point', to_xy=[420.0, 70.0])
    assert far.status == ACT


def test_bowl_with_utensil_inside_is_not_moved():
    p = planner()
    bowl, spoon = det(1, 'rice_bowl', (420, 60)), det(2, 'spoon', (425, 62))
    result = p.plan_move_dish(bowl, [bowl, spoon], {}, {}, 'point', to_xy=[420.0, 200.0])
    assert result.status == BLOCKED and result.reason == 'contains_utensil'
