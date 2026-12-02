"""12-02: 콕 → 두 손가락 옮기기 (point1·point2 바로 위에서 보기) — 고르기·빈자리 판단"""
import numpy as np
import pytest

ML = pytest.importorskip('assist_special.move_look')


def fp(cls):
    return {'rice_bowl': 55.0, 'soup_bowl': 69.5, 'plate': 114.0, 'cup': 38.0, 'spoon': 70.0}.get(cls, 50.0)


def test_pick_nearest_dish_only():
    dets = [{'cls': 'spoon', 'xyz': [600, 50, 0]}, {'cls': 'rice_bowl', 'xyz': [622, 45, 55]},
            {'cls': 'soup_bowl', 'xyz': [726, 15, 50]}]
    d = ML.pick_dish_at(dets, [602, 52], ('rice_bowl', 'soup_bowl', 'plate', 'bowl'), 120.0)
    assert d['cls'] == 'rice_bowl'
    assert ML.pick_dish_at(dets, [300, -300], ('rice_bowl',), 120.0) is None


def test_blockers_free_and_occupied():
    seen = [{'cls': 'cup', 'xyz': [433 + 55 + 38 + 25, 38, 0]}]          # 틈 25 > 20 → 빈자리
    assert ML.blockers(seen, [433, 38], 55.0, fp, 20.0) == []
    seen = [{'cls': 'cup', 'xyz': [433 + 55 + 38 + 10, 38, 0]}]          # 틈 10 < 20 → 막힘
    assert ML.blockers(seen, [433, 38], 55.0, fp, 20.0)


def test_blockers_ignore_the_dish_itself():
    seen = [{'cls': 'rice_bowl', 'xyz': [622, 45, 55]}]
    assert ML.blockers(seen, [600, 40], 55.0, fp, 20.0, exclude_xy=[620, 44]) == []
