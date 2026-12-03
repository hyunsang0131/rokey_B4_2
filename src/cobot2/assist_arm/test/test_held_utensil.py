"""쥔 수저 높이 재기 (execution/held_utensil.py, utensil_line.held_points) — 2026-11-30."""
from pathlib import Path
import sys

import numpy as np

from assist_arm.execution import held_utensil as hu

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'yolo_container' / 'assist_yolo'))
from assist_yolo import utensil_line as ul  # noqa: E402


def utensil_points(shift_z=0.0, tilt=0.0, rng=None):
    """공구 좌표: 머리 쪽(+y)으로 20~70 mm 보이는 수저 윗면. 기준 윗면 z = 48 (목 근처에서 머리로 갈수록 2 mm 올라옴)."""
    rng = np.random.default_rng(0) if rng is None else rng
    s = rng.uniform(20, 70, 3000)
    x = rng.uniform(-6, 6, s.size)
    z = 48.0 - 0.04 * (s - 20) + shift_z + tilt * s + rng.normal(0, 0.4, s.size)
    return np.column_stack((x, s, z))


def test_profile_side_and_compare_recovers_shift_and_tilt():
    ref = hu.profile(utensil_points(), hu.head_dir_in_tool([0.0, -1.0, 0.0]))
    assert hu.visible_side(ref) == 'head' and len(ref) >= 10
    meas = hu.profile(utensil_points(shift_z=-3.0, tilt=0.02, rng=np.random.default_rng(1)),
                      hu.head_dir_in_tool([0.0, -1.0, 0.0]))
    fit = hu.compare(meas, ref)
    assert abs(fit['a'] + 3.0) < 0.4 and abs(fit['b'] - 0.02) < 0.01 and fit['rms'] < 0.6


def test_apply_moves_bottom_and_rejects_bad_fit():
    plan = {'bottom_above_tip': 1.5, 'handle_in_tool': [0.0, -1.0, 0.0]}
    ok, _ = hu.apply(plan, {'a': -3.0, 'b': 0.0, 'n': 12, 'rms': 0.4}, ref_bottom_above_tip=-2.0)
    assert ok and abs(plan['bottom_above_tip'] - 1.0) < 1e-9          # 기준(−2)보다 3 mm 위로 쥠 → +1
    assert plan['held_measured']['bottom_above_tip_plan'] == 1.5
    plan2 = {'bottom_above_tip': 1.5, 'handle_in_tool': [0.0, -1.0, 0.0]}
    assert not hu.apply(plan2, {'a': -3.0, 'b': 0.0, 'n': 12, 'rms': 3.0}, -2.0)[0] and plan2['bottom_above_tip'] == 1.5
    assert not hu.apply(plan2, None, -2.0)[0]


def test_head_direction_flips_side():
    pts = utensil_points()
    assert hu.visible_side(hu.profile(pts, hu.head_dir_in_tool([0.0, 1.0, 0.0]))) == 'handle'


def test_held_points_picks_mask_mostly_near_camera():
    intr = {'fx': 640.0, 'fy': 640.0, 'ppx': 320.0, 'ppy': 240.0}
    depth = np.full((480, 640), 330.0)
    held = np.zeros((480, 640), bool)
    held[200:470, 300:360] = True
    depth[held] = 200.0
    lying = np.zeros((480, 640), bool)                    # 바닥 수저: 쥔 수저 아래로 조금 겹친 마스크
    lying[180:230, 100:340] = True
    pts = ul.held_points([lying, held], depth, intr)
    assert pts is not None and np.allclose(pts[:, 2], 200.0)
    v = pts[:, 1] / pts[:, 2] * 640 + 240
    assert v.max() - v.min() > 200                         # 겹친 일부가 아니라 쥔 수저 전체


def test_tilt_far_from_plan_is_not_used_12_01():
    """12-01 실물: 포크 머리 쪽 측정 16.0° vs 계획(비전 기울기 34.2° − 숙임 25°) 9.2° → 그대로 수평 보정하자 기울게 놓임.
    손잡이 쪽 측정(10.9 vs 11.1, 21.0 vs 21.3)처럼 계획과 5° 안이면 쓴다."""
    import math
    plan = {'rel_pitch': 9.2, 'bottom_above_tip': 4.0, 'handle_in_tool': [0.0, -1.0, 0.0]}
    ok, note = hu.check_tilt(plan, {'a': -4.88, 'b': math.tan(math.radians(16.0)), 'n': 11, 'rms': 0.85}, 'head')
    assert not ok and '6.8° 달라' in note and plan['bottom_above_tip'] == 4.0
    ok, _ = hu.check_tilt({'rel_pitch': 11.1}, {'a': -2.2, 'b': math.tan(math.radians(10.9)), 'n': 14, 'rms': 0.34}, 'handle')
    assert ok


def test_axial_grip_from_visible_end_12_03():
    """12-03 실물: 그릇 안 기운 숟가락(27°)을 집어 선반에 놓으니 축 방향(−y)으로 밀림 — 계획한 '머리에서 71 mm'와
    실제 잡은 거리가 달랐다. 쥔 수저 윗면 점에서 보이는 쪽 끝까지 축 거리로 실제 값을 잰다."""
    import numpy as np
    import pytest
    from assist_arm.execution import held_utensil as hu
    rng = np.random.default_rng(1)
    hd = np.array([0.0, 1.0])                                   # 머리 = 공구 +y
    s = np.linspace(5.0, 64.0, 300)                             # 실제로는 머리에서 64 mm 를 쥠 (보이는 머리 쪽)
    pts = np.c_[rng.normal(0, 3, s.size), s, np.full(s.size, 60.0)]
    assert hu.axial_grip(pts, hd, 'head', 137.0) == pytest.approx(64.0, abs=1.0)
    s2 = np.linspace(-73.0, -5.0, 300)                          # 손잡이 쪽이 보임: 끝이 −73 → 머리에서 137 − 73 = 64
    pts2 = np.c_[rng.normal(0, 3, s2.size), s2, np.full(s2.size, 60.0)]
    assert hu.axial_grip(pts2, hd, 'handle', 137.0) == pytest.approx(64.0, abs=1.0)
    assert hu.axial_grip(pts2[:10], hd, 'handle', 137.0) is None   # 점 부족
    assert hu.axial_grip(pts2, hd, 'handle', None) is None           # 길이 모르면 손잡이 쪽으로는 못 잼
