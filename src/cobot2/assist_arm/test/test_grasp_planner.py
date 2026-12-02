"""grasp_planner: 가짜 위에서 본 깊이·마스크로 측정·계획 확인 (로봇 없이)."""
import os

import numpy as np

from assist_arm.execution import grasp_planner as gp

CFG = gp.load_profiles(os.path.join(os.path.dirname(__file__), '..', 'config', 'grasp_profiles.yaml'))
INTR = {'fx': 600.0, 'fy': 600.0, 'ppx': 320.0, 'ppy': 240.0}
POSX = [0.0, 0.0, 500.0, 0.0, 180.0, 0.0]          # 카메라가 테이블(z=0) 위 500mm 에서 수직 아래
G2C = np.eye(4)


def _scene(shape='disk', r_mm=40.0, top=100.0, length=150.0, width=15.0, angle=30.0):
    h, w = 480, 640
    depth = np.full((h, w), 500, np.uint16)
    ys, xs = np.mgrid[0:h, 0:w]
    zc = 500.0 - top
    X = (xs - INTR['ppx']) * zc / INTR['fx']
    Y = (ys - INTR['ppy']) * zc / INTR['fy']
    if shape == 'disk':
        mask = X ** 2 + Y ** 2 <= r_mm ** 2
    else:
        t = np.radians(angle)
        a, b = X * np.cos(t) + Y * np.sin(t), -X * np.sin(t) + Y * np.cos(t)
        mask = (np.abs(a) <= length / 2) & (np.abs(b) <= width / 2)
    depth[mask] = int(zc)
    return mask, depth


def test_cup_across():
    mask, depth = _scene('disk', r_mm=40.0, top=100.0)
    m = gp.measure(mask, depth, INTR, G2C, POSX)
    assert abs(m['top_z'] - 100.0) < 3 and abs(m['width'] - 80.0) < 6
    p, why = gp.plan('cup', m, CFG, robot_xy=(-400.0, 0.0))
    assert why == '' and abs(p['open_mm'] - 100.0) < 8
    assert abs(p['grasp_xyz'][2] - 65.0) < 4               # 윗면 100 - 35
    assert p['expect_mm'][0] < 80 < p['expect_mm'][1]


def test_spoon_rotated():
    mask, depth = _scene('bar', top=8.0, length=150.0, width=15.0, angle=30.0)
    m = gp.measure(mask, depth, INTR, G2C, POSX)
    assert abs(m['length'] - 150.0) < 10 and abs(m['width'] - 15.0) < 5
    p, _ = gp.plan('spoon', m, CFG)
    # 그리퍼 벌림 방향은 긴 축에 수직 → 이미지 30° 긴 축 ↔ yaw 차이 90°
    assert abs(abs(gp._wrap90(p['yaw_deg'] - m['yaw_deg'])) - 90.0) < 1.0
    assert p['open_mm'] < 40


def test_bowl_rim_and_too_big():
    mask, depth = _scene('disk', r_mm=70.0, top=60.0)
    m = gp.measure(mask, depth, INTR, G2C, POSX)
    p, _ = gp.plan('rice_bowl', m, CFG, robot_xy=(-400.0, 0.0))
    assert p['mode'] == 'rim' and np.hypot(p['grasp_xyz'][0] - m['center'][0], p['grasp_xyz'][1] - m['center'][1]) > 60
    p2, why = gp.plan('cup', m, CFG)                       # 140mm 컵은 across 불가
    assert p2 is None and '그리퍼' in why
