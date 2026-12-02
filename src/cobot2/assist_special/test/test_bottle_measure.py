"""12-02: 잡은 물통 목을 손목 depth 로 재는 계산 (neck_from_depth) — 형님 교시 p1 에서 찍은 실제 depth 로 시험."""
import os

import numpy as np
import pytest

BT = pytest.importorskip('assist_special.bottle_taught')
from assist_arm.common.geometry import get_robot_pose_matrix  # noqa: E402

FIX = os.path.join(os.path.dirname(__file__), 'fixtures', 'bottle_p1_depth_20261202.npz')
HANDEYE = os.path.join(os.path.dirname(__file__), '..', '..', 'assist_arm', 'config', 'T_gripper2camera_tcp174.npy')


def _load():
    z = np.load(FIX)
    K = z['K']
    intr = {'fx': K[0], 'fy': K[4], 'ppx': K[2], 'ppy': K[5]}
    posx = z['posx']
    T = get_robot_pose_matrix(*posx) @ np.load(HANDEYE)
    return z['depth'], intr, T, posx


def test_p1_neck_matches_manual_measurement():
    """p1 (TCP 97.89) 에서 손으로 잰 값: 축 TCP 앞 34.6 mm, 옆 ~1, 입구 윗면 TCP 위 ~54"""
    d, intr, T, posx = _load()
    m, why = BT.neck_from_depth(d, intr, T, posx, expect_ahead=49.6, expect_top=54.1)
    assert m is not None, why
    assert abs(m['ahead'] - 34.6) < 5.0
    assert abs(m['lat']) < 6.0
    assert abs(m['top_rel'] - 54.1) < 5.0


def test_empty_depth_reports_reason():
    d, intr, T, posx = _load()
    m, why = BT.neck_from_depth(np.zeros_like(d), intr, T, posx, 49.6, 54.1)
    assert m is None and why
