"""붙인 두·세 손가락 가리키기(point2/point3) 와 벌린 V자(v_sign) 구분."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from assist_arm.common.features import pointing_fingers, rule_gesture  # noqa: E402


def _hand(ext, spread):
    """ext: 펴진 손가락 이름들, spread: 펴진 손가락 끝 사이 x 간격 (이미지 비율)"""
    p = np.zeros((21, 3), np.float32)
    p[0] = [0.5, 0.8, 0]
    names = ['index', 'middle', 'ring', 'pinky']
    mcp = {'index': 5, 'middle': 9, 'ring': 13, 'pinky': 17}
    for i, f in enumerate(names):
        x = 0.47 + 0.02 * i
        b = mcp[f]
        p[b] = [x, 0.7, 0]
        k = [n for n in names if n in ext].index(f) if f in ext else 0
        if f in ext:
            tx = 0.47 + spread * k
            p[b + 1], p[b + 2], p[b + 3] = [x, 0.62, 0], [tx, 0.56, 0], [tx, 0.5, 0]
        else:
            p[b + 1], p[b + 2], p[b + 3] = [x, 0.66, 0], [x, 0.7, 0], [x, 0.74, 0]
    p[1:5] = [[0.53, 0.76, 0], [0.55, 0.73, 0], [0.54, 0.71, 0], [0.52, 0.72, 0]]
    return p


def test_one_two_three_together():
    assert pointing_fingers(_hand(['index'], 0.0)) == 1
    assert pointing_fingers(_hand(['index', 'middle'], 0.02)) == 2
    assert pointing_fingers(_hand(['index', 'middle', 'ring'], 0.02)) == 3
    assert rule_gesture(_hand(['index', 'middle'], 0.02))[0] == 'point2'
    assert rule_gesture(_hand(['index', 'middle', 'ring'], 0.02))[0] == 'point3'


def test_v_sign_spread_is_not_pointing():
    v = _hand(['index', 'middle'], 0.08)
    assert pointing_fingers(v) == 0
    assert rule_gesture(v)[0] == 'v_sign'


def test_pinky_is_seat():
    from assist_arm.common.features import SEAT_POINT
    p = _hand(['pinky'], 0.0)
    assert pointing_fingers(p) == SEAT_POINT
    assert rule_gesture(p)[0] == 'point_seat'


def test_point_hint_prefers_model_then_rule():
    from types import SimpleNamespace as NS
    from assist_arm.common.features import PointHint
    h = PointHint('realsense', max_age=10.0)
    p = _hand(['index'], 0.0)
    assert h.n_point(p) == 1                                   # 모델 결과 없음 → 규칙
    h.on_gesture(NS(label='point3', source='sklearn3d@realsense'))
    assert h.n_point(p) == 3                                   # 모델 결과 우선 (세 손가락 = 자리)
    h.on_gesture(NS(label='point2', source='rule@realsense'))  # 규칙 결과·다른 카메라는 무시
    h.on_gesture(NS(label='point2', source='seq@webcam'))
    assert h.n_point(p) == 3
    h.max_age = -1.0
    assert h.n_point(p) == 1                                   # 오래되면 다시 규칙
