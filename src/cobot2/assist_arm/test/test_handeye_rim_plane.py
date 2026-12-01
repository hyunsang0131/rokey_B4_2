"""손눈 보정(TCP 174) + 테두리 높이 광선 보정: 2026-11-29 실물 기록으로 xy 오차 확인."""
from pathlib import Path

import numpy as np
import yaml

from assist_arm.common.geometry import rim_plane_xy, transform_to_base

HERE = Path(__file__).resolve().parent
CFG = HERE.parent / 'config'
LAYOUT = yaml.safe_load((CFG / 'table_layout.yaml').read_text())
T_NEW = np.load(CFG / 'T_gripper2camera_tcp174.npy')
RECS = yaml.safe_load((HERE / 'fixtures' / 'handeye_20261129.yaml').read_text())


def _rim_z(cls):
    rim = LAYOUT['items'][cls]['rim']
    return LAYOUT['table_z_mm'] + rim.get('vision_plane_mm', rim['height_mm'])


def test_rim_plane_correction_brings_dishes_within_6mm():   # 밥그릇 5, 국그릇 5, 접시 1
    for r in RECS:
        raw = transform_to_base(r['camera_mm'], T_NEW, r['posx'])
        xy = rim_plane_xy(r['camera_mm'], T_NEW, r['posx'], _rim_z(r['cls']))
        err_raw = np.hypot(*(raw[:2] - r['truth_xy']))
        err = np.hypot(*(xy - r['truth_xy']))
        assert err < 6.0, (r['truth_xy'], err)
        assert err < err_raw or err < 2.0


def test_rim_plane_is_identity_at_measured_height():
    r = RECS[0]
    p = transform_to_base(r['camera_mm'], T_NEW, r['posx'])
    assert np.allclose(rim_plane_xy(r['camera_mm'], T_NEW, r['posx'], p[2]), p[:2])


def test_handeye_matrix_is_tcp174_based():
    # 링크6 기준 해 z ≈ +25 mm → TCP 174 기준 ≈ −150 (예전 robot_control 파일은 −233.6)
    assert -155.0 < T_NEW[2, 3] < -145.0


def test_single_bowl_with_rim_depth_is_not_treated_as_stacked():
    """11-30 새 인식 자세: 상자 중심 깊이가 테두리에 맞아 바닥이 63 mm 로 높게 나온 밥그릇 하나.
    다른 그릇이 같은 자리에 없으면 단독 그릇으로 계산해야 한다 (예전: 포갬으로 오판해 11.5 mm 틀림)."""
    from assist_arm.execution.robot_io import RobotIO

    class S(RobotIO):
        pass
    io = S.__new__(S)
    io.layout, io.table_z, io.T_g2c = LAYOUT, LAYOUT['table_z_mm'], T_NEW
    io.wp = {}
    io.use_fake_detections = lambda: False
    io.flag = lambda n: False
    io.posx = lambda: [366.79, 79.19, 447.25, 100.53, 179.18, -78.71]
    io._call_detect = lambda t: [103.1, -102.2, 533.0, 0.8, 0, -1]
    io.get_logger = lambda: type('L', (), {'warn': lambda *a: None, 'info': lambda *a: None})()
    d = io.detect_all(['rice_bowl'])[0]
    assert not d['stacked']
    assert np.hypot(*(d['xyz'][:2] - [300.0, -100.0])) < 6.0


def test_merge_views_keeps_bowl_nested_in_another_bowl():
    """11-30 실물: 국그릇 안 밥그릇을 두 자세 모두 밥·국으로 봤는데 종류가 달라도 합치는 규칙 때문에 밥그릇이 사라짐."""
    from assist_arm.execution.robot_io import merge_views
    dets = [{'cls': 'soup_bowl', 'xyz': [535, 10, 5], 'view': 'a', 'view_dist': 50},
            {'cls': 'rice_bowl', 'xyz': [531, 6, 20], 'view': 'a', 'view_dist': 52},
            {'cls': 'soup_bowl', 'xyz': [537, 11, 5], 'view': 'b', 'view_dist': 90},
            {'cls': 'rice_bowl', 'xyz': [533, 8, 20], 'view': 'b', 'view_dist': 91}]
    assert sorted(d['cls'] for d in merge_views(dets)) == ['rice_bowl', 'soup_bowl']
    flip = [{'cls': 'soup_bowl', 'xyz': [400, 0, 5], 'view': 'a', 'view_dist': 40},      # 같은 그릇을 자세마다 다르게 봄
            {'cls': 'rice_bowl', 'xyz': [404, 2, 5], 'view': 'b', 'view_dist': 80}]
    assert [d['cls'] for d in merge_views(flip)] == ['soup_bowl']

