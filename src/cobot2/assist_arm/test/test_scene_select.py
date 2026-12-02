import numpy as np

from assist_arm.common.geometry import get_robot_pose_matrix, transform_to_base
from assist_arm.common.scene_select import (CamToBase, all_response, nearest_object, one_response, parse_aliases,
                                            scene_objects)

SCENE = {'camera_stationary': True, 'objects': [
    {'track_id': 0, 'class': 'rice_bowl', 'confidence': 0.9, 'camera_xyz_m': [0.10, 0.02, 0.45]},
    {'track_id': 1, 'class': 'plate', 'confidence': 0.8, 'camera_xyz_m': [-0.12, 0.05, 0.47]},
    {'track_id': 2, 'class': 'bottle', 'confidence': 0.7, 'camera_xyz_m': [0.0, -0.15, 0.40]},
    {'track_id': 3, 'class': 'cup', 'confidence': 0.2, 'camera_xyz_m': [0.0, 0.0, 0.4]},      # 확신 낮음
    {'track_id': 4, 'class': 'cup', 'confidence': 0.9, 'camera_xyz_m': None},                 # 깊이 없음
]}
AL = parse_aliases(['water_bottle:bottle', 'bowl:rice_bowl|soup_bowl'])


def test_parse_and_units():
    objs = scene_objects(SCENE, 0.4)
    assert [o['cls'] for o in objs] == ['rice_bowl', 'plate', 'bottle']
    assert np.allclose(objs[0]['cam_mm'], [100, 20, 450])


def test_all_response_indices_and_alias():
    objs = scene_objects(SCENE, 0.4)
    flat = all_response(objs, ['bowl', 'plate', 'rice_bowl', 'cup'], AL)
    rows = np.array(flat).reshape(-1, 6)
    assert rows[:, 4].tolist() == [2.0, 1.0]          # 이름이 같은 rice_bowl 이 별칭 bowl 보다 먼저
    flat = all_response(objs, ['bowl', 'water_bottle'], AL)
    assert np.array(flat).reshape(-1, 6)[:, 4].tolist() == [0.0, 1.0]
    assert one_response(objs, 'water_bottle', AL) == [0.0, -150.0, 400.0]
    assert one_response(objs, 'spoon', AL) == [0.0, 0.0, 0.0]


def test_handeye_matches_robot_io_and_nearest():
    T = np.eye(4)
    T[:3, 3] = [30, 75, -230]
    posx = [400, 0, 400, 0, 180, 0]
    tb = CamToBase('handeye', T)
    objs = scene_objects(SCENE, 0.4)
    for o in objs:
        o['base'] = tb(o, posx)
        assert np.allclose(o['base'], transform_to_base(o['cam_mm'], T, posx))
    tip = objs[1]['base'][:2] + [30, -20]
    o, d = nearest_object(objs, tip, 120.0)
    assert o['cls'] == 'plate' and abs(d - np.hypot(30, 20)) < 1e-6
    o, _ = nearest_object(objs, tip, 120.0, classes={'rice_bowl'})
    assert o is None                                  # 밥그릇은 멀어서 반경 밖
    fixed = CamToBase('fixed', T_b2c_fixed=get_robot_pose_matrix(*posx) @ T)
    assert np.allclose(fixed(objs[0]), objs[0]['base'])
    assert CamToBase('handeye', T)(objs[0], None) is None


def test_rigid_error_does_not_change_selection():
    """손눈 보정이 틀려도 손끝·물체가 같은 변환이면 고르는 물체는 같다"""
    posx = [400, 0, 400, 0, 180, 0]
    good, bad = np.eye(4), get_robot_pose_matrix(15, -10, 5, 3, 2, -4)
    objs = scene_objects(SCENE, 0.4)
    tip_cam = objs[0]['cam_mm'] + [20, 10, -60]       # 그릇 위 6 cm 에 뜬 손끝
    for T in (good, bad):
        tb = CamToBase('handeye', T)
        for o in objs:
            o['base'] = tb(o, posx)
        o, _ = nearest_object(objs, tb(tip_cam, posx), 120.0)
        assert o['cls'] == 'rice_bowl'
