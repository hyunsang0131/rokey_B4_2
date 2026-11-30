"""기울어진 수저 집기·수평으로 놓기 (execution/utensil_grasp.py, robot_io 연결). 2026-11-30."""
import math
from pathlib import Path

import numpy as np
import yaml

from assist_arm.execution import utensil_grasp as ug
from assist_arm.execution.perception_v2 import grip_yaw_for_handle
from assist_arm.execution.robot_io import RobotIO

CFG = Path(__file__).resolve().parents[1] / 'config'
LAYOUT = yaml.safe_load((CFG / 'table_layout.yaml').read_text())
TABLE = LAYOUT['table_z_mm']
SHAPE = LAYOUT['storage']['utensil_shape']


def support(xy):
    return TABLE


def plan(line, cls='spoon', dishes=()):
    return ug.plan_grasp(line, cls, LAYOUT, support, dishes, grip_from_head=SHAPE['grip_from_head_mm'],
                         grip_yaw_for_handle=grip_yaw_for_handle)


def tilted_line(head, pitch_deg, heading_deg=0.0, length=142.0):
    p, h = math.radians(pitch_deg), math.radians(heading_deg)
    return {'head': np.array(head, float), 'axis': np.array([math.cos(p) * math.cos(h), math.cos(p) * math.sin(h),
                                                              math.sin(p)]), 'length': length}


def test_flat_spoon_vertical_grip_at_centre_of_mass():
    g, why = plan(tilted_line([400, 0, TABLE + 4], 0.0))
    assert g, why
    assert g['tilt'] == 0 and g['euler'][:2] == [0.0, 180.0]
    from scipy.spatial.transform import Rotation
    assert np.allclose(Rotation.from_euler('ZYZ', g['euler'], degrees=True).as_matrix(), g['rot'].as_matrix(), atol=1e-9)
    assert abs(g['t'] - 73) <= 2                                       # 머리에서 73 mm (실측 무게중심)
    assert abs(g['tip'][2] - (TABLE + 2)) < 1.0                        # 평평한 수저 실측(지지면 위 2)과 같음
    # 손가락이 닫히는 축(공구 x)이 손잡이와 직각 → 패드 면이 손잡이와 평행
    assert abs(np.dot(g['rot'].apply([1, 0, 0]), [1, 0, 0])) < 1e-6


def test_depth_noise_slightly_low_is_raised_not_rejected():
    g, why = plan(tilted_line([400, 0, TABLE + 2.5], 0.0))
    assert g, why
    assert g['tcp'][2] >= TABLE + 72 + 2 - 1e-6


def test_spoon_leaning_in_bowl_grabs_handle_outside_rim_with_tilt():
    bowl = {'xy': [450, 0], 'radius': 55.0, 'rim_top_z': TABLE + 58}
    line = tilted_line([440, 0, TABLE + 7], 30.0)                      # 머리는 그릇 바닥, 손잡이는 테두리 위로
    g, why = plan(line, dishes=[bowl])
    assert g, why
    assert np.hypot(*(g['tip'][:2] - np.array(bowl['xy']))) >= 55 + 10    # 그릇 테두리 밖에서 잡음
    assert g['tilt'] == 25                                              # 30° > 25° → 25° 숙임
    assert g['rel_pitch'] < 6
    assert g['t'] <= 0.95 * 142


def test_utensil_flat_on_plate_is_grasped_inside_above_plate_floor():
    plate = {'xy': [450, 0], 'radius': 114.0, 'rim_top_z': TABLE + 22, 'floor_z': TABLE + 4}
    g, why = plan(tilted_line([420, -40, TABLE + 8], 0.0), dishes=[plate])     # 접시 바닥(+4) 위에 누운 수저
    assert g, why
    assert g['where'] == 'inside_dish' and g['tip'][2] >= TABLE + 4 + 2 - 1e-6


def test_spoon_lying_inside_soup_bowl_without_protruding_handle_goes_inside():
    bowl = {'xy': [450, 0], 'radius': 69.5, 'rim_top_z': TABLE + 56, 'floor_z': TABLE + 6}
    g, why = plan(tilted_line([381, 0, TABLE + 9], 15.0), dishes=[bowl])
    assert g, why
    assert g['where'] == 'inside_dish' and g['tilt'] == 0
    assert TABLE + 56 - g['tip'][2] <= 55                              # 그리퍼 몸체는 테두리 위


def test_inside_too_close_to_wall_is_rejected():
    bowl = {'xy': [450, 0], 'radius': 55.0, 'rim_top_z': TABLE + 58, 'floor_z': TABLE + 7}
    g, why = plan(tilted_line([470, -45, TABLE + 9], 5.0, heading_deg=90.0, length=100.0), dishes=[bowl])
    assert g is None and why in ('inside_wall', 'inside_floor', 'inside_too_deep', 'below_surface')


def test_inside_is_preferred_when_fingers_fit():
    """국그릇(넓음)에 걸친 숟가락: 손잡이가 밖으로 나와 있어도 안에서 잡을 수 있으면 안에서."""
    bowl = {'xy': [450, 0], 'radius': 69.5, 'rim_top_z': TABLE + 56, 'floor_z': TABLE + 6}
    g, why = plan(tilted_line([400, 0, TABLE + 9], 30.0), dishes=[bowl])
    assert g, why
    assert g['where'] == 'inside_dish'


def test_narrow_rice_bowl_falls_back_to_handle_outside():
    """밥그릇(좁음): 벌린 손가락이 안벽에 닿으면 밖으로 나온 손잡이를 잡는다."""
    bowl = {'xy': [450, 0], 'radius': 55.0, 'rim_top_z': TABLE + 58, 'floor_z': TABLE + 7}
    g, _ = plan(tilted_line([440, 0, TABLE + 7], 30.0), dishes=[bowl])
    assert g['where'] in ('outside', 'above_rim')


def test_prefer_inside_off_takes_outside_first():
    bowl = {'xy': [450, 0], 'radius': 69.5, 'rim_top_z': TABLE + 56, 'floor_z': TABLE + 6}
    lay = {**LAYOUT, 'utensil_3d': {**LAYOUT['utensil_3d'], 'prefer_inside': False}}
    g, _ = ug.plan_grasp(tilted_line([400, 0, TABLE + 9], 30.0), 'spoon', lay, support, [bowl],
                         grip_from_head=SHAPE['grip_from_head_mm'], grip_yaw_for_handle=grip_yaw_for_handle)
    assert g['where'] in ('outside', 'above_rim')


def test_place_levels_handle_to_minus_y_and_head_on_edge():
    g, _ = plan(tilted_line([440, 0, TABLE + 7], 30.0), dishes=[{'xy': [450, 0], 'radius': 55, 'rim_top_z': TABLE + 58}])
    shelf = TABLE + LAYOUT['storage']['holders']['U1']['z_mm']
    p = ug.plan_place(g, [90, -563], lambda xy: shelf, LAYOUT, head_edge_y=SHAPE['head_edge_y_mm'], place_tip_z=2.0)
    handle_now = p['rot'].apply(g['handle_in_tool'])
    assert np.allclose(handle_now, [0, -1, 0], atol=1e-6)               # 수평, 손잡이 −y (머리 +y)
    assert abs(p['tip'][1] - (SHAPE['head_edge_y_mm'] - g['t'])) < 1e-6  # 머리 끝이 구역 변에
    assert p['tcp'][2] >= shelf + 72 + 2 - 1e-6                        # 실행기 손끝 하한 통과


def test_large_pitch_is_levelled_only_to_limit():
    g, _ = plan(tilted_line([500, 0, TABLE + 7], 60.0))
    assert g is not None
    r, angle = ug.level_rotation(g['handle_in_tool'], level_max_deg=35.0)
    assert abs(angle - 35.0) < 1e-6


class _IO(RobotIO):
    pass


def _io():
    io = _IO.__new__(_IO)
    io.layout, io.table_z = LAYOUT, TABLE
    io.moves, io.grips = [], []
    io.held_rim = io.held_utensil = io.holding = None
    io.speed = lambda k: 100.0
    io.get_logger = lambda: type('L', (), {'info': lambda *a: None, 'warn': lambda *a: None})()
    io.move_approach = lambda pre, tgt, v: io.moves.append(('approach', pre, tgt))
    io.movel = lambda pos, v: io.moves.append(('movel', pos))

    def grip(close, width=None):
        io.grips.append((close, width))
        if not close:
            io.holding = io.held_utensil = None
    io.grip = grip
    return io


def test_robot_io_pick_then_place_levelled():
    io = _io()
    det = {'cls': 'spoon', 'xyz': np.array([480.0, 0, 40]), 'line': tilted_line([440, 0, TABLE + 7], 30.0)}
    bowl = {'cls': 'rice_bowl', 'xyz': np.array([450.0, 0, TABLE + 7])}
    io.pick_utensil_line('spoon', det, [bowl, det])
    assert io.holding == 'spoon' and io.held_utensil is not None
    grasp = io.moves[0][2]
    assert abs(grasp[4]) < 180 and len(grasp) == 6                      # 숙인 자세 (ZYZ)
    assert io.grips[0] == (False, round((13.55 + 2 * 7.0) * 10))         # 손잡이 폭 13.55(실측) + 여유 7×2
    io.place('spoon', [90.0, -563.0])                                   # 선반 U1: 수평으로 돌려 놓기
    assert io.holding is None
    assert io.grips[-1] == (False, None)


def test_measured_handle_width_sets_preopen_and_helps_inside_fit():
    bowl = {'xy': [450, 0], 'radius': 55.0, 'rim_top_z': TABLE + 58, 'floor_z': TABLE + 7}
    wide = tilted_line([440, 0, TABLE + 7], 30.0)
    g_default, _ = plan(wide, dishes=[bowl])
    assert abs(g_default['open_mm'] - 27.55) < 1e-6                    # 설정값(실측) 13.55 + 14
    measured = {**wide, 'handle_width': 17.0}
    g, _ = plan(measured, dishes=[bowl])
    assert abs(g['open_mm'] - 27.55) < 1e-6                            # 실측 설정값 우선 (인식 폭 17 은 무시)


def test_rim_and_shelf_utensil_preopen_widths():
    io = _io()
    io.slot_orientation = lambda item, xy: [0.0, 180.0, 0.0]
    _, _, opening, _ = io.grasp_pose('soup_bowl', [130.0, -400.0, 0.0], -8.0)
    assert opening == round((4.2 + 2 * 8.0) * 10)                     # 국그릇 테두리 4.2 + 여유 8×2 = 20.2 mm
    _, _, opening, _ = io.grasp_pose('fork', [240.0, -568.0, 0.0], -8.0)
    assert opening == round((13.6 + 2 * 7.0) * 10)                    # 포크 손잡이 13.6 + 14


def test_vision_dz_is_applied_along_camera_ray():
    from assist_arm.execution.robot_io import ray_shift_z
    origin = np.array([288.0, 83.0, 389.0])
    p = np.array([433.0, 25.0, 14.0])
    q = ray_shift_z(origin, p, -12.0)
    assert abs(q[2] - 2.0) < 1e-9
    d = q[:2] - p[:2]
    assert 4.0 < np.linalg.norm(d) < 5.5 and np.dot(d, p[:2] - origin[:2]) > 0   # 카메라에서 먼 쪽으로 약 5 mm


def test_flat_utensil_height_comes_from_surface_not_vision():
    g, _ = plan(tilted_line([500, 0, TABLE + 9], 0.5))                  # 비전이 윗면을 9 mm 로 높게 봐도
    assert g['flat'] and abs(g['tip'][2] - (TABLE + 2.0)) < 0.2          # 식탁 + 2 mm (실측, 패드 기울기 여유만큼 미세 상승)
    plate = {'xy': [500, 60], 'radius': 114.0, 'rim_top_z': TABLE + 22, 'floor_z': TABLE + 4}
    g, _ = plan(tilted_line([480, 60, TABLE + 12], 0.0), dishes=[plate])
    assert abs(g['tip'][2] - (TABLE + 4 + 2.0)) < 0.2                    # 접시 위: 접시 바닥 + 2 mm
    g, _ = plan(tilted_line([440, 0, TABLE + 7], 30.0), dishes=[{'xy': [450, 0], 'radius': 55, 'rim_top_z': TABLE + 58}])
    assert not g['flat']                                                 # 기울어진 수저는 비전 높이


def test_tilted_utensil_height_anchored_to_floor_under_low_end():
    bowl = {'xy': [450, 0], 'radius': 69.5, 'rim_top_z': TABLE + 56, 'floor_z': TABLE + 6}
    true_line = tilted_line([400, 0, TABLE + 6 + 4], 30.0)               # 머리 끝이 국그릇 바닥(+6)에, 윗면 +4
    biased = {**true_line, 'head': true_line['head'] + [0, 0, 7.0]}      # 비전 높이 +7 mm 치우침
    g_true, _ = plan(true_line, dishes=[bowl])
    g, _ = plan(biased, dishes=[bowl])
    assert abs(g['anchor_shift'] + 7.0) < 1e-6
    assert np.allclose(g['tip'], g_true['tip'], atol=1e-6)               # 치우침이 사라짐
    floating = {**true_line, 'head': true_line['head'] + [0, 0, 25.0]}   # 끝이 면에서 너무 멀면 비전 그대로
    g2, _ = plan(floating, dishes=[bowl])
    assert g2 is None or g2['anchor_shift'] == 0.0


def test_center_offset_shifts_tcp_toward_finger_a_for_vision_utensils():
    lay0 = {**LAYOUT, 'grip_center_offset_mm': 0.0}
    line = tilted_line([400, 0, TABLE + 4], 0.0, heading_deg=60.0)
    g0, _ = ug.plan_grasp(line, 'spoon', lay0, support, [], grip_from_head=SHAPE['grip_from_head_mm'],
                          grip_yaw_for_handle=grip_yaw_for_handle)
    g1, _ = plan(line)
    shift = g1['tcp'] - g0['tcp']
    a_dir = g1['rot'].apply([1.0, 0.0, 0.0])
    assert abs(np.linalg.norm(shift) - LAYOUT['grip_center_offset_mm']) < 1e-6
    assert np.dot(shift, a_dir) > 0                                     # A 손가락(공구 +x) 쪽
    assert np.allclose(g1['tip'], g0['tip'])                             # 잡는 점(물체 쪽)은 그대로


def test_detections_outside_workspace_are_dropped():
    io = _io()
    spoon = {'cls': 'spoon', 'xyz': np.array([478.0, -11.0, 15.0])}
    floor = {'cls': 'fork', 'xyz': np.array([614.0, 506.0, -216.0])}     # 11-30 실측: 식탁 밖 바닥의 오검출
    low = {'cls': 'fork', 'xyz': np.array([450.0, 0.0, -120.0])}         # 식탁 안이지만 식탁보다 한참 아래
    assert io.in_workspace([spoon, floor, low]) == [spoon]


def test_detect_xy_affine_applies_only_for_active_pose():
    io = _io()
    io.wp = {'table_detect_j': [0, 0, 0, 0, 0, 0]}
    io.g = lambda name: 'detect'
    io.layout = {**LAYOUT, 'detect_xy_affine': {'table_detect_j': [[1.0, 0.0, 3.0], [0.0, 1.0, -2.0]]}}
    assert np.allclose(io.correct_xy([400.0, 10.0]), [403.0, 8.0])
    io.g = lambda name: 'observe'                                         # 다른 자세면 보정식 없음
    assert np.allclose(io.correct_xy([400.0, 10.0]), [400.0, 10.0])


def test_yaw_follows_handle_axis_when_given():
    line = tilted_line([400, 0, TABLE + 4], 0.0, heading_deg=0.0)
    a = math.radians(10)
    line['handle_axis'] = np.array([math.cos(a), math.sin(a), 0.0])     # 잡는 구간 손잡이가 10° 다름
    g, _ = plan(line)
    closing = g['rot'].apply([1.0, 0.0, 0.0])
    assert abs(float(np.dot(closing, line['handle_axis']))) < 1e-6       # 손가락 닫히는 축이 손잡이와 직각


def test_merge_views_keeps_one_per_object_seen_in_both_views():
    from assist_arm.execution.robot_io import merge_views
    a = {'cls': 'rice_bowl', 'xyz': np.array([400.0, 10.0, 5.0]), 'view': 'v0', 'view_dist': 90.0}
    b = {'cls': 'soup_bowl', 'xyz': np.array([402.0, 12.0, 5.0]), 'view': 'v1', 'view_dist': 110.0}   # 같은 그릇
    c = {'cls': 'soup_bowl', 'xyz': np.array([401.0, 11.0, 30.0]), 'view': 'v0', 'view_dist': 91.0}  # 같은 자세의 포갬
    d = {'cls': 'spoon', 'xyz': np.array([300.0, 200.0, 2.0]), 'view': 'v0', 'view_dist': 120.0}
    out = merge_views([a, b, c, d])
    ids = [id(x) for x in out]
    assert id(a) in ids and id(c) in ids and id(d) in ids and id(b) not in ids
