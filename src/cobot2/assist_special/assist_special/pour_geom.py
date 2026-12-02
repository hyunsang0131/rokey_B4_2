"""물 따르기 자세 계산 (ROS 없음). 옆에서 잡기 + 바깥쪽(로봇 반대쪽)으로 기울이기.

왜 바꿨나 (11-30 가상 컨트롤러 시험): 위에서 목을 잡고 로봇 쪽으로 기울이면 툴이 로봇을 향해 손목이 컵 너머 ~90 cm
로 가서 80~130° 자세 59개가 전부 도달 불가였다. 게다가 위에서 잡으면 90° 넘게 기울일 때 입구가 그리퍼 쪽을 향해
돌멩이가 그리퍼로 쏟아진다.

새 방식
  - 물통 몸통을 옆에서(로봇 쪽에서 수평으로) 잡는다. 툴 z = d (수평, 베이스 → 컵 방향). 손가락은 몸통 양옆.
  - 따를 때는 d 와 위(z)가 이루는 평면에서 기울인다: 툴 z 는 d → 아래로, 물통 축(바닥→입구)은 위 → d 로.
    그리퍼·손목은 입구 반대쪽(위·로봇 쪽)에 있어 돌멩이 길을 막지 않고, 손목이 로봇 쪽에 남아 닿기 쉽다.
  - 입구 점을 컵 위에 고정한 채 각도마다 TCP 를 계산한다. 세운 상태에선 컵에서 로봇 쪽으로 비켜 있다가
    over_cup_by_deg 까지 입구를 컵 중심 위로 옮긴다.
  - 손목 카메라는 옆을 보게 되므로 수위는 물통을 내려놓고 잰다 (회차마다: 집기 → 따르기 → 옆 자리에 놓기 → 컵 위 관찰).

좌표: 베이스 mm, 두산 ZYZ deg. '손끝'(tip) 은 닫은 손가락 끝, TCP = 손끝 − 툴z × tip_off (tip_off 0 이면 TCP=손끝).
"""
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

Z = np.array([0.0, 0.0, 1.0])


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def pour_dir(cup_xy, c):
    """기울이는 방향 d (수평 단위벡터). 설정 pour_dir_xy 가 있으면 그것, 아니면
    베이스 → 컵 방향을 pour_dir_deg 만큼 돌린 방향 (0 = 바깥쪽, ±90 = 옆으로. 반시계 +)"""
    v = c.get('pour_dir_xy')
    if v is not None:
        return np.r_[unit(v), 0.0]
    a = np.deg2rad(float(c.get('pour_dir_deg', 0.0)))
    r = unit(cup_xy)
    return np.r_[np.cos(a) * r[0] - np.sin(a) * r[1], np.sin(a) * r[0] + np.cos(a) * r[1], 0.0]


def side_rot(d, theta_deg, roll_deg=0.0):
    """툴 자세: theta=0 이면 툴 z = d (수평), theta 만큼 d 쪽 아래로 숙임. roll = 툴 z 둘레 손가락 방향 보정"""
    y = np.cross(Z, d)                               # 툴 y: 수평, d 에 수직 (손가락 닫는 방향 후보)
    x = np.cross(y, d)                               # 툴 x = 위 (오른손 좌표: x × y = z=d)
    R0 = Rotation.from_matrix(np.c_[x, y, d])
    tilt = Rotation.from_rotvec(y * np.deg2rad(theta_deg))   # y 축 둘레: d → 아래(-z), 위(+z) → d
    roll = Rotation.from_rotvec(d * np.deg2rad(roll_deg))
    return tilt * R0 * roll


def to_posx(p, R):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        e = R.as_euler('ZYZ', degrees=True)
    return [float(v) for v in np.r_[p, e]]


def bottle_axis(d, theta_deg):
    """물통 축 (바닥 → 입구): 세우면 +z, 기울이면 d 쪽으로"""
    th = np.deg2rad(theta_deg)
    return np.cos(th) * Z + np.sin(th) * d


def tcp_for_axis_point(p_axis, d, theta_deg, c, tip_off):
    """물통 축 위 잡는 점 p_axis → TCP 자세. 손끝은 축에서 grip_depth_mm 만큼 툴 z 방향(물통 반대편 쪽)"""
    R = side_rot(d, float(c.get('grasp_pitch_deg', 0.0)) + theta_deg, float(c.get('grip_roll_deg', 0.0)))
    tz = R.apply([0, 0, 1.0])
    tip = np.asarray(p_axis, float) + tz * float(c['grip_depth_mm'])
    return to_posx(tip - tz * tip_off, R)


def spout_point(cup_xy, rim_z, d, theta_deg, c, table_z):
    """theta 에서 입구가 있어야 할 점"""
    a = min(1.0, max(0.0, theta_deg / float(c['over_cup_by_deg'])))
    xy = np.asarray(cup_xy, float) - (1 - a) * float(c['spout_start_offset_mm']) * d[:2]
    ax = bottle_axis(d, theta_deg)
    # 물통 바닥이 식탁 위 bottom_clear_mm 이상
    z_need = table_z + float(c['bottom_clear_mm']) + float(c['bottle_length_mm']) * max(0.0, ax[2])
    return np.r_[xy, max(rim_z + float(c['spout_above_rim_mm']), z_need)]


def tilt_tcp(cup_xy, rim_z, d, theta_deg, c, table_z, tip_off):
    sp = spout_point(cup_xy, rim_z, d, theta_deg, c, table_z)
    ax = bottle_axis(d, theta_deg)
    p_axis = sp - ax * float(c['mouth_above_grip_mm'])
    return tcp_for_axis_point(p_axis, d, theta_deg, c, tip_off), sp, p_axis


def round_angles(c, max_angle):
    angles = [0.0, float(c['pre_flow_deg'])]
    a = float(c['pre_flow_deg'])
    while a < max_angle - 1e-6:
        a = min(max_angle, a + float(c['tilt_step_deg']))
        angles.append(a)
    return angles


def check_clear(p_axis, sp, tcp_posx, cup_xy, rim_z, d, theta, c, table_z, tip_off):
    """충돌 가능성 (보수적): 물통 바닥·그리퍼·손목이 식탁·컵에 너무 가까우면 이유 문자열, 아니면 None"""
    ax = bottle_axis(d, theta)
    bottom = sp - ax * float(c['bottle_length_mm'])
    if bottom[2] < table_z + 10.0:
        return f'물통 바닥이 식탁에 닿음 ({theta:.0f}°, z={bottom[2] - table_z:.0f})'
    R = Rotation.from_euler('ZYZ', tcp_posx[3:], degrees=True)
    tz = R.apply([0, 0, 1.0])
    tip = np.asarray(tcp_posx[:3]) + tz * tip_off
    # 그리퍼 몸통: 손끝에서 툴 -z 로 gripper_len_mm 까지
    for k in np.linspace(0, float(c['gripper_len_mm']), 8):
        q = tip - tz * k
        if q[2] < table_z + float(c['gripper_table_clear_mm']):
            return f'그리퍼가 식탁에 가까움 ({theta:.0f}°, z={q[2] - table_z:.0f})'
        r = np.hypot(q[0] - cup_xy[0], q[1] - cup_xy[1])
        if k > float(c['grip_depth_mm']) + 20 and r < float(c['cup_outer_radius_mm']) + float(c['gripper_radius_mm']) \
                and q[2] < rim_z + float(c['gripper_rim_clear_mm']):
            return f'그리퍼가 컵 테두리에 가까움 ({theta:.0f}°)'
    return None


def round_poses(cup_xy, rim_z, c, max_angle, table_z, tip_off):
    """한 회차 기울이기 자세들 [(theta, posx)] (세우기 → 최대 → 세우기). 충돌 가능성이 있으면 ValueError"""
    d = pour_dir(cup_xy, c)
    out = []
    for th in round_angles(c, max_angle):
        tcp, sp, pa = tilt_tcp(cup_xy, rim_z, d, th, c, table_z, tip_off)
        why = check_clear(pa, sp, tcp, cup_xy, rim_z, d, th, c, table_z, tip_off)
        if why:
            raise ValueError(why)
        out.append((th, tcp))
    back = [x for x in reversed(out[:-1])]
    return out + back


def rest_spot(cup_xy, c, bounds=None):
    """회차 사이 물통 내려둘 자리: 컵에서 로봇 쪽(-d)으로 rest_offset_mm"""
    d = pour_dir(cup_xy, c)
    xy = np.asarray(cup_xy, float) - d[:2] * float(c['rest_offset_mm'])
    if bounds is not None:
        xy = np.clip(xy, bounds[0], bounds[1])
    return xy


def side_grasp_poses(bottle_xy, c, table_z, tip_off, approach_dir=None):
    """옆에서(grasp_pitch_deg 만큼 숙여) 잡기: (pre, grasp, lift). 접근 방향 기본 = 따르는 방향과 같은 규칙(pour_dir)"""
    d = np.r_[unit(approach_dir), 0.0] if approach_dir is not None else pour_dir(bottle_xy, c)
    p_axis = np.r_[np.asarray(bottle_xy, float), table_z + float(c['grip_height_mm'])]
    grasp = tcp_for_axis_point(p_axis, d, 0.0, c, tip_off)
    tz = Rotation.from_euler('ZYZ', grasp[3:], degrees=True).apply([0, 0, 1.0])
    pre = list(np.r_[np.asarray(grasp[:3]) - tz * float(c['side_approach_mm']), grasp[3:]])   # 툴 z 를 따라 다가감
    lift = list(np.r_[np.asarray(grasp[:3]) + Z * float(c['side_lift_mm']), grasp[3:]])
    return pre, grasp, lift
