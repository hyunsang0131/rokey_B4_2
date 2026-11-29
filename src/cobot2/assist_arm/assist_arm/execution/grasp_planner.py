"""2단계 맞춤 파지 계획 (호연, 초안) — 로봇·ROS 없이 시험 가능한 순수 계산만.

흐름 (robot_io 에서 쓰는 순서)
  1) 멀리서: 관찰 자세에서 YOLO-seg 로 물체 대략 위치 (base mm)          ← 기존 detect_all
  2) look_pose(): 물체 윗면 위 look.height_mm 에, 손목 카메라 광축이 물체를 지나게 TCP 위치 계산
  3) 가까이서 손목 RealSense 촬영 → YOLO-seg 마스크 + 정렬된 깊이
     measure(): 마스크 픽셀의 3D 점 → 중심·윗면 높이·긴 축 각도·긴/짧은 폭 (base 좌표, mm)
  4) plan(): 물체별 프로필(config/grasp_profiles.yaml)로 잡는 자세·그리퍼 각도·벌림 폭·힘·성공 확인 범위
  5) robot_io: 접근 → 벌림(open_width) → 내려가기 → 닫기(close_force) → 닫힌 폭이 expect 범위인지 확인 → 들기

좌표 약속
  - 카메라 좌표: RealSense 광학 좌표 (x 오른쪽, y 아래, z 앞), mm
  - base 좌표: 로봇 베이스, mm. 각도 yaw 는 base 의 z 축 회전 (deg), 그리퍼 손가락이 벌어지는 방향의 각도
  - 그리퍼 자세: 위에서 수직 (orientation 기본 [0, 180, 0]) 에 yaw 만 더함 → gripper_orientation()
    ※ 두산 ZYZ 오일러에서 yaw 를 어느 각에 더할지는 실물로 한 번 확인 필요 (yaw_index 파라미터)
"""
import os

import numpy as np
import yaml

from assist_arm.common.geometry import get_robot_pose_matrix


def load_profiles(path=''):
    if not path:
        from ament_index_python.packages import get_package_share_directory
        path = os.path.join(get_package_share_directory('assist_arm'), 'config', 'grasp_profiles.yaml')
    with open(os.path.expanduser(path)) as f:
        return yaml.safe_load(f)


def profile_for(cfg, cls):
    p = dict(cfg['profiles'].get('default', {}))
    p.update(cfg['profiles'].get(cls, {}))
    return p


# ---------------------------------------------------------------------------------------------- 2) 다시 보기 자세
def look_pose(obj_xyz, top_z, cfg, gripper2cam, orientation=(0.0, 180.0, 0.0)):
    """물체 위 look.height_mm 에서 손목 카메라 광축이 물체 중심을 지나도록 하는 TCP posx [x,y,z,rx,ry,rz].
    카메라가 TCP 에서 옆으로 떨어져 있어서 TCP 를 그만큼 반대로 옮김 (gripper2cam 의 평행이동 사용)."""
    z = float(top_z) + float(cfg['look']['height_mm'])
    pose = [float(obj_xyz[0]), float(obj_xyz[1]), z] + list(orientation)
    T = get_robot_pose_matrix(*pose)
    cam_in_base = (T @ np.asarray(gripper2cam))[:3, 3]          # 그 자세에서 카메라 원점 위치
    shift = cam_in_base[:2] - np.asarray(obj_xyz[:2], float)     # 카메라가 물체 중심에서 벗어난 만큼
    pose[0] -= float(shift[0])
    pose[1] -= float(shift[1])
    return pose


# ---------------------------------------------------------------------------------------------- 3) 가까이서 재기
def mask_points_cam(mask, depth, intr, min_depth=100.0, max_depth=1500.0, stride=2):
    """마스크(bool HxW) 안 픽셀 → 카메라 좌표 3D 점들 (N,3) mm. 깊이 0·범위 밖은 버림."""
    ys, xs = np.nonzero(mask[::stride, ::stride])
    ys, xs = ys * stride, xs * stride
    z = depth[ys, xs].astype(np.float64)
    ok = (z > min_depth) & (z < max_depth)
    xs, ys, z = xs[ok], ys[ok], z[ok]
    x = (xs - intr['ppx']) * z / intr['fx']
    y = (ys - intr['ppy']) * z / intr['fy']
    return np.stack([x, y, z], axis=1)


def measure(mask, depth, intr, gripper2cam, robot_posx, min_points=50):
    """마스크 + 깊이 → base 좌표 물체 측정값.
    → {'center': (x,y) 윗면 점들 중심, 'top_z', 'yaw_deg' 긴 축 각도, 'length', 'width', 'n'} 또는 None
    윗면: 가장 높은(base z 큰) 점들 기준 — 그릇 안쪽 바닥·옆 테이블 픽셀이 섞여도 영향 적게 백분위수 사용."""
    P = mask_points_cam(mask, depth, intr)
    if len(P) < min_points:
        return None
    T = get_robot_pose_matrix(*robot_posx[:6]) @ np.asarray(gripper2cam)
    B = (np.c_[P, np.ones(len(P))] @ T.T)[:, :3]                # base 좌표
    top_z = float(np.percentile(B[:, 2], 95))
    xy = B[:, :2]
    c = np.median(xy, axis=0)
    d = xy - c
    evals, evecs = np.linalg.eigh(np.cov(d.T))
    major = evecs[:, int(np.argmax(evals))]
    minor = np.array([-major[1], major[0]])
    a, b = d @ major, d @ minor
    length = float(np.percentile(a, 99.5) - np.percentile(a, 0.5))
    width = float(np.percentile(b, 99.5) - np.percentile(b, 0.5))
    yaw = float(np.degrees(np.arctan2(major[1], major[0])))
    center = c + major * (np.percentile(a, 99.5) + np.percentile(a, 0.5)) / 2 + minor * (
        np.percentile(b, 99.5) + np.percentile(b, 0.5)) / 2
    return {'center': center.tolist(), 'top_z': top_z, 'yaw_deg': _wrap90(yaw), 'length': length, 'width': width,
            'n': int(len(P))}


def _wrap90(deg):
    """그리퍼는 180° 대칭 → -90~90 으로"""
    d = (deg + 90.0) % 180.0 - 90.0
    return 90.0 if np.isclose(d, -90.0) else d


# ---------------------------------------------------------------------------------------------- 4) 잡기 계획
def plan(cls, m, cfg, table_z=0.0, robot_xy=(0.0, 0.0)):
    """물체 종류 + 측정값 → (잡기 계획 dict, '') 또는 (None, 이유).
    반환: {'mode','grasp_xyz','approach_xyz','yaw_deg','open_mm','close_force','expect_mm':(lo,hi)}"""
    p = profile_for(cfg, cls)
    gmax = float(cfg.get('gripper_max_mm', 110.0))
    mode = p.get('mode', 'across')
    cx, cy = m['center']
    z = max(m['top_z'] - float(p.get('grip_depth_mm', 0.0)), table_z + float(p.get('min_z_mm', 5.0)))
    tol = float(p.get('tol_mm', 10.0))
    if mode == 'across_long':
        yaw = _wrap90(m['yaw_deg'] + 90.0)            # 손가락이 긴 축에 수직으로 벌어짐 → 짧은 폭을 잡음
        span = m['width']
    elif mode == 'across':
        sym = cls in cfg.get('yaw_symmetric', [])
        if sym:                                       # 둥근 것: 로봇 쪽 방향에 수직으로 (팔이 편한 각)
            yaw = _wrap90(np.degrees(np.arctan2(cy - robot_xy[1], cx - robot_xy[0])) + 90.0)
            span = min(m['width'], m['length'])
        else:
            yaw = _wrap90(m['yaw_deg'] + 90.0)
            span = m['width']
    elif mode == 'rim':
        # 로봇에 가장 가까운 가장자리 점. 손가락이 반지름 방향(가장자리를 안·밖에서)으로 벌어지게
        r = max(m['width'], m['length']) / 2.0
        v = np.array([robot_xy[0] - cx, robot_xy[1] - cy], float)
        v = v / (np.linalg.norm(v) + 1e-9)
        cx, cy = cx + v[0] * r, cy + v[1] * r
        yaw = _wrap90(np.degrees(np.arctan2(v[1], v[0])))
        open_mm = float(p.get('rim_open_mm', 35.0))
        return {'mode': mode, 'grasp_xyz': [cx, cy, z], 'approach_xyz': [cx, cy, z + float(cfg['approach_mm'])],
                'yaw_deg': yaw, 'open_mm': open_mm, 'close_force': float(p.get('close_force', 20.0)),
                'expect_mm': (2.0, open_mm - 5.0)}, ''
    else:
        return None, f'모르는 mode: {mode}'
    open_mm = span + float(p.get('margin_mm', 20.0))
    if open_mm > gmax:
        return None, f'{cls}: 폭 {span:.0f}mm + 여유 > 그리퍼 최대 {gmax:.0f}mm (rim 방식 필요)'
    return {'mode': mode, 'grasp_xyz': [cx, cy, z], 'approach_xyz': [cx, cy, z + float(cfg['approach_mm'])],
            'yaw_deg': yaw, 'open_mm': open_mm, 'close_force': float(p.get('close_force', 20.0)),
            'expect_mm': (max(0.0, span - tol), span + tol)}, ''


def gripper_orientation(yaw_deg, base=(0.0, 180.0, 0.0), yaw_index=2):
    """위에서 수직 자세에 yaw 더하기. 두산 ZYZ 에서 위를 보는 B=180 일 때 A·C 중 어느 쪽이 손목 회전인지
    실물로 확인해서 yaw_index 로 정함 (기본 C)."""
    o = list(base)
    o[yaw_index] = float(o[yaw_index]) + float(yaw_deg)
    return o


def grasp_ok(closed_mm, plan_):
    """닫힌 그리퍼 폭이 예상 범위면 성공 (너무 작으면 놓침, 너무 크면 다른 걸 잡음·걸림)"""
    lo, hi = plan_['expect_mm']
    return lo <= closed_mm <= hi
