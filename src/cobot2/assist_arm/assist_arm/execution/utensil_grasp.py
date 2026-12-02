"""기울어진 수저 집기·수평으로 놓기 (ROS 없이, 단위 시험용). 2026-11-30 Claude.

입력은 베이스 좌표의 수저 축: head(머리 끝, 윗면), axis(머리→손잡이 단위벡터), length.
집기
  - 그리퍼는 수직 하향, 손목 yaw 는 닫히는 방향이 손잡이 수평 방향과 직각 (손가락 면이 손잡이와 평행).
  - 손잡이 기울기가 tilt_start_deg 를 넘으면 닫히는 축을 중심으로 tilt_max_deg 까지만 숙인다.
  - 잡는 점: 머리 끝에서 무게중심 거리(실측, 길이 비례) 근처, 손잡이 구간 안에서
    · 손끝(패드 낮은 쪽 끝 포함)이 지지면 + 여유 위
    · 그릇·접시 테두리 안이면 테두리 꼭대기 + 여유 위
    를 만족하는 가장 가까운 점.
놓기
  - 그리퍼 안의 수저 방향(공구 좌표)을 기억해 두었다가, 수저가 수평·손잡이가 −y(머리 +y)가 되도록 그리퍼를 돌린다.
    수평으로 만드는 회전은 level_max_deg 까지만.
"""
import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

DOWN = np.array([0.0, 0.0, -1.0])
DEFAULTS = {'tip_below_top_mm': 2.0, 'tilt_start_deg': 25.0, 'tilt_max_deg': 25.0, 'rim_clear_mm': 8.0,
            'surface_clear_mm': 2.0, 'pad_half_mm': 10.0, 't_min_frac': 0.45, 't_max_frac': 0.95,
            'step_mm': 2.0, 'level_max_deg': 35.0, 'nominal_length_mm': 142.0, 'max_raise_mm': 4.0,
            'inside_grasp': True, 'prefer_inside': True, 'flat_pitch_deg': 8.0, 'flat_grasp_z_mm': 2.0, 'anchor': True, 'end_top_mm': 4.0, 'anchor_max_mm': 10.0, 'finger_span_mm': 30.0, 'finger_thick_mm': 10.0, 'wall_margin_mm': 6.0,
            'wall_thick_mm': 3.0, 'wall_slope': 0.35, 'finger_reach_mm': 55.0, 'floor_clear_mm': 2.0,
            'handle_thick_mm': 7.0, 'below_bottom_mm': 1.5, 'place_bottom_clear_mm': 0.5, 'place_min_tip_mm': 0.5, 'flat_on_floor_mm': 5.0,
            'place_surface_clear_mm': 0.5, 'anchor_up_max_mm': 2.0, 'below_bottom_tilted_mm': 4.0, 'inside_only': True, 'inside_lift_max_mm': 30.0,
            'end_grasp': True, 'end_grasp_from_end_mm': 10.0}


def center_shift(rot, layout):
    """벌린 두 손가락의 가운데가 TCP 에서 비켜 있는 만큼 TCP 를 옮길 벡터 (공구 x = 손가락이 닫히는 축, A 손가락 쪽 +).
    11-30 실측: 수저 4번 모두 A 손가락 쪽으로 +1~2 mm (평균 1.25) 옮겨야 가운데."""
    o = float(layout.get('grip_center_offset_mm', 0.0))
    return o * np.asarray(rot.apply([1.0, 0.0, 0.0]), float)


def preopen_mm(part_mm, margin_mm, layout):
    """잡을 곳 폭(두께) + 양쪽 여유 → 미리 좁혀 둘 그리퍼 폭 mm (grip_preopen 의 최소·최대 안)."""
    g = layout.get('grip_preopen') or {}
    w = float(part_mm) + 2.0 * float(margin_mm)
    return float(min(max(w, float(g.get('min_open_mm', 10.0))), float(g.get('max_open_mm', 100.0))))


def utensil_open_mm(cls, layout, measured_width=None):
    """수저: 손가락은 손잡이 폭(위에서 본 너비)을 잡는다. 실측 설정값을 우선 (11-30: 인식 폭은 2~3 mm 넓게 나옴),
    설정이 없을 때만 인식 폭."""
    item = (layout.get('items') or {}).get(cls) or {}
    if 'handle_width_mm' in item:
        width = float(item['handle_width_mm'])
    else:
        width = measured_width if measured_width and measured_width > 0 else 12.0
    margin = float((layout.get('grip_preopen') or {}).get('utensil_margin_mm', 7.0))
    return preopen_mm(width, margin, layout)


def cfg_of(layout):
    return {**DEFAULTS, **(layout.get('utensil_3d') or {})}


def handle_heading_deg(axis):
    return math.degrees(math.atan2(axis[1], axis[0]))


def pitch_deg(axis):
    """손잡이 끝이 머리보다 높으면 +."""
    return math.degrees(math.asin(float(np.clip(axis[2], -1.0, 1.0))))


def vertical_rotation(grip_yaw_deg):
    return Rotation.from_euler('ZYZ', [0.0, 180.0, grip_yaw_deg], degrees=True)


def tilted_rotation(grip_yaw_deg, axis, tilt_deg):
    """수직 자세에서 닫히는 축(공구 x)을 중심으로 tilt_deg 숙임. 부호는 공구 z 가 손잡이와 더 직각이 되는 쪽."""
    r0 = vertical_rotation(grip_yaw_deg)
    if tilt_deg <= 0:
        return r0
    x0 = r0.apply([1.0, 0.0, 0.0])
    best = None
    for sgn in (1.0, -1.0):
        r = Rotation.from_rotvec(x0 * math.radians(sgn * tilt_deg)) * r0
        score = abs(float(np.dot(r.apply([0.0, 0.0, 1.0]), axis)))
        if best is None or score < best[0]:
            best = (score, r)
    return best[1]


def to_euler(rot):
    """두산 ZYZ (deg). 수직 하향(b=180)은 짐벌락이라 기존 규약 [0, 180, c] 로 맞춘다."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a, b, c = rot.as_euler('ZYZ', degrees=True)
    if abs(abs(b) - 180.0) < 1e-6:
        return [0.0, 180.0, float((-(a - c) + 180.0) % 360.0 - 180.0)]
    return [float(a), float(b), float(c)]


def tcp_from_tip(tip, rot, tip_below_tcp):
    """손끝 점 → TCP 위치 (공구 z 는 손끝 방향)."""
    return np.asarray(tip, float) - tip_below_tcp * rot.apply([0.0, 0.0, 1.0])


def lowest_pad_z(tip_z, rel_pitch_deg, pad_half):
    """손가락 패드가 손잡이 기울기를 따라 놓이지 않으면 한쪽 끝이 더 내려간다."""
    return tip_z - pad_half * abs(math.tan(math.radians(rel_pitch_deg)))


def under_utensil_top(xy, others, reach, own_top_z=None, min_gap=3.0):
    """xy 에서 reach 안을 지나는 다른 수저(아래 깔린 것) 윗면 z 의 최댓값. 없으면 None.
    own_top_z 가 있으면 그보다 min_gap 넘게 낮은 수저만 (나란히 누운 옆 수저는 바닥이 아니다)."""
    best = None
    for o in others or ():
        h, a, L = np.asarray(o['head'], float), np.asarray(o['axis'], float), float(o['length'])
        t = float(np.clip((np.asarray(xy[:2], float) - h[:2]) @ a[:2] / max(1e-9, a[:2] @ a[:2]), 0.0, L))
        p = h + t * a
        if own_top_z is not None and p[2] > own_top_z - min_gap:
            continue
        if np.hypot(*(p[:2] - np.asarray(xy[:2], float))) <= reach:
            best = p[2] if best is None else max(best, p[2])
    return best


def plan_grasp(line, cls, layout, support_z, dishes=(), grip_from_head=None, grip_yaw_for_handle=None,
               tip_below_tcp=72.0, others=()):
    """→ dict(tip, tcp, rot, euler, grip_yaw, tilt, t, pitch, rel_pitch, handle_in_tool) 또는 (None, 이유).
    support_z(xy) → 그 xy 의 지지면 z. dishes: [{'xy', 'radius', 'rim_top_z'}] (그릇·접시 테두리).
    others: 다른 수저 3D 축 [{'head', 'axis', 'length'}] — 잡는 점 아래 깔린 수저 윗면을 바닥으로 본다.
    높이 (11-30 실물: 다른 숟가락 위에 비스듬히 걸친 숟가락을 윗면 − 2 mm 로 잡다가 미끄러져 놓침):
      손끝 = max(아래 바닥 + flat_grasp_z, 잡는 점 손잡이 아랫면(윗면 − handle_thick) − below_bottom).
      손가락이 손잡이 두께 전체를 감싸 눌러 빠지지 않게. 'bottom_above_tip' 은 놓을 때 쓴다."""
    c = cfg_of(layout)
    head = np.asarray(line['head'], float)
    axis = np.asarray(line['axis'], float)
    axis = axis / np.linalg.norm(axis)
    length = float(line['length'])
    hax = np.asarray(line.get('handle_axis', axis), float)       # 잡는 구간 손잡이 방향 (마스크 긴 축, 여러 장 평균)
    hax = hax / np.linalg.norm(hax)
    if hax @ axis < 0:
        hax = -hax
    pitch = pitch_deg(hax)
    heading = handle_heading_deg(hax)
    yaw = grip_yaw_for_handle(heading) if grip_yaw_for_handle else (90.0 - heading + 90.0) % 180.0 - 90.0
    tilt = min(abs(pitch), c['tilt_max_deg']) if abs(pitch) > c['tilt_start_deg'] else 0.0
    rot = tilted_rotation(yaw, hax, tilt)
    z_tool = rot.apply([0.0, 0.0, 1.0])
    rel = 90.0 - math.degrees(math.acos(min(1.0, abs(float(np.dot(z_tool, hax))))))   # 패드와 손잡이 사이 기울기
    nominal = (grip_from_head or {}).get(cls, 0.5 * c['nominal_length_mm'])
    t0 = nominal * length / c['nominal_length_mm']
    ts = np.arange(c['t_min_frac'] * length, c['t_max_frac'] * length + 1e-6, c['step_mm'])
    if ts.size == 0:
        return None, 'too_short'
    open_mm = utensil_open_mm(cls, layout, line.get('handle_width'))
    flat = abs(pitch) <= c['flat_pitch_deg']
    anchor_shift = 0.0
    if not flat and c['anchor']:                       # 기울어진 수저: 기울기·xy 는 비전, 높이는 가장 낮은 끝을 그 아래 면에
        ends = (head, head + length * axis)
        low_end = min(ends, key=lambda v: v[2])
        floor_low = support_z(low_end[:2])
        for d in dishes:
            if 'floor_z' in d and np.hypot(*(low_end[:2] - np.asarray(d['xy'][:2], float))) < float(d['radius']):
                floor_low = max(floor_low, float(d['floor_z']))
        shift = floor_low + c['end_top_mm'] - low_end[2]
        # 11-30 실물(국그릇 안 숟가락): 숟가락 머리는 얇고 오목해 윗면이 바닥 + 3 mm 정도인데 손잡이 두께(10)로 맞추니
        # +9 mm 올려 잡아 놓침. 또 휜 수저는 곧은 축을 끝까지 늘이면 실제보다 낮다. → 위로 올리는 맞춤은 anchor_up_max_mm 까지만
        shift = min(shift, c['anchor_up_max_mm'])
        if abs(shift) <= c['anchor_max_mm']:            # 너무 크면 낮은 끝이 떠 있는 경우로 보고 비전 높이 그대로
            anchor_shift = shift
            head = head + np.array([0.0, 0.0, shift])
    closing = rot.apply([1.0, 0.0, 0.0])
    closing_h = np.array([closing[0], closing[1]])
    closing_h = closing_h / max(1e-9, np.linalg.norm(closing_h))
    why = 'no_safe_point'
    # 단계: 'inside'(그릇 안에서만 찾기) → 'any'(밖·테두리 위 포함). prefer_inside 가 꺼지면 'outside' → 'any'
    contained = any(np.hypot(*((head + t * axis)[:2] - np.asarray(d['xy'][:2], float))) < float(d['radius'])
                    for d in dishes for t in ts)
    if not c['inside_grasp']:
        stages = ('outside',)
    elif contained and c['inside_only']:
        # 11-30 사용자 결정: 그릇 안에 걸친 수저는 그릇 안에서만 잡는다 (손잡이 끝·테두리 위 잡기는 높이가 자주 모자람)
        # 12-01 사용자 결정: 그릇 안에서 못 잡으면(손잡이가 중심에서 비켜 안벽에 걸림 등) 손잡이 끝에서 머리 쪽으로
        # end_grasp_from_end_mm 떨어진 점을 같은 기울기 자세로 잡아 뺀다
        stages = ('inside', 'end') if c['end_grasp'] else ('inside',)
    elif c['prefer_inside']:
        stages = ('inside', 'any')
    else:
        stages = ('outside', 'any')
    t_end = max(0.0, length - c['end_grasp_from_end_mm'])
    for stage in stages:
        inside_ok = stage != 'outside'
        for t in ([t_end] if stage == 'end' else sorted(ts, key=lambda v: abs(v - t0))):
            top = head + t * axis
            floor_here = support_z(top[:2])
            floor_kind = 'surface'                     # 바닥이 무엇인가: 식탁·선반 면 / 그릇 바닥 / 아래 깔린 수저
            for d in dishes:
                if 'floor_z' in d and np.hypot(*(top[:2] - np.asarray(d['xy'][:2], float))) < float(d['radius']):
                    if float(d['floor_z']) > floor_here:
                        floor_here, floor_kind = float(d['floor_z']), 'dish'
            reach = 0.5 * open_mm + c['finger_thick_mm']
            under = under_utensil_top(top, others, reach, own_top_z=top[2])
            if under is not None and float(under) > floor_here:   # 아래 깔린 수저 위가 바닥
                floor_here, floor_kind = float(under), 'utensil'
            bottom = top[2] - c['handle_thick_mm']     # 잡는 점 손잡이 아랫면 (비전 윗면 − 두께)
            if flat and bottom <= floor_here + c['flat_on_floor_mm']:   # 바닥에 누운 평평한 수저: 아랫면 = 바닥
                bottom = min(bottom, floor_here)        # (비전 높이 치우침에 흔들리지 않게). 다른 수저 위에 평평하게 얹힌
                                                        # 수저(아랫면이 바닥보다 높음)는 비전 아랫면 그대로
            # 11-30 실물(포갠 그릇 안 41° 숟가락): 잡는 높이에서 깊이를 재 보니 손잡이 아랫면이 손끝보다 1.5~3.5 mm 위 →
            # 둥근 손가락 끝이 얕게 물어 놓침. 기울어진 수저는 더 깊이 감싼다 (below_bottom_tilted_mm)
            below = c['below_bottom_mm'] if flat else c['below_bottom_tilted_mm']
            tip_z = max(floor_here + c['flat_grasp_z_mm'], bottom - below)
            tip = np.array([top[0], top[1], tip_z])
            low = lowest_pad_z(tip[2], rel, c['pad_half_mm'])
            tcp = tcp_from_tip(tip, rot, tip_below_tcp)
            floor = support_z(tip[:2])
            # 지지면·실행기 손끝 하한(TCP 수직 기준): 조금 모자라면(깊이 잡음) 그만큼 올려 잡고, 많이 모자라면 다른 점
            raise_by = max(0.0, floor + c['surface_clear_mm'] - low,
                           floor + tip_below_tcp + c['surface_clear_mm'] - tcp[2])
            if raise_by > c['max_raise_mm']:
                why = 'below_surface'
                continue
            tip = tip + np.array([0.0, 0.0, raise_by + 1e-6])
            low += raise_by
            tcp = tcp_from_tip(tip, rot, tip_below_tcp)
            where, blocked = 'outside', False
            for d in dishes:
                centre = np.asarray(d['xy'][:2], float)
                if np.hypot(*(tip[:2] - centre)) >= float(d['radius']) + c['pad_half_mm']:
                    continue
                if low >= float(d['rim_top_z']) + c['rim_clear_mm']:
                    where = 'above_rim'
                    continue
                if not inside_ok:
                    blocked, why = True, 'inside_dish_below_rim'
                    break
                lift, why_in = inside_fits(tip, low, closing_h, d, c, open_mm)
                if lift is None:
                    blocked, why = True, why_in
                    break
                tip, low = tip + np.array([0.0, 0.0, lift]), low + lift        # 그릇 바닥에 누운 수저: 바닥 위 여유만큼
                tcp = tcp_from_tip(tip, rot, tip_below_tcp)
                where = 'inside_dish'
            if blocked or (stage == 'inside' and where != 'inside_dish'):
                continue
            tcp = tcp + center_shift(rot, layout)       # 손가락 가운데가 잡는 점에 오도록
            return {'tip': tip, 'tcp': tcp, 'rot': rot, 'euler': to_euler(rot),
                    'grip_yaw': yaw, 'tilt': tilt, 't': float(t), 'pitch': pitch, 'rel_pitch': rel,
                    'handle_in_tool': rot.inv().apply(hax), 'length': length, 'where': where, 'end_grasp': stage == 'end',
                    'open_mm': open_mm, 'flat': flat, 'anchor_shift': anchor_shift,
                    'bottom_above_tip': float(max(bottom, floor_here) - tip[2]),
                    'floor_kind': floor_kind, 'on_floor': bool(flat and bottom <= floor_here)}, ''
    return None, why


def inside_fits(tip, low, closing_h, dish, c, open_mm=None):
    """그릇 안으로 손가락을 넣어 잡을 수 있나 → (올릴 높이 mm, '') 또는 (None, 이유).
    벌린 두 손가락이 그 높이의 안벽 안, 몸체는 테두리 위(손끝 깊이 ≤ finger_reach), 손끝은 안쪽 바닥 + 여유 위
    (조금 모자라면 max_raise 까지 올려 잡음 — 바닥에 누운 수저)."""
    lift = 0.0
    if 'floor_z' in dish:
        need = float(dish['floor_z']) + c['floor_clear_mm'] - low
        # 11-30 실물: 휜 숟가락(머리는 바닥에 눕고 손잡이는 가파름)을 곧은 선으로 보면 그릇 안 구간이 실제보다 낮게,
        # 때로는 바닥 아래로 계산된다. 수저는 바닥 아래에 있을 수 없으니 바닥 + 여유로 올려 잡는다 (inside_lift_max_mm 까지)
        if need > c['inside_lift_max_mm']:
            return None, 'inside_floor'
        lift = max(0.0, need)
    tip = tip + np.array([0.0, 0.0, lift])
    depth_below_rim = float(dish['rim_top_z']) - tip[2]
    if depth_below_rim > c['finger_reach_mm']:
        return None, 'inside_too_deep'
    inner_r = float(dish['radius']) - c['wall_thick_mm'] - c['wall_slope'] * max(0.0, depth_below_rim)
    span = c['finger_span_mm'] if open_mm is None else open_mm       # 미리 좁힌 폭으로 내려가므로 그 폭 기준
    half = 0.5 * span + c['finger_thick_mm'] + c['wall_margin_mm']
    centre = np.asarray(dish['xy'][:2], float)
    for sgn in (1.0, -1.0):
        if np.hypot(*(tip[:2] + sgn * half * closing_h - centre)) > inner_r:
            return None, 'inside_wall'
    return lift, ''


def level_rotation(handle_in_tool, handle_target=(0.0, -1.0, 0.0), level_max_deg=35.0):
    """그리퍼 안 수저 방향(공구 좌표)이 handle_target(수평)이 되는 그리퍼 회전. 공구 z 가 가장 아래를 보는 해를 고르고,
    수직에서 level_max_deg 이상 기울여야 하면 그만큼만 (수직 자세와 구면 보간)."""
    a_t = np.asarray(handle_in_tool, float)
    a_t = a_t / np.linalg.norm(a_t)
    tgt = np.asarray(handle_target, float)
    tgt = tgt / np.linalg.norm(tgt)
    x_t = np.array([1.0, 0.0, 0.0])                    # 닫히는 축 (손잡이와 직각)
    a_t = a_t - np.dot(a_t, x_t) * x_t
    a_t /= np.linalg.norm(a_t)
    A = np.column_stack((x_t, a_t, np.cross(x_t, a_t)))
    best = None
    for sx in (1.0, -1.0):
        x_b = sx * np.cross(tgt, [0.0, 0.0, 1.0])
        x_b /= np.linalg.norm(x_b)
        B = np.column_stack((x_b, tgt, np.cross(x_b, tgt)))
        R = B @ A.T
        down = float(R[:, 2] @ DOWN)
        if best is None or down > best[0]:
            best = (down, Rotation.from_matrix(R), x_b)
    _, r_full, x_b = best
    angle = math.degrees(math.acos(float(np.clip(r_full.apply([0.0, 0.0, 1.0]) @ DOWN, -1.0, 1.0))))
    if angle <= level_max_deg + 1e-9:
        return r_full, angle
    y_b = np.cross(DOWN, x_b)
    r_vert = Rotation.from_matrix(np.column_stack((x_b, y_b, DOWN)))
    frac = level_max_deg / angle
    r = Slerp([0.0, 1.0], Rotation.concatenate([r_vert, r_full]))([frac])[0]
    return r, level_max_deg


def plan_place(held, dst_xy, support_z, layout, tip_below_tcp=72.0, handle_target=(0.0, -1.0, 0.0),
               head_edge_y=None, place_tip_z=None):
    """수평으로 놓을 TCP·자세. head_edge_y 가 있으면 머리 끝이 그 선에 오도록 y 를 옮긴다 (수저 구역 규칙)."""
    c = cfg_of(layout)
    rot, angle = level_rotation(held['handle_in_tool'], handle_target, c['level_max_deg'])
    xy = np.asarray(dst_xy, float).copy()
    if head_edge_y is not None:
        xy[1] = head_edge_y + held['t'] * float(np.asarray(handle_target, float)[1])
    elif held.get('length'):
        # 12-01 실물: dst_xy = 수저 가운데. 잡은 점(머리에서 t)을 그대로 dst 에 두면, 손잡이 끝 쪽을 잡은 수저(끝 잡기,
        # t 127 / 길이 137)는 가운데가 머리 쪽(+y)으로 ~58 mm 치우쳐 놓였다. 잡은 점 = 가운데 + (t − 길이/2)·손잡이 방향
        hdir = np.asarray(handle_target, float)[:2]
        xy = xy + (float(held['t']) - 0.5 * float(held['length'])) * hdir
    if 'bottom_above_tip' in held:                     # 11-30: 쥔 손잡이 아랫면이 놓을 면 + 여유에 오게 (공중에서 떨구지 않게)
        tip_z = max(support_z(xy) + c['place_bottom_clear_mm'] - float(held['bottom_above_tip']),
                    support_z(xy) + c['place_min_tip_mm'])
    else:
        tip_z = (support_z(xy) + float(place_tip_z)) if place_tip_z is not None else support_z(xy) + 2.0
    tip_z += c['pad_half_mm'] * math.sin(math.radians(angle))           # 기운 패드의 낮은 끝이 닿지 않게
    guard = support_z(xy) + c['place_surface_clear_mm'] + tip_below_tcp * (1.0 - math.cos(math.radians(angle)))
    tip_z = max(tip_z, guard)                          # 실행기 손끝 하한(TCP 수직 기준)을 넘지 않게: 그만큼 위에서 놓음
    tip = np.array([xy[0], xy[1], tip_z])
    return {'tip': tip, 'tcp': tcp_from_tip(tip, rot, tip_below_tcp) + center_shift(rot, layout), 'rot': rot,
            'euler': to_euler(rot), 'level_angle': angle}
