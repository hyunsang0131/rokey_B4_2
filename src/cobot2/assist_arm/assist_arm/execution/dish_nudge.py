"""포개 담긴 그릇 안에서 밀기 (2026-11-30 Claude). ROS 없이 numpy 만.

국그릇 안에 밥그릇이 들어 있으면 밥그릇 테두리를 로봇 쪽에서 잡을 때 바깥 손가락이 들어갈 틈이 국그릇 안벽과
밥그릇 테두리 사이뿐이다. 밥그릇이 로봇 쪽으로 쏠려 있으면 틈이 모자라 못 잡는다(11-30 실물).
→ 닫은 손가락을 밥그릇 중앙으로 내려 수평으로 먼 쪽 안벽까지 가서 그 벽을 먼 쪽(반지름 방향)으로 밀어, 밥그릇을 국그릇
   먼 쪽 벽으로 옮긴 뒤 잡는다. 바깥에서 두 그릇 사이로 손가락을 넣지 않으므로 안전하다.

좌표: 로봇 베이스 xy (mm). 잡는 점 = 안쪽 그릇 중심에서 베이스 쪽으로 반지름만큼 (robot_io.rim_pose 와 같음).
"""
import numpy as np


def radial(xy):
    v = np.asarray(xy, float)
    n = float(np.linalg.norm(v))
    return np.array([1.0, 0.0]) if n < 1e-9 else v / n


def near_gap(inner_xy, outer_xy, r_in, wall_r):
    """잡는 점(안쪽 그릇의 베이스 쪽 테두리)에서 베이스 쪽으로 바깥 그릇 안벽까지 거리 (mm)."""
    d = radial(inner_xy)
    g = np.asarray(inner_xy, float) - r_in * d - np.asarray(outer_xy, float)
    # |g − t·d| = wall_r 의 양의 해 t
    b = float(g @ d)
    c = float(g @ g) - wall_r ** 2
    disc = b * b - c
    if disc < 0:
        return 0.0
    return max(0.0, b + float(np.sqrt(disc)))


def room_far(inner_xy, outer_xy, r_in, wall_r):
    """안쪽 그릇을 베이스에서 먼 쪽(반지름 방향)으로 바깥 그릇 벽에 닿을 때까지 옮길 수 있는 거리 (mm)."""
    d = radial(inner_xy)
    p = np.asarray(inner_xy, float) - np.asarray(outer_xy, float)
    R = wall_r - r_in
    b = float(p @ d)
    c = float(p @ p) - R ** 2
    disc = b * b - c
    return 0.0 if disc < 0 else max(0.0, -b + float(np.sqrt(disc)))


def nested_pairs(dets, items, tol_mm=15.0):
    """[(안쪽 det, 바깥 det)] — 안쪽 그릇 중심이 바깥 그릇 안(반지름 차 + tol)에 있고 바깥이 더 큰 테두리 식기."""
    out = []
    for a in dets:
        ra = ((items.get(a['cls']) or {}).get('rim') or {}).get('radius_mm')
        if not ra:
            continue
        best = None
        for b in dets:
            rb = ((items.get(b['cls']) or {}).get('rim') or {}).get('radius_mm')
            if b is a or not rb or rb <= ra:
                continue
            dist = float(np.linalg.norm(np.asarray(a['xyz'][:2], float) - np.asarray(b['xyz'][:2], float)))
            if dist <= rb - ra + tol_mm and (best is None or dist < best[1]):
                best = (b, dist)
        if best:
            out.append((a, best[0]))
    return out


def plan_inside_push(inner_xy, outer_xy, r_in, r_out, cfg):
    """→ dict. cfg: outer_wall_mm(바깥 그릇 벽), inner_wall_mm(안쪽 그릇 벽), need_mm(바깥 손가락에 필요한 틈), margin_mm,
    max_push_mm, finger_half_mm(닫은 손가락 반폭), inner_slope, depth_below_rim_mm(손끝이 안쪽 그릇 테두리에서 내려간 깊이).
    목표: 안쪽 그릇을 '바깥 그릇 중심에서 로봇 반대쪽(반지름 방향)으로 벽에 닿은 자리'로 옮긴다. 그 자리가 잡는 쪽 틈이
    가장 넓다. 미는 방향은 지금 위치 → 그 자리 (11-30 실물: 밥그릇이 옆(y)으로 12 mm 쏠려 반지름 방향으로는 밀 데가
    없었음). 필요한 만큼만(+ margin) 민다."""
    inner, outer = np.asarray(inner_xy, float), np.asarray(outer_xy, float)
    wall_r = float(r_out) - float(cfg['outer_wall_mm'])
    # 12-02 실물: 틈을 바깥 그릇 테두리 높이에서만 쟀는데, 손가락 끝은 바깥 테두리보다 아래(안쪽 그릇 잡는 깊이 − 포갬 높이)
    # 까지 내려가고 그 높이의 바깥 안벽은 기울기만큼 안쪽 → 틈 계산은 손끝 높이 안벽(wall_tip), 밀어 보낼 자리는 테두리(wall_r)
    wall_tip = wall_r - float(cfg.get('outer_wall_drop_mm', 0.0))
    gap0 = near_gap(inner, outer, r_in, wall_tip)
    need = float(cfg['need_mm'])
    d = radial(inner)
    target = outer + max(0.0, wall_r - float(r_in)) * d
    vec = target - inner
    dist = float(np.linalg.norm(vec))
    info = {'gap_before': gap0, 'need': need, 'room': dist, 'target': target}
    if gap0 >= need:
        return {**info, 'push': False, 'mm': 0.0, 'gap_after': gap0, 'u': d}
    if dist < 1.0:
        return {**info, 'push': False, 'mm': 0.0, 'gap_after': gap0, 'u': d, 'no_room': True}
    u = vec / dist
    t_need = dist
    for t in np.linspace(0.0, dist, 200):
        if near_gap(inner + t * u, outer, r_in, wall_tip) >= need:
            t_need = float(t)
            break
    mm = min(t_need + float(cfg['margin_mm']), dist + 2.0, float(cfg['max_push_mm']))
    gap1 = near_gap(inner + min(mm, dist) * u, outer, r_in, wall_tip)
    # 11-30 실물: 먼 쪽 안벽 가까이로 바로 내려가다 손가락 끝이 테두리·기운 안벽에 걸려 밥그릇이 들썩임
    # → 안쪽 그릇 **중앙**으로 내려간 뒤 수평으로 안벽까지 가서 민다.
    #   손끝 높이의 안벽 반지름 = 테두리 안쪽 반지름 − 기울기 × (테두리에서 내려간 깊이)
    wall_at_tip = float(r_in) - float(cfg['inner_wall_mm']) - float(cfg.get('inner_slope', 0.35)) * float(
        cfg.get('depth_below_rim_mm', 0.0))
    reach = max(0.0, wall_at_tip - float(cfg['finger_half_mm']))   # 중앙에서 손가락 면이 벽에 닿을 때까지
    start = inner.copy()
    end = start + (reach + mm) * u
    return {**info, 'push': True, 'u': u, 'mm': float(mm), 'gap_after': gap1, 'start': start, 'end': end,
            'enough': gap1 >= need, 'wall_at_tip': wall_at_tip, 'reach': reach}
