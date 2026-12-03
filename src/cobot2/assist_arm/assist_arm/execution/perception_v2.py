"""인식 v2 연동 (노션 '인식 v2 출력 형식 제안', 2026-11-28 Claude).

은상 인식 서비스의 새 요청 접두사 `all2:` / `shelf2:` 응답(물체당 숫자 10개)을 읽고,
선반 수저를 종류별 가상 칸(U1~U6)에 배정하고, 선반 그릇 더미를 DB 재고와 대조한다.
ROS 를 쓰지 않는 순수 함수만 둔다 (단위 시험용).

물체 한 개당 10개: [x, y, z_top, score, class_idx, fill, yaw_deg, size_mm, stack_state, uncertain]
  - x, y, z_top 은 카메라 좌표(mm). z_top 은 윗면(그릇은 테두리 꼭대기) 점.
  - yaw_deg 는 카메라 x축 기준 수저 '손잡이 끝 쪽' 방향 (그 밖 0).
  - stack_state: 0 단독 · 1 다른 물체 위 · 2 다른 물체 아래 · 3 겹쳤는데 위아래 모름
  - uncertain: 0 확실 · 1 애매
"""

import math

import numpy as np

V2_FIELDS = 10
UTENSILS = ('spoon', 'fork')
STACK_ALONE, STACK_TOP, STACK_UNDER, STACK_UNKNOWN = 0, 1, 2, 3


def parse_v2(flat, classes, to_base):
    """flat: 서비스 응답 float 배열. to_base(camera_xyz) → 베이스 xyz, to_base_dir(camera_dir) 는 아래 함수로.
    반환: [{'cls','xyz','score','fill','yaw','size','stack_state','uncertain'}]. yaw 는 베이스 기준 손잡이 방향(도)."""
    out = []
    flat = list(flat)
    for i in range(0, len(flat) - V2_FIELDS + 1, V2_FIELDS):
        x, y, z, score, k, fill, yaw_cam, size, stack_state, uncertain = flat[i:i + V2_FIELDS]
        k = int(round(k))
        if not 0 <= k < len(classes):
            continue
        base = np.asarray(to_base([x, y, z]), float)
        d = {'cls': classes[k], 'xyz': base, 'score': float(score), 'fill': float(fill),
             'size': float(size), 'stack_state': int(round(stack_state)), 'uncertain': bool(round(uncertain))}
        if classes[k] in UTENSILS:
            # 카메라 xy 평면의 방향 벡터를 베이스로 옮겨 손잡이 방향 각도를 구한다 (점 두 개의 차)
            r = math.radians(float(yaw_cam))
            tip = np.asarray(to_base([x + 50.0 * math.cos(r), y + 50.0 * math.sin(r), z]), float)
            v = tip[:2] - base[:2]
            d['yaw'] = math.degrees(math.atan2(v[1], v[0])) if np.linalg.norm(v) > 1e-6 else None
        out.append(d)
    return out


def grip_yaw_for_handle(handle_deg):
    """수저 손잡이 방향(베이스, 도) → 수직 하향 그리퍼 yaw (도).
    보관 칸 설정(orientation [0,180,0], handle_toward [0,1]): 손잡이가 +y(90°)일 때 yaw 0.
    그리퍼는 대칭이라 180° 주기로 [−90, 90) 에 맞춘다.
    두산 ZYZ (0, 180, c) 에서 공구 x축의 베이스 각도는 180 − c 이다(rim_pose 의 −atan2 와 같은 이유).
    손잡이 θ 에 대해 공구 x축이 θ − 90 이어야 하므로 c ≡ 90 − θ (mod 180)."""
    return (90.0 - float(handle_deg) + 90.0) % 180.0 - 90.0


def utensil_grip_point(det, frac_from_handle=0.35, default_len=140.0, from_head_mm=None):
    """인식 중심 → 집는 점. yaw 는 손잡이 끝 쪽 방향.
    from_head_mm 이 있으면 머리 끝에서 그 거리 (11-29 실측: 무게중심, storage.utensil_shape),
    없으면 예전 규칙(손잡이 끝에서 길이의 frac_from_handle)."""
    xy = np.asarray(det['xyz'][:2], float)
    yaw = det.get('yaw')
    if yaw is None:
        return xy
    length = float(det.get('size') or default_len) or default_len
    if from_head_mm is not None:
        shift = float(from_head_mm) - 0.5 * length        # 중심에서 손잡이 쪽(+)으로
    else:
        shift = (0.5 - frac_from_handle) * length
    r = math.radians(yaw)
    return xy + shift * np.array([math.cos(r), math.sin(r)])


def in_rect(xy, rect):
    (x0, x1), (y0, y1) = rect
    return min(x0, x1) <= xy[0] <= max(x0, x1) and min(y0, y1) <= xy[1] <= max(y0, y1)


def assign_shelf_utensils(dets, holders, zone=None):
    """선반 수저 → 종류별 가상 칸. holders: config storage.holders ({U1: {type, pos, ...}}).
    반환 (inventory, poses, blocked, reason)
      inventory: {칸: [종류] 또는 []}  — DB 재고로 그대로 쓴다
      poses: {칸: det}                  — 실행기가 집을 실제 위치·방향
      blocked: 집지 않을 수저 수 (아래에 깔림·위아래 모름·애매)
      reason: '' 또는 'shelf_utensil_overflow'(칸보다 많음) / 'shelf_utensil_unknown_overlap'(모르는 겹침)
    배정: 종류별로 x(로봇에서 가까운 쪽)부터 그 종류 칸 이름 순서대로. 위치가 아니라 종류 기준."""
    slots = {}
    for name, cfg in sorted(holders.items()):
        slots.setdefault(cfg.get('type'), []).append(name)
    inventory = {name: [] for name in holders}
    poses = {}
    blocked, reason = 0, ''
    usable = {}
    for d in dets:
        if d['cls'] not in UTENSILS:
            continue
        if zone is not None and not in_rect(d['xyz'][:2], zone):
            continue
        if d.get('stack_state') in (STACK_UNDER, STACK_UNKNOWN) or d.get('uncertain'):
            blocked += 1
            if d.get('stack_state') == STACK_UNKNOWN:
                reason = reason or 'shelf_utensil_unknown_overlap'
            continue
        usable.setdefault(d['cls'], []).append(d)
    for cls, items in usable.items():
        names = slots.get(cls, [])
        items = sorted(items, key=lambda d: (float(d['xyz'][0]), float(d['xyz'][1])))
        if len(items) > len(names):
            reason = 'shelf_utensil_overflow'
            items = items[:len(names)]
        for name, d in zip(names, items):
            inventory[name] = [cls]
            poses[name] = d
    return inventory, poses, blocked, reason


def expected_stack_top_z(stack, items, heights, surface_z):
    """DB 재고(아래→위)로 맨 위 테두리 높이(베이스 z) 계산. 모르는 조합이면 None."""
    if not stack:
        return None
    try:
        z = surface_z + float(items[stack[0]]['rim']['height_mm'])
        for below, above in zip(stack, stack[1:]):
            z += float(heights[above][below])
        return z
    except (KeyError, TypeError):
        return None


def check_shelf_stacks(dets, stacks, inventory, items, heights, surface_z, radius_mm=60.0, tol_mm=8.0):
    """선반 그릇 더미 확인: 인식한 맨 위 종류·높이가 DB 와 맞는지. 반환: 어긋난 더미 설명 목록(빈 목록이면 일치)."""
    problems = []
    for name, cfg in stacks.items():
        stack = list(inventory.get(name, []))
        pos = np.asarray(cfg['pos'][:2], float)
        near = [d for d in dets if np.linalg.norm(np.asarray(d['xyz'][:2], float) - pos) <= radius_mm
                and d['cls'] in ('rice_bowl', 'soup_bowl', 'plate', 'bowl')]
        top = max(near, key=lambda d: float(d['xyz'][2]), default=None)
        if not stack:
            if top is not None:
                problems.append(f'{name}:not_empty')
            continue
        if top is None:
            problems.append(f'{name}:missing')
            continue
        if top['cls'] != 'bowl' and top['cls'] != stack[-1]:
            problems.append(f'{name}:top_{top["cls"]}_db_{stack[-1]}')
            continue
        z = expected_stack_top_z(stack, items, heights, surface_z)
        if z is not None and abs(float(top['xyz'][2]) - z) > tol_mm:
            problems.append(f'{name}:height_{float(top["xyz"][2]) - z:+.0f}mm')
    return problems


def needs_reobserve(dets):
    return any(d.get('uncertain') or d.get('stack_state') == STACK_UNKNOWN for d in dets or ())


def merge_reobserve(first, second, tol_mm=30.0):
    """다시 보기 결과 합치기: 첫 결과에서 애매·위아래 모름인 물체를, 두 번째에서 같은 종류·가까운 위치의
    확실한 결과로 바꾼다. 두 번째에만 있는 물체는 넣지 않는다(첫 시점 기준 유지)."""
    out = []
    used = set()
    for d in first:
        if not (d.get('uncertain') or d.get('stack_state') == STACK_UNKNOWN):
            out.append(d)
            continue
        best = None
        for j, e in enumerate(second):
            if j in used or e['cls'] != d['cls'] or e.get('uncertain') or e.get('stack_state') == STACK_UNKNOWN:
                continue
            dist = float(np.linalg.norm(np.asarray(e['xyz'][:2], float) - np.asarray(d['xyz'][:2], float)))
            if dist <= tol_mm and (best is None or dist < best[0]):
                best = (dist, j, e)
        if best is None:
            out.append(d)
        else:
            used.add(best[1])
            out.append(best[2])
    return out


# ---------------------------------------------------------------------- 12-02 선반 그릇 더미 인식 (위에서 내려다봄)
DISH_KINDS = ('soup_bowl', 'rice_bowl', 'plate')


def stack_candidates(stack_on, max_n, kinds=DISH_KINDS):
    """쌓을 수 있는 모든 더미 [아래 → 위] (stack_on 규칙: 위 → 바로 아래에 올 수 있는 종류). 빈 더미 제외."""
    out, frontier = [], [[k] for k in kinds]
    while frontier:
        nxt = []
        for s in frontier:
            out.append(tuple(s))
            if len(s) < max_n:
                nxt += [s + [k] for k in kinds if s[-1] in (stack_on.get(k) or ())]
        frontier = nxt
    return out


def infer_stack(dets, cfg, items, heights, surface_z, stack_on, tol_mm=12.0, radius_mm=None, prior=None):
    """더미 바로 위에서 본 검출로 더미 구성을 정한다 → (더미 [아래 → 위] 또는 None, 설명).
    - 맨 위 종류: 더미 자리 가까운 그릇 중 위쪽. 밥그릇과 국그릇이 같은 자리(25 mm 안)에 보이면 '국그릇 안 밥그릇'
    - 개수: 맨 위 그릇 안쪽 바닥 높이(비전 z)가 후보 더미의 계산 높이(테두리 − 안쪽 깊이)와 tol 안인 것
    - 밥그릇만 보이면 바로 아래는 밥그릇(또는 없음), 국그릇 고리가 보이면 바로 아래는 국그릇
    - 더미 종류(type)와 맨 아래가 다르면 8 mm 벌점 (사람이 다른 종류를 깐 경우도 허용하되 덜 믿음)
    - 높이로 못 가르는 후보(접시끼리 8 mm 등)가 남으면 그중 DB 기록(prior)과 같은 것을 고른다"""
    pos = np.asarray(cfg['pos'][:2], float)
    r = radius_mm if radius_mm is not None else 60.0
    near = [d for d in dets if d.get('cls') in DISH_KINDS + ('bowl',)
            and float(np.linalg.norm(np.asarray(d['xyz'][:2], float) - pos)) <= r]
    if not near:
        return [], '비어 있음'
    kinds = {d['cls'] for d in near}
    rice = [d for d in near if d['cls'] == 'rice_bowl']
    soup = [d for d in near if d['cls'] == 'soup_bowl']
    nested = bool(rice and soup and min(float(np.linalg.norm(np.asarray(a['xyz'][:2], float) - np.asarray(b['xyz'][:2], float)))
                                         for a in rice for b in soup) <= 25.0)
    if 'plate' in kinds and not (rice or soup):
        top_cls, top = 'plate', [d for d in near if d['cls'] == 'plate']
    elif rice:
        top_cls, top = 'rice_bowl', rice
    elif soup:
        top_cls, top = 'soup_bowl', soup
    else:
        return None, f'종류를 모름 ({sorted(kinds)})'
    z = float(np.median([float(d['xyz'][2]) for d in top]))
    rows = []
    for s in stack_candidates(stack_on, int(cfg.get('max', 3))):
        if s[-1] != top_cls:
            continue
        below = s[-2] if len(s) > 1 else None
        if top_cls == 'rice_bowl' and nested and below != 'soup_bowl':
            continue
        if top_cls == 'rice_bowl' and not nested and below == 'soup_bowl':
            continue
        rim = expected_stack_top_z(list(s), items, heights, surface_z)
        depth = ((items.get(top_cls) or {}).get('rim') or {}).get('inner_depth_mm')
        if rim is None or depth is None:
            continue
        err = abs(z - (rim - float(depth)))
        rows.append((err + (0.0 if s[0] == cfg.get('type') else 8.0), err, s))
    rows.sort()
    desc = f"맨 위 {top_cls}{' (국그릇 안)' if nested else ''}, 안쪽 바닥 z {z:.1f}"
    if not rows or rows[0][1] > tol_mm:
        return None, desc + ' → 맞는 더미가 없음'
    close = [row for row in rows if row[0] - rows[0][0] < 6.0 and row[1] <= tol_mm]
    if len(close) > 1:
        same = [row for row in close if prior is not None and list(row[2]) == list(prior)]
        if same:
            return list(same[0][2]), desc + f' → {list(same[0][2])} (높이로 못 갈라 기록을 따름, 차 {same[0][1]:.1f} mm)'
        return None, desc + f' → {list(close[0][2])} / {list(close[1][2])} 구분 안 됨'
    return list(rows[0][2]), desc + f' → {list(rows[0][2])} (차 {rows[0][1]:.1f} mm)'


# ---------------------------------------------------------------------- 12-02 선반 수저 구역 빈자리 (정리 때)
def _seg_dist(a0, a1, b0, b1):
    """2D 선분 사이 최소 거리 (교차하면 0)."""
    a0, a1, b0, b1 = (np.asarray(p, float)[:2] for p in (a0, a1, b0, b1))

    def pt_seg(p, s0, s1):
        d = s1 - s0
        t = 0.0 if float(d @ d) < 1e-9 else float(np.clip((p - s0) @ d / (d @ d), 0.0, 1.0))
        return float(np.linalg.norm(p - (s0 + t * d)))

    def cross(o, p, q):
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    if cross(a0, a1, b0) * cross(a0, a1, b1) < 0 and cross(b0, b1, a0) * cross(b0, b1, a1) < 0:
        return 0.0
    return min(pt_seg(a0, b0, b1), pt_seg(a1, b0, b1), pt_seg(b0, a0, a1), pt_seg(b1, a0, a1))


def utensil_segment(det, default_len=142.0):
    """수저 검출 → 바닥 위 중심선 (머리 끝, 손잡이 끝) xy. 3D 축이 없으면 가운데에서 y 방향 길이만큼."""
    line = det.get('line')
    if line is not None:
        head = np.asarray(line['head'], float)[:2]
        return head, head + float(line['length']) * np.asarray(line['axis'], float)[:2]
    c = np.asarray(det['xyz'], float)[:2]
    return c + [0.0, default_len / 2.0], c - [0.0, default_len / 2.0]


def _new_seg(x, head_edge_y, length):
    return np.array([x, head_edge_y]), np.array([x, head_edge_y - length])


def _fits(x, head_edge_y, length, segments, gap):
    p0, p1 = _new_seg(x, head_edge_y, length)
    return all(_seg_dist(p0, p1, s0, s1) >= gap for s0, s1 in segments)


def pack_count(zone, head_edge_y, length, segments, gap_mm=36.0, step_mm=2.5):
    """지금 배치에 새 수저를 몇 개 더 놓을 수 있나 (왼쪽부터 들어가는 대로: 1차원이라 이 방법이 최대)."""
    (x0, x1), _ = zone
    segs, n = list(segments), 0
    for x in np.arange(x0 + gap_mm / 2.0, x1 - gap_mm / 2.0 + 1e-6, step_mm):
        if _fits(x, head_edge_y, length, segs, gap_mm):
            segs.append(_new_seg(x, head_edge_y, length))
            n += 1
    return n


def free_utensil_x(zone, head_edge_y, length, want_x, segments, gap_mm=48.0, step_mm=2.5, min_gap_mm=None,
                   reserve=0, slot_xs=None):
    """수저 구역에서 새 수저(머리 끝 = head_edge_y, 손잡이 −y)를 놓을 x. 다른 수저 중심선과 gap_mm 이상 떨어진 x 중
    want_x(정해진 칸 x)에 가장 가까운 것, 없으면 min_gap_mm(12-02: 36) 이상인 곳. reserve: 이 뒤에 더 놓을 수저 수 —
    여기 놓고 나서도 그만큼 더 들어갈 자리가 남는 x 만 고른다. 없으면 None.
    gap 48 = 손가락·머리 반폭(~24) + 이웃 반폭(~20) + 여유, 36 = 손가락 바깥(~24) + 이웃 손잡이 반폭(~7) + 여유(~5)."""
    (x0, x1), _ = zone
    gaps = [gap_mm] + ([min_gap_mm] if min_gap_mm is not None and min_gap_mm < gap_mm else [])
    floor = min(gaps)
    def ok_reserve(x):
        return reserve <= 0 or pack_count(zone, head_edge_y, length,
                                          list(segments) + [_new_seg(x, head_edge_y, length)], floor, step_mm) >= reserve
    for gap in gaps:
        grid = [float(x) for x in np.arange(x0 + floor / 2.0, x1 - floor / 2.0 + 1e-6, step_mm)]
        xs = [x for x in grid if _fits(x, head_edge_y, length, segments, gap)]
        if slot_xs is None:
            for x in sorted(xs, key=lambda v: abs(v - want_x)):
                if ok_reserve(x):
                    return x
            continue
        # 12-03 실물: U2(140) 자리가 차서 옆 포크에서 36 mm 떨어진 첫 자리 x 328 을 골라 끝 칸(U6 340)보다 −x 로 치우쳐
        # 옆 포크에 붙음. 원래 칸에 들어가면 그대로, 아니면 칸 위치(U1~U6 x) → 빈 구간 가운데 순으로 원래 칸에 가까운 것
        if _fits(float(want_x), head_edge_y, length, segments, gap) and ok_reserve(float(want_x)):
            return float(want_x)
        cands = [float(v) for v in slot_xs if x0 <= float(v) <= x1 and _fits(float(v), head_edge_y, length, segments, gap)]
        runs, cur = [], []
        for x in xs:                                    # 들어가는 격자 점의 연속 구간 → 가운데
            if cur and x - cur[-1] > step_mm * 1.5:
                runs.append(cur)
                cur = []
            cur.append(x)
        if cur:
            runs.append(cur)
        mids = [0.5 * (r[0] + r[-1]) for r in runs]
        for x in sorted(cands, key=lambda v: abs(v - want_x)) + sorted(mids, key=lambda v: abs(v - want_x)):
            if ok_reserve(x):
                return x
    return None


def plan_local_space(zone, head_edge_y, length, segments, want_x, count=1, gap_mm=48.0, min_gap_mm=36.0,
                     step_mm=2.5, tol_mm=2.0):
    """12-02 사용자 요청: 선반 수저를 칸에 맞춰 전부 다시 놓지 말고, 넣을 자리를 정한 뒤 그 자리 양옆 수저만 비켜 놓는다.
    zone ((x0, x1), _), segments: 지금 수저 중심선들. want_x: 원래 넣을 칸 x. count: 만들 자리 수.
    자리 t 마다: 새 수저는 양옆 수저와 gap_mm, 비켜 놓는 수저끼리는 min_gap_mm 이상. 왼쪽 수저는 t 에서 멀어지는
    쪽으로 필요한 만큼만 밀리고(사슬), 구역 끝을 넘으면 그 t 는 안 됨. 옮기는 수저 수 → 옮기는 거리 합 → want_x 와의
    거리 순으로 고른다. → (자리 x 목록, [(수저 번호, 새 x)] 옮기는 순서대로) 또는 None (못 만듦).
    순서: 왼쪽으로 비키는 수저는 가장 왼쪽부터, 오른쪽은 가장 오른쪽부터 (먼저 옮길 수저의 도착 자리가 비어 있게)."""
    (x0, x1), _ = zone
    lo, hi = x0 + 17.5, x1 - 17.5                  # 칸 중심 범위 (utensil_zone = 칸 x ± 17.5)
    pos = {i: float(np.mean([s[0][0], s[1][0]])) for i, s in enumerate(segments)}
    orig = dict(pos)
    spots = []
    for _k in range(int(count)):
        best = None
        # 자리 후보는 free_utensil_x 와 같은 격자 (놓을 때 그 자리를 그대로 찾게)
        for t in np.arange(x0 + min_gap_mm / 2.0, x1 - min_gap_mm / 2.0 + 1e-6, step_mm):
            t = float(t)
            if any(abs(t - x) < gap_mm for x in spots):
                continue
            new, ok = dict(pos), True
            for side in (-1.0, 1.0):
                chain = sorted((i for i in pos if (pos[i] - t) * side >= 0.0 and not (pos[i] == t and side > 0)),
                               key=lambda i: abs(pos[i] - t))
                bound = t + side * gap_mm
                for i in chain:
                    x = pos[i]
                    if (x - bound) * side < 0.0:          # 너무 가까움 → 바깥으로 bound 까지
                        x = bound
                        if x < lo - 1e-6 or x > hi + 1e-6:  # 옮길 자리가 구역 밖 (안 옮기는 수저는 지금 자리 그대로)
                            ok = False
                            break
                    new[i] = x
                    bound = x + side * min_gap_mm
                    for sx in spots:                       # 이미 만든 자리는 넘지 않음
                        if abs(x - sx) < gap_mm:
                            ok = False
                if not ok:
                    break
            if not ok:
                continue
            moved = [i for i in new if abs(new[i] - pos[i]) > tol_mm]
            cost = (len(moved), sum(abs(new[i] - pos[i]) for i in moved), abs(t - float(want_x)))
            if best is None or cost < best[0]:
                best = (cost, t, new)
        if best is None:
            return None
        spots.append(best[1])
        pos = best[2]
    moves = [i for i in pos if abs(pos[i] - orig[i]) > tol_mm]
    left = sorted((i for i in moves if pos[i] < orig[i]), key=lambda i: pos[i])
    right = sorted((i for i in moves if pos[i] > orig[i]), key=lambda i: -pos[i])
    return spots, [(i, pos[i]) for i in left + right]


def plan_shelf_arrangement(slot_xs, head_edge_y, length, segments, tol_mm=8.0):
    """선반 수저를 정해진 칸 x(U1~U6, 50 mm 간격)로 옮기는 계획 → [(수저 번호, 칸 x)] (옮길 것만, 옮기는 순서대로).
    각 수저는 가까운 빈 칸에 하나씩(x 순서대로) 배정. 머리·손잡이 끝이 칸 선에서 tol 안이면 그대로 둔다.
    도착 칸 근처에 아직 안 옮긴 수저가 있으면 그것을 먼저 옮길 수 있는 순서로 정렬한다."""
    order = sorted(range(len(segments)), key=lambda i: float(np.mean([segments[i][0][0], segments[i][1][0]])))
    free = sorted(float(x) for x in slot_xs)
    assign = {}
    for i in order:
        cx = float(np.mean([segments[i][0][0], segments[i][1][0]]))
        if not free:
            break
        x = min(free, key=lambda v: abs(v - cx))
        free.remove(x)
        assign[i] = x
    moves = [i for i, x in assign.items()
             if max(abs(float(segments[i][0][0]) - x), abs(float(segments[i][1][0]) - x)) > tol_mm]
    out, placed = [], {i for i in assign if i not in moves}
    pending = list(moves)
    while pending:
        progress = False
        for i in list(pending):
            x = assign[i]
            others = [segments[j] for j in range(len(segments)) if j != i and j not in placed]
            others += [_new_seg(assign[j], head_edge_y, length) for j in placed]
            if _fits(x, head_edge_y, length, others, 30.0):
                out.append((i, x))
                placed.add(i)
                pending.remove(i)
                progress = True
        if not progress:                                # 서로 자리를 막으면 남은 것은 그대로 (사람 확인)
            break
    return out
