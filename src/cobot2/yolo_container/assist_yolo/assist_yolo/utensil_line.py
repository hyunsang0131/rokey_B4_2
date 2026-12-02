"""수저 3D 축·기울기·위아래 (ROS·cv2 없이 numpy 만, 단위 시험용). 2026-11-30 Claude.

분할 마스크 + 정렬된 깊이(mm) + 카메라 내부 파라미터 → 수저마다
  head        머리 끝 3D 점 (카메라 좌표, mm, 수저 윗면)
  axis        머리 → 손잡이 끝 단위 벡터 (카메라 좌표)
  length      길이 mm
  uncertain   축·머리 방향을 믿기 어려우면 True (로봇은 집지 않는다)
겹친 수저는 교차점에서 각자 축의 깊이를 비교해 위(카메라에 가까운 쪽)/아래를 정한다.
"""
import numpy as np

STACK_ALONE, STACK_TOP, STACK_UNDER, STACK_UNKNOWN = 0, 1, 2, 3


def deproject(us, vs, z, intr):
    fx, fy, cx, cy = intr['fx'], intr['fy'], intr['ppx'], intr['ppy']
    return np.column_stack(((us - cx) * z / fx, (vs - cy) * z / fy, z))


def project(pts, intr):
    pts = np.atleast_2d(pts)
    return np.column_stack((pts[:, 0] / pts[:, 2] * intr['fx'] + intr['ppx'],
                            pts[:, 1] / pts[:, 2] * intr['fy'] + intr['ppy']))


def _line_dist(pts, c, a):
    d = pts - c
    return np.linalg.norm(d - np.outer(d @ a, a), axis=1)


def ransac_line(pts, thr=6.0, iters=300, min_span=30.0, rng=None):
    """3D 직선 (중심 c, 단위 방향 a, 인라이어 마스크). 점이 모자라면 None."""
    rng = np.random.default_rng(0) if rng is None else rng
    n = len(pts)
    if n < 20:
        return None
    best = None
    for _ in range(iters):
        i, j = rng.integers(0, n, 2)
        v = pts[j] - pts[i]
        L = np.linalg.norm(v)
        if L < min_span:
            continue
        a = v / L
        inl = _line_dist(pts, pts[i], a) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 20:
        return None
    for _ in range(2):                                 # PCA 다듬기
        c = pts[best].mean(0)
        _, _, vt = np.linalg.svd(pts[best] - c, full_matrices=False)
        a = vt[0] / np.linalg.norm(vt[0])
        best = _line_dist(pts, c, a) < thr
    c = pts[best].mean(0)
    return c, a, best


def head_side(mask, p0_uv, e_uv, bins=12):
    """마스크 폭 분포로 머리 쪽 판단. 반환 (부호, 폭 비율): +1 이면 이미지 축 e_uv 의 + 쪽 끝이 머리."""
    vs, us = np.nonzero(mask)
    rel = np.column_stack((us, vs)) - p0_uv
    s = rel @ e_uv
    lo, hi = np.percentile(s, [2, 98])
    if hi - lo < 10:
        return 0, 1.0
    counts, _ = np.histogram(s, bins=bins, range=(lo, hi))
    k = max(2, bins // 4)
    a, b = counts[:k].mean(), counts[-k:].mean()
    ratio = max(a, b) / max(1e-6, min(a, b))
    return (1 if b > a else -1), float(ratio)


def fit_utensil(mask, depth, intr, z_range=(100.0, 1500.0), thr=6.0, extent_mm=25.0,
                min_len=70.0, max_len=220.0, min_head_ratio=1.15, rng=None):
    """수저 하나의 3D 축. 실패하면 None, 애매하면 uncertain=True."""
    vs, us = np.nonzero(mask)
    if len(us) < 30:
        return None
    z = depth[vs, us].astype(float)
    ok = (z > z_range[0]) & (z < z_range[1])
    if ok.sum() < 30:
        return None
    pts = deproject(us[ok].astype(float), vs[ok].astype(float), z[ok], intr)
    fit = ransac_line(pts, thr=thr, rng=rng)
    if fit is None:
        return None
    c, a, inl = fit
    near = _line_dist(pts, c, a) < extent_mm          # 머리(오목한 숟가락 머리·포크 날)까지 길이에 포함
    t = (pts[near] - c) @ a
    t0, t1 = np.percentile(t, [1, 99])
    length = float(t1 - t0)
    uv0, uv1 = project(np.vstack((c + t0 * a, c + t1 * a)), intr)
    e = uv1 - uv0
    e_len = np.linalg.norm(e)
    sign, ratio = head_side(mask, uv0, e / max(e_len, 1e-6)) if e_len > 1 else (0, 1.0)
    if sign >= 0:                                     # +쪽(t1)이 머리 → 손잡이 방향은 −a
        head, axis = c + t1 * a, -a
    else:
        head, axis = c + t0 * a, a
    uncertain = bool(sign == 0 or ratio < min_head_ratio or not (min_len <= length <= max_len)
                     or inl.mean() < 0.3)
    width = handle_width_mm(mask, head, axis, length, intr)
    fit = {'head': head, 'axis': axis, 'length': length}
    hax = handle_axis(mask, fit, intr)
    return {'head': head, 'axis': axis, 'length': length, 'handle_width': width,
            'handle_axis': hax if hax is not None else axis, 'inliers': int(inl.sum()),
            'inlier_ratio': float(inl.mean()), 'head_ratio': ratio, 'uncertain': uncertain}


def handle_width_mm(mask, head, axis, length, intr, frac=(0.45, 0.95), bins=8):
    """손잡이 구간(머리에서 길이의 frac)의 폭 mm: 축에 직각인 마스크 너비(픽셀) × 깊이 / 초점거리의 중앙값.
    손가락이 수평으로 닫히며 잡는 것은 이 폭이다. 못 재면 None."""
    vs, us = np.nonzero(mask)
    if len(us) < 20:
        return None
    ts = np.linspace(frac[0] * length, frac[1] * length, bins + 1)
    pts = head + np.outer(ts, axis)
    uv = project(pts, intr)
    e = uv[-1] - uv[0]
    if np.linalg.norm(e) < 5:
        return None
    e = e / np.linalg.norm(e)
    nrm = np.array([-e[1], e[0]])
    rel = np.column_stack((us, vs)) - uv[0]
    s, w = rel @ e, rel @ nrm
    widths = []
    seg = np.linalg.norm(uv[-1] - uv[0]) / bins
    for k in range(bins):
        sel = (s >= k * seg) & (s < (k + 1) * seg)
        if sel.sum() < 5:
            continue
        px = float(np.percentile(w[sel], 95) - np.percentile(w[sel], 5)) + 1.0
        z = float(pts[k, 2] + pts[k + 1, 2]) / 2.0
        widths.append(px * z / (0.5 * (intr['fx'] + intr['fy'])))
    return float(np.median(widths)) if widths else None


def handle_axis(mask, fit, intr, frac=(0.45, 0.95)):
    """잡는 구간(머리에서 길이의 frac) 손잡이의 3D 방향 (머리→손잡이 쪽). 방향은 분할 마스크의 긴 축(깊이보다 안정,
    휜 숟가락도 그 구간 방향), 기울기는 3D 축의 깊이. 못 구하면 None."""
    vs, us = np.nonzero(mask)
    if len(us) < 30:
        return None
    head, axis, length = fit['head'], fit['axis'], fit['length']
    ends = project(np.vstack((head + frac[0] * length * axis, head + frac[1] * length * axis)), intr)
    e = ends[1] - ends[0]
    seg = np.linalg.norm(e)
    if seg < 8:
        return None
    e = e / seg
    rel = np.column_stack((us, vs)) - ends[0]
    s = rel @ e
    w = rel @ np.array([-e[1], e[0]])
    sel = (s >= 0) & (s <= seg) & (np.abs(w) < 40)
    if sel.sum() < 20:
        return None
    pts2 = np.column_stack((us[sel], vs[sel])).astype(float)
    c2 = pts2.mean(0)
    _, _, vt = np.linalg.svd(pts2 - c2, full_matrices=False)
    d2 = vt[0] if vt[0] @ e >= 0 else -vt[0]         # 손잡이 끝 쪽으로
    a2, b2 = c2 - 0.35 * seg * d2, c2 + 0.35 * seg * d2
    za, _ = depth_on_line_at(fit, a2, intr)
    zb, _ = depth_on_line_at(fit, b2, intr)
    pa = deproject(np.array([a2[0]]), np.array([a2[1]]), np.array([za]), intr)[0]
    pb = deproject(np.array([b2[0]]), np.array([b2[1]]), np.array([zb]), intr)[0]
    v = pb - pa
    n = np.linalg.norm(v)
    return None if n < 1e-6 else v / n


def average_axes(axes):
    """같은 수저의 여러 장 방향 평균 (부호 맞춤)."""
    axes = [np.asarray(a, float) for a in axes if a is not None]
    if not axes:
        return None
    ref = axes[0]
    s = sum(a if a @ ref >= 0 else -a for a in axes)
    return s / np.linalg.norm(s)


def _dilate(mask, r=2):
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(mask, dy, 0), dx, 1)
    return out


def depth_on_line_at(fit, uv, intr, step=2.0):
    """축 위에서 이미지 점 uv 에 가장 가깝게 투영되는 점의 카메라 깊이(z)."""
    ts = np.arange(0.0, fit['length'] + step, step)
    pts = fit['head'] + np.outer(ts, fit['axis'])
    proj = project(pts, intr)
    k = int(np.argmin(np.linalg.norm(proj - uv, axis=1)))
    return float(pts[k, 2]), float(np.linalg.norm(proj[k] - uv))


def drop_contained(cands, min_frac=0.6):
    """같은 수저를 한 번 더 잡은 부분 검출 빼기 (11-30 실물: 포크 전체 0.80 + 포크 머리만 0.68 이 영상의 약 40 % 에서
    함께 나옴. 상자 IoU 가 0.5 라 NMS·지지 검사를 통과). 같은 종류이고 마스크의 min_frac 이상이 점수가 더 높은
    검출 마스크 안에 있으면 버린다. 가려서 나뉜 조각(서로 거의 안 겹침)은 그대로 남는다."""
    keep = []
    for c in sorted(cands, key=lambda c: -float(c['score'])):
        area = max(1, int(c['mask'].sum()))
        if any(k['label'] == c['label'] and (k['mask'] & c['mask']).sum() / area >= min_frac for k in keep):
            continue
        keep.append(c)
    return keep


def merge_fragments(cands, depth, intr, min_touch=15, gain_mm=15.0):
    """다른 수저에 가려 두 조각으로 나뉜 수저 합치기 (11-30 실물: 숟가락 목 위에 포크 → 손잡이·머리 두 조각).
    cands: [{'mask', 'label', 'score', 'box'}]. 같은 종류 두 조각이 같은 다른 수저(가린 것)에 둘 다 닿아 있고, 합친
    마스크의 3D 축이 애매하지 않고 길이가 정상이며 각 조각보다 gain_mm 넘게 길면 하나로 합친다. 반환: 새 목록."""
    cands = list(cands)
    dil = [_dilate(c['mask']) for c in cands]
    changed = True
    while changed:
        changed = False
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                a, b = cands[i], cands[j]
                if a['label'] != b['label']:
                    continue
                cover = [k for k in range(len(cands)) if k not in (i, j)
                         and (dil[k] & dil[i]).sum() >= min_touch and (dil[k] & dil[j]).sum() >= min_touch]
                if not cover:
                    continue
                union = a['mask'] | b['mask']
                f = fit_utensil(union, depth, intr)
                if f is None or f['uncertain']:
                    continue
                parts = [fit_utensil(m, depth, intr) for m in (a['mask'], b['mask'])]
                longest = max([p['length'] for p in parts if p is not None] or [0.0])
                if f['length'] < longest + gain_mm:
                    continue
                box = [min(a['box'][0], b['box'][0]), min(a['box'][1], b['box'][1]),
                       max(a['box'][2], b['box'][2]), max(a['box'][3], b['box'][3])]
                cands[i] = {**a, 'mask': union, 'box': box, 'score': max(a['score'], b['score']), 'merged': True}
                del cands[j]
                dil[i] = _dilate(union)
                del dil[j]
                changed = True
                break
            if changed:
                break
    return cands


def side_by_side(a, b, max_angle_deg=15.0, min_sep_mm=25.0):
    """12-02 실물: 로봇이 자리에 37 mm 간격으로 나란히 놓은 숟가락·포크(틈 ~4 mm)의 마스크가 맞닿아 '겹침, 위아래 모름'
    → 정리에서 둘 다 안 집음. 두 축이 거의 평행(max_angle 안)하고 축 사이 거리가 min_sep 이상이면 나란히 놓인 것.
    (같은 방향으로 포갠 수저는 축이 거의 겹쳐 거리 < 10 mm, 가로질러 포갠 수저는 평행이 아님)"""
    ha, aa = np.asarray(a['head'], float), np.asarray(a['axis'], float)
    hb, ab = np.asarray(b['head'], float), np.asarray(b['axis'], float)
    aa, ab = aa / np.linalg.norm(aa), ab / np.linalg.norm(ab)
    if abs(float(aa @ ab)) < np.cos(np.radians(max_angle_deg)):
        return False
    ma = ha + 0.5 * float(a['length']) * aa
    mb = hb + 0.5 * float(b['length']) * ab
    d = mb - ma
    sep = float(np.linalg.norm(d - float(d @ aa) * aa))
    return sep >= min_sep_mm


def stack_states(fits, masks, intr, min_overlap=15, dz_min=4.0, max_px=60.0):
    """겹친 수저 쌍마다 교차점에서 카메라에 가까운 쪽이 위. 반환: 수저마다 0/1/2/3.
    max_px: 교차점이 축에서 이만큼(픽셀) 안이어야 축 깊이를 믿는다. 11-30: 25 → 60 (포크 머리가 넓어 겹친 곳이
    포크 축에서 37~39 px 떨어져 '모름'이 됐다. 평평한 수저는 머리 폭 안에서 깊이가 거의 같다)."""
    n = len(fits)
    state = [STACK_ALONE] * n
    dil = [_dilate(m) for m in masks]
    for i in range(n):
        for j in range(i + 1, n):
            if fits[i] is None or fits[j] is None:
                continue
            ov = dil[i] & dil[j]
            if ov.sum() < min_overlap:
                continue
            vs, us = np.nonzero(ov)
            uv = np.array([us.mean(), vs.mean()])
            zi, di = depth_on_line_at(fits[i], uv, intr)
            zj, dj = depth_on_line_at(fits[j], uv, intr)
            if abs(zi - zj) < dz_min and side_by_side(fits[i], fits[j]):
                continue                               # 12-02: 나란히 붙어 놓인 수저(같은 높이) — 겹친 게 아님
            if di > max_px or dj > max_px or abs(zi - zj) < dz_min:
                top, under = None, None
            else:
                top, under = (i, j) if zi < zj else (j, i)
            for k in (i, j):
                if top is None:
                    state[k] = STACK_UNKNOWN
                elif k == top and state[k] != STACK_UNDER:
                    state[k] = STACK_TOP if state[k] != STACK_UNKNOWN else STACK_UNKNOWN
                elif k == under:
                    state[k] = STACK_UNDER
    return state


def held_points(masks, depth, intr, near_max=320.0, erode=4, max_pts=400):
    """쥔 수저 (11-30): 손목 카메라 가까이(near_max mm 안) 있는 마스크 중 가장 가까운 것의 윗면 3D 점 (카메라 좌표 mm).
    가장자리 깊이가 배경과 섞이지 않게 마스크를 erode 픽셀 깎는다. 점이 많으면 고르게 max_pts 개로. 없으면 None."""
    best, best_n = None, 0
    for m in masks:
        core = ~_dilate(~m, erode) if erode else m
        vs, us = np.nonzero(core)
        if len(us) < 30:
            continue
        z = depth[vs, us].astype(float)
        ok = (z > 0) & (z < near_max)
        # 가까운 점이 마스크 대부분이어야 쥔 수저 (11-30: 바닥 수저 마스크가 쥔 수저 아래로 겹쳐 잡히던 것 제외)
        if ok.sum() < 30 or ok.mean() < 0.5:
            continue
        if ok.sum() > best_n:
            best, best_n = (us[ok], vs[ok], z[ok]), int(ok.sum())
    if best is None:
        return None
    us, vs, z = best
    pts = deproject(us.astype(float), vs.astype(float), z, intr)
    if len(pts) > max_pts:
        pts = pts[np.linspace(0, len(pts) - 1, max_pts).astype(int)]
    return pts


def encode(fits, states, scores, class_idx):
    """서비스 응답: 수저마다 15개 [head xyz, axis xyz, length, score, class_index, stack_state, uncertain,
    handle_width(mm, 못 재면 -1), handle_axis xyz (잡는 구간 손잡이 방향)]."""
    out = []
    for f, st, sc, k in zip(fits, states, scores, class_idx):
        if f is None:
            continue
        w = f.get('handle_width')
        out += [*map(float, f['head']), *map(float, f['axis']), float(f['length']), float(sc), float(k),
                float(st), 1.0 if f['uncertain'] else 0.0, float(w) if w else -1.0,
                *map(float, f.get('handle_axis', f['axis']))]
    return out
