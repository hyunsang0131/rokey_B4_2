"""닦기 미러링 (ROS 없음, 순수 계산).

사용자가 식탁 위에서 손으로 닦는 시늉을 하면 그 손 경로(베이스 mm)를 녹화해 두었다가,
delay_sec(기본 5 s) 뒤에 로봇이 매직블록을 쥐고 같은 경로를 식탁 위 hover_mm(5 mm)에서 따라 한다.

여기 있는 것
  HandTrack      : 손 점(손바닥/검지 끝 + 손 전체 점) 시간 버퍼. 녹화 구간 잘라내기, '손이 영역 밖인가' 판정
  process_path   : 녹화 경로 → 로봇 경로 (높이 필터 → 식탁 범위로 자르기 → 선반 제외 → 평활 → 간추리기 → 시간 맞추기)
  hand_clear     : 사람 손·팔 점이 작업 영역(+여유)에서 떨어져 있는지
모든 좌표는 로봇 베이스 mm, 시간은 time.monotonic() 초.
"""
from collections import deque

import numpy as np


# ---------------------------------------------------------------------- 손 점 버퍼
class HandTrack:
    """손 관측 버퍼. add() 에 (t, 대표점 xyz, 손 전체 점 Nx3) 를 넣는다. valid=False 관측도 넣어서 '살아 있음'을 안다."""

    def __init__(self, keep_sec=20.0):
        self.keep_sec = float(keep_sec)
        self.buf = deque()          # (t, xyz(3,) or None, pts(N,3) or None)
        self.last_msg_t = {}        # source → 마지막 메시지 시각 (valid 여부 무관)

    def add(self, t, xyz, pts=None, source='rs'):
        self.last_msg_t[source] = t
        xyz = None if xyz is None else np.asarray(xyz, float)
        if xyz is not None and not np.isfinite(xyz).all():
            xyz = None
        pts = None if pts is None or len(pts) == 0 else np.asarray(pts, float).reshape(-1, 3)
        if pts is not None:
            pts = pts[np.isfinite(pts).all(axis=1)]
        self.buf.append((t, xyz, pts, source))
        while self.buf and t - self.buf[0][0] > self.keep_sec:
            self.buf.popleft()

    def alive(self, now, max_age=1.0, sources=None):
        """손 감시가 살아 있나: 지정 source 중 하나라도 max_age 안에 메시지가 왔으면 True"""
        src = sources or list(self.last_msg_t)
        return any(now - self.last_msg_t.get(s, -1e9) <= max_age for s in src)

    def recent_points(self, now, max_age=0.5):
        """max_age 안에 본 모든 손·팔 점 (M,3). 대표점도 포함"""
        out = []
        for t, xyz, pts, _ in reversed(self.buf):
            if now - t > max_age:
                break
            if xyz is not None:
                out.append(xyz[None, :])
            if pts is not None and len(pts):
                out.append(pts)
        return np.vstack(out) if out else np.zeros((0, 3))

    def path(self, t0, t1, source=None):
        """[t0, t1] 사이 대표점 경로 → (T,), (T,3)"""
        ts, ps = [], []
        for t, xyz, _, s in self.buf:
            if t0 <= t <= t1 and xyz is not None and (source is None or s == source):
                ts.append(t)
                ps.append(xyz)
        return np.array(ts, float), (np.array(ps, float) if ps else np.zeros((0, 3)))


def wipe_segment(ts, ps, table_z, max_height_mm=150.0, still_mm=15.0, still_sec=1.0):
    """녹화 경로에서 '식탁 위에서 손이 움직인 구간' 끝 시각을 찾는다.
    손이 max_height 보다 높이 들리거나 still_sec 동안 still_mm 안에 머물면 닦기가 끝난 것으로 본다.
    → (끝났나, 끝 시각). 아직 진행 중이면 (False, 마지막 시각)"""
    if len(ts) == 0:
        return False, None
    low = ps[:, 2] <= table_z + max_height_mm
    if not low[-1]:                               # 손을 들었다 → 마지막으로 낮았던 시각이 끝
        idx = np.where(low)[0]
        return True, (float(ts[idx[-1]]) if len(idx) else float(ts[-1]))
    t_end = ts[-1]
    win = ts >= t_end - still_sec
    if ts[-1] - ts[0] >= still_sec and win.sum() >= 3:
        span = np.ptp(ps[win, :2], axis=0)
        if np.all(span < still_mm):
            return True, float(ts[win][0])
    return False, float(t_end)


# ---------------------------------------------------------------------- 닦는 기준점 (11-30 형님: 손바닥 중심 → 검지·중지·약지 끝 중심)
TIP_IDS = (8, 12, 16)          # MediaPipe 검지·중지·약지 끝


def three_tip_center(points):
    """손 21점(또는 두 손 42점) 목록 → 첫 손의 검지·중지·약지 끝 평균 (베이스 mm).
    rs_hand 는 3D 가 안 나온 점을 빼고 보내므로, 점 개수가 21 의 배수가 아니면 순서를 믿을 수 없어 None (→ 손바닥으로 대체)"""
    pts = np.asarray(points, float).reshape(-1, 3) if len(points) else np.zeros((0, 3))
    if len(pts) < 21 or len(pts) % 21 != 0:
        return None
    tips = pts[list(TIP_IDS)]
    if not np.isfinite(tips).all():
        return None
    return tips.mean(axis=0)


# ---------------------------------------------------------------------- 경로 가공
def _rdp(pts, eps):
    """Ramer–Douglas–Peucker (2D). 남길 인덱스 목록"""
    n = len(pts)
    if n < 3:
        return list(range(n))
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        p, q = pts[a], pts[b]
        d = q - p
        L = np.linalg.norm(d)
        seg = pts[a + 1:b]
        if L < 1e-9:
            dist = np.linalg.norm(seg - p, axis=1)
        else:
            dist = np.abs(d[0] * (seg[:, 1] - p[1]) - d[1] * (seg[:, 0] - p[0])) / L
        k = int(np.argmax(dist))
        if dist[k] > eps:
            m = a + 1 + k
            keep[m] = True
            stack += [(a, m), (m, b)]
    return list(np.where(keep)[0])


def _smooth(ts, xy, win_sec):
    """시간 창 이동 평균"""
    if win_sec <= 0 or len(ts) < 3:
        return xy.copy()
    out = np.empty_like(xy)
    for i, t in enumerate(ts):
        m = np.abs(ts - t) <= win_sec / 2
        out[i] = xy[m].mean(axis=0)
    return out


def in_box(xy, box):
    lo, hi = box
    return lo[0] <= xy[0] <= hi[0] and lo[1] <= xy[1] <= hi[1]


def process_path(ts, ps, cfg, table_z, bounds, exclude_boxes=()):
    """녹화 경로 → 로봇이 따라갈 경로.

    ts (T,), ps (T,3) 베이스 mm.  bounds = ((xmin, ymin), (xmax, ymax)) 식탁 위 로봇 작업 범위.
    exclude_boxes: 들어가면 안 되는 xy 사각형 목록 (선반 등) — 그 점은 버린다.
    cfg 키: max_height_mm, smooth_sec, rdp_eps_mm, min_step_mm, max_points, max_speed_mms, max_extent_mm, min_length_mm
    → dict(xy (K,2), dt (K,) 각 점까지 걸리는 시간[첫 점 0], length_mm, duration_sec, clipped, dropped, ok, reason)
    """
    c = {'max_height_mm': 150.0, 'smooth_sec': 0.3, 'rdp_eps_mm': 4.0, 'min_step_mm': 8.0, 'max_points': 40,
         'max_speed_mms': 60.0, 'max_extent_mm': 200.0, 'min_length_mm': 40.0, **(cfg or {})}
    res = {'xy': np.zeros((0, 2)), 'dt': np.zeros(0), 'length_mm': 0.0, 'duration_sec': 0.0,
           'clipped': 0, 'dropped': 0, 'ok': False, 'reason': ''}
    ts, ps = np.asarray(ts, float), np.asarray(ps, float)
    if len(ts) < 3:
        res['reason'] = '손 경로가 너무 짧음'
        return res
    order = np.argsort(ts)
    ts, ps = ts[order], ps[order]
    # 1) 식탁 가까이(손이 들린 점 제외) + 유효값
    m = np.isfinite(ps).all(axis=1) & (ps[:, 2] <= table_z + c['max_height_mm'])
    res['dropped'] += int((~m).sum())
    ts, xy = ts[m], ps[m, :2]
    # 2) 선반 등 금지 구역 점 버리기
    if exclude_boxes:
        m = np.array([not any(in_box(p, b) for b in exclude_boxes) for p in xy], bool)
        res['dropped'] += int((~m).sum())
        ts, xy = ts[m], xy[m]
    if len(ts) < 3:
        res['reason'] = '식탁 위 손 경로가 없음'
        return res
    # 3) 평활 (손떨림·깊이 잡음)
    xy = _smooth(ts, xy, c['smooth_sec'])
    # 4) 중심에서 max_extent 안으로 + 식탁 범위로 자르기
    ctr = np.median(xy, axis=0)
    d = xy - ctr
    r = np.linalg.norm(d, axis=1)
    over = r > c['max_extent_mm']
    xy[over] = ctr + d[over] / r[over, None] * c['max_extent_mm']
    lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    clipped = np.clip(xy, lo, hi)
    res['clipped'] = int(over.sum() + np.any(clipped != xy, axis=1).sum())
    xy = clipped
    # 5) 간추리기: 최소 간격 → RDP
    keep_t, keep_xy = [ts[0]], [xy[0]]
    for t, p in zip(ts[1:], xy[1:]):
        if np.linalg.norm(p - keep_xy[-1]) >= c['min_step_mm']:
            keep_t.append(t)
            keep_xy.append(p)
    if np.linalg.norm(xy[-1] - keep_xy[-1]) > 1e-6 and len(keep_xy) > 1:
        keep_t[-1], keep_xy[-1] = ts[-1], xy[-1]
    kt, kxy = np.array(keep_t), np.array(keep_xy)
    idx = _rdp(kxy, c['rdp_eps_mm'])
    kt, kxy = kt[idx], kxy[idx]
    if len(kxy) > c['max_points']:                     # 그래도 많으면 고르게 솎기 (처음·끝 유지)
        sel = np.unique(np.linspace(0, len(kxy) - 1, int(c['max_points'])).round().astype(int))
        kt, kxy = kt[sel], kxy[sel]
    seg = np.linalg.norm(np.diff(kxy, axis=0), axis=1)
    length = float(seg.sum())
    res['length_mm'] = length
    if length < c['min_length_mm'] or len(kxy) < 2:
        res['xy'] = kxy
        res['reason'] = f'움직임이 너무 작음 ({length:.0f} mm)'
        return res
    # 6) 시간: 사람 속도 그대로, 단 max_speed 를 넘는 구간은 늘림
    dt_h = np.diff(kt)
    dt_min = seg / float(c['max_speed_mms'])
    dt = np.maximum(dt_h, dt_min)
    dt = np.maximum(dt, 0.05)
    res.update(xy=kxy, dt=np.r_[0.0, dt], duration_sec=float(dt.sum()), ok=True)
    return res


def default_zigzag(center_xy, size=(120.0, 80.0), rows=3, speed=30.0):
    """경로를 못 얻었을 때 쓰는 기본 지그재그 (설계 문서: 120×80 mm, 3줄)"""
    cx, cy = center_xy
    w, h = size
    ys = np.linspace(cy - h / 2, cy + h / 2, rows)
    pts = []
    for i, y in enumerate(ys):
        xs = (cx - w / 2, cx + w / 2) if i % 2 == 0 else (cx + w / 2, cx - w / 2)
        pts += [(xs[0], y), (xs[1], y)]
    xy = np.array(pts, float)
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    return {'xy': xy, 'dt': np.r_[0.0, seg / speed], 'length_mm': float(seg.sum()),
            'duration_sec': float(seg.sum() / speed), 'clipped': 0, 'dropped': 0, 'ok': True, 'reason': 'default'}


def clip_reach(path, rmax_mm, max_speed=60.0):
    """로봇 베이스에서 rmax 보다 먼 점을 반지름 방향으로 rmax 위로 당긴다 (식탁 높이에서 팔이 닿는 범위).
    겹친 점은 합치고, 영역 꼭짓점도 같이 자른다. → (새 path, 당긴 점 수)"""
    xy = np.asarray(path['xy'], float).copy()
    dt = np.asarray(path['dt'], float).copy() if len(path.get('dt', [])) == len(xy) else np.zeros(len(xy))
    r = np.linalg.norm(xy, axis=1)
    far = r > rmax_mm
    n = int(far.sum())
    if n == 0:
        return path, 0
    xy[far] = xy[far] / r[far, None] * rmax_mm
    keep_xy, keep_dt = [xy[0]], [0.0]
    for p, d in zip(xy[1:], dt[1:]):
        if np.linalg.norm(p - keep_xy[-1]) < 1.0:
            keep_dt[-1] += d
            continue
        keep_xy.append(p)
        keep_dt.append(max(d, np.linalg.norm(p - keep_xy[-2]) / max_speed, 0.05))
    out = dict(path)
    out['xy'] = np.array(keep_xy)
    out['dt'] = np.array(keep_dt)
    seg = np.linalg.norm(np.diff(out['xy'], axis=0), axis=1) if len(keep_xy) > 1 else np.zeros(0)
    out['length_mm'] = float(seg.sum())
    out['duration_sec'] = float(out['dt'].sum())
    if path.get('corners') is not None:
        cs = np.asarray(path['corners'], float)
        rc = np.linalg.norm(cs, axis=1)
        cs[rc > rmax_mm] = cs[rc > rmax_mm] / rc[rc > rmax_mm, None] * rmax_mm
        out['corners'] = cs.round(1).tolist()
    out['clipped'] = int(path.get('clipped', 0)) + n
    return out, n


# ---------------------------------------------------------------------- 사람 안전
def path_region(xy, margin_mm):
    """경로 bbox + margin → ((xmin, ymin), (xmax, ymax))"""
    xy = np.asarray(xy, float)
    return (xy.min(axis=0) - margin_mm, xy.max(axis=0) + margin_mm)


def min_dist_to_path(pts, xy):
    """사람 점들(M,3)과 경로 꺾은선(K,2) 사이 최소 수평 거리 (mm). 점이 없으면 inf"""
    pts = np.asarray(pts, float)
    if len(pts) == 0:
        return float('inf')
    P = pts[:, :2]
    xy = np.asarray(xy, float)
    if len(xy) == 1:
        return float(np.min(np.linalg.norm(P - xy[0], axis=1)))
    best = np.inf
    for a, b in zip(xy[:-1], xy[1:]):
        d = b - a
        L2 = float(d @ d)
        tt = np.clip(((P - a) @ d) / L2, 0, 1) if L2 > 1e-9 else np.zeros(len(P))
        proj = a + tt[:, None] * d
        best = min(best, float(np.min(np.linalg.norm(P - proj, axis=1))))
    return best


def hand_clear(pts, xy, margin_mm, max_height_mm=None, table_z=0.0):
    """사람 손·팔 점이 경로에서 margin_mm 보다 멀리 있으면 True.
    max_height_mm 를 주면 식탁에서 그보다 높은 점은 무시하지 않는다 (높이와 무관하게 수평 거리로 판단 = 보수적)."""
    return min_dist_to_path(pts, xy) > margin_mm


# ---------------------------------------------------------------------- 영역 방식 (손바닥 중심점들 → 사각형 → 지그재그)
def area_zigzag(ts, ps, cfg, table_z, bounds, exclude_boxes=()):
    """손바닥 중심점들의 가운데(중앙값)를 기준으로 손이 움직인 범위를 사각형으로 잡고, 그 안을 지그재그로 고르게 닦는다.
    사각형 방향은 점들의 주축(PCA) — 손을 비스듬히 문질러도 그 방향으로. 범위는 area_percentile(5~95 %)로 튀는 점 무시.
    cfg 키: max_height_mm, area_percentile, area_min_mm [w,h], max_extent_mm, row_step_mm, area_speed_mms
    → process_path 와 같은 dict + center, size_mm, angle_deg"""
    c = {'max_height_mm': 150.0, 'area_percentile': [5.0, 95.0], 'area_min_mm': [60.0, 40.0], 'max_extent_mm': 200.0,
         'row_step_mm': 30.0, 'area_speed_mms': 40.0, **(cfg or {})}
    res = {'xy': np.zeros((0, 2)), 'dt': np.zeros(0), 'length_mm': 0.0, 'duration_sec': 0.0,
           'clipped': 0, 'dropped': 0, 'ok': False, 'reason': ''}
    ps = np.asarray(ps, float).reshape(-1, 3)
    m = np.isfinite(ps).all(axis=1) & (ps[:, 2] <= table_z + c['max_height_mm'])
    xy = ps[m, :2]
    if exclude_boxes and len(xy):
        keep = np.array([not any(in_box(p, b) for b in exclude_boxes) for p in xy], bool)
        xy = xy[keep]
    res['dropped'] = int(len(ps) - len(xy))
    if len(xy) < 5:
        res['reason'] = '식탁 위 손바닥 점이 부족함'
        return res
    ctr = np.median(xy, axis=0)
    d = xy - ctr
    cov = np.cov(d.T) if len(d) > 2 else np.eye(2)
    w, v = np.linalg.eigh(cov)
    ax = v[:, np.argmax(w)]                                   # 긴 축
    if ax[0] < 0:
        ax = -ax
    R = np.array([ax, [-ax[1], ax[0]]])                       # 행: 긴 축, 짧은 축
    loc = d @ R.T
    lo_p, hi_p = c['area_percentile']
    lo = np.percentile(loc, lo_p, axis=0)
    hi = np.percentile(loc, hi_p, axis=0)
    mid = (lo + hi) / 2
    size = np.maximum(hi - lo, c['area_min_mm'])
    size = np.minimum(size, 2 * float(c['max_extent_mm']))
    ctr = ctr + mid @ R                                        # 범위 가운데로 중심 보정
    half = size / 2
    rows = max(2, int(np.ceil(size[1] / float(c['row_step_mm']))) + 1)
    pts = []
    for i, s in enumerate(np.linspace(-half[1], half[1], rows)):
        a, b = (-half[0], half[0]) if i % 2 == 0 else (half[0], -half[0])
        pts += [ctr + np.array([a, s]) @ R, ctr + np.array([b, s]) @ R]
    pts = np.array(pts)
    lo_b, hi_b = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    clipped = np.clip(pts, lo_b, hi_b)
    res['clipped'] = int(np.any(clipped != pts, axis=1).sum())
    pts = clipped
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    dt = np.maximum(seg / float(c['area_speed_mms']), 0.05)
    corners = np.array([ctr + np.array([sx * half[0], sy * half[1]]) @ R
                        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    corners = np.clip(corners, lo_b, hi_b)
    res.update(xy=pts, dt=np.r_[0.0, dt], length_mm=float(seg.sum()), duration_sec=float(dt.sum()), ok=True,
               center=ctr.round(1).tolist(), size_mm=size.round(1).tolist(), corners=corners.round(1).tolist(),
               angle_deg=round(float(np.degrees(np.arctan2(ax[1], ax[0]))), 1))
    return res
