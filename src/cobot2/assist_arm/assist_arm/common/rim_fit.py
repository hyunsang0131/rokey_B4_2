"""Segmentation 마스크 3D 점 → 둥근 식기 윗면 테두리 원의 중심 (12-01, 형님: 테두리를 따서 인식 정확도)

비전(tableware_seg_depth_rim_v3, Real_Ultra_Choijong)의 camera_xyz_m 은 마스크 안 '가까운 깊이' 점들의 중앙값이라
비스듬히 보면 카메라 쪽 벽·테두리로 쏠린다(컵 15~25 mm). 비전이 같이 보내는 pts_cam_m(마스크 점 일부)을
베이스 좌표로 바꿔 → 가장 높은 띠(테두리 윗면) 점만 골라 → 수평면 원 맞춤 → 그 중심을 카메라 좌표로 되돌림.
반지름이 실측과 많이 다르면 실측 반지름 고정 원 맞춤, 그것도 안 되면 원래 값 그대로.
"""
import numpy as np

# 바깥 테두리 반지름 mm (실측: 컵 Ø75~76, 밥그릇 Ø110, 국그릇 Ø139, 접시 Ø228)
CENTROID_CLASSES = ('tissue',)
FIXED_TOL_CLASSES = ('rice_bowl', 'soup_bowl', 'plate', 'bowl')   # 12-02: 안쪽 벽이 섞여 작게 맞춰지는 것 방지
RIM_RADIUS_MM = {'cup': 37.5, 'rice_bowl': 55.0, 'soup_bowl': 69.5, 'plate': 114.0, 'bowl': 60.0}


def _fit_free(xy):
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:2]
    r = float(np.sqrt(max(sol[2] + c @ c, 0.0)))
    return c, r


def _fit_fixed(xy, r, c0, iters=20):
    c = np.asarray(c0, float).copy()
    for _ in range(iters):
        d = xy - c
        n = np.linalg.norm(d, axis=1) + 1e-9
        res = n - r
        J = -d / n[:, None]
        step, *_ = np.linalg.lstsq(J, -res, rcond=None)
        c += step
        if np.linalg.norm(step) < 0.05:
            break
    return c


def rim_center_base(pts_base, cls, band_mm=8.0, min_pts=12):
    """베이스 mm 점들 → (중심 xyz, 반지름, 방법) | None"""
    r_exp = RIM_RADIUS_MM.get(cls)
    if r_exp is None or pts_base is None or len(pts_base) < min_pts:
        return None
    P = np.asarray(pts_base, float)
    ztop = float(np.quantile(P[:, 2], 0.97))
    top = P[P[:, 2] >= ztop - band_mm]
    if len(top) < min_pts:
        return None
    xy = top[:, :2]
    c, r = _fit_free(xy)
    for _ in range(2):                                   # 원에서 먼 점 빼고 다시
        keep = np.abs(np.linalg.norm(xy - c, axis=1) - r) < 6.0
        if keep.sum() < min_pts:
            break
        xy = xy[keep]
        c, r = _fit_free(xy)
    method = 'free'
    tol = 5.0 if cls in FIXED_TOL_CLASSES else 0.25 * r_exp + 6.0   # 12-02: 그릇은 실측 반지름과 5 mm 넘게 다르면 고정 반지름으로
    if abs(r - r_exp) > tol:
        c = _fit_fixed(top[:, :2], r_exp, top[:, :2].mean(0))
        r, method = r_exp, 'fixed_r'
        res = np.abs(np.linalg.norm(top[:, :2] - c, axis=1) - r_exp)
        if float(np.median(res)) > 8.0:
            return None
    return np.r_[c, ztop], float(r), method


def fit_circle(xy, r_exp, min_pts=10):
    """수평 점들 → 원 (중심, 반지름, 방법) | None. 자유 맞춤 뒤 반지름이 실측과 멀면 실측 반지름 고정 맞춤"""
    xy = np.asarray(xy, float)
    if len(xy) < min_pts:
        return None
    c, r = _fit_free(xy)
    for _ in range(2):
        keep = np.abs(np.linalg.norm(xy - c, axis=1) - r) < 6.0
        if keep.sum() < min_pts:
            break
        xy = xy[keep]
        c, r = _fit_free(xy)
    if abs(r - r_exp) <= 0.25 * r_exp + 6.0:
        return c, float(r), 'free'
    c = _fit_fixed(xy, r_exp, xy.mean(0))
    if float(np.median(np.abs(np.linalg.norm(xy - c, axis=1) - r_exp))) > 8.0:
        return None
    return c, float(r_exp), 'fixed_r'


# 물통 실측 (12-02 형님): 몸통 Ø60 높이 105, 나사산 목 Ø40 높이 27 (뚜껑 연 채)
BOTTLE = {'body_r': 30.0, 'neck_r': 20.0, 'neck_h': 27.0}


def bottle_centers(Pb):
    """물통 마스크 베이스 점들 → {'body': 몸통 중심 xyz, 'neck': 목(입구) 중심 xyz, 'top_z'} (못 맞추면 None 항목)
    잡기는 몸통 중심, 따르기는 입구 중심 기준. 높이로 두 부분을 나눔: 맨 위 27 mm = 목, 그 아래 = 몸통"""
    P = np.asarray(Pb, float)
    if len(P) < 20:
        return None
    ztop = float(np.quantile(P[:, 2], 0.97))
    neck = P[P[:, 2] >= ztop - BOTTLE['neck_h'] + 5.0]
    body = P[(P[:, 2] < ztop - BOTTLE['neck_h'] - 3.0) & (P[:, 2] > ztop - BOTTLE['neck_h'] - 60.0)]
    out = {'top_z': ztop, 'body': None, 'neck': None}
    fb = fit_circle(body[:, :2], BOTTLE['body_r']) if len(body) else None
    fn = fit_circle(neck[:, :2], BOTTLE['neck_r']) if len(neck) else None
    if fb:
        out['body'] = (np.r_[fb[0], ztop], fb[1], fb[2])
    if fn:
        out['neck'] = (np.r_[fn[0], ztop], fn[1], fn[2])
    return out


def refine_cam_mm(cls, cam_mm, pts_cam_m, T_base_cam):
    """카메라 mm 중심을 테두리 원 중심으로 바꿔 돌려줌 (못 하면 원래 값). T_base_cam: 4x4 (mm)"""
    if pts_cam_m is None or T_base_cam is None or cls not in RIM_RADIUS_MM and cls not in CENTROID_CLASSES \
            and cls != 'bottle':
        return np.asarray(cam_mm, float), None
    if cls == 'bottle':                               # 몸통 중심을 물체 좌표로 (잡는 기준), 목 중심은 정보로
        P = np.asarray(pts_cam_m, float) * 1000.0
        if P.ndim != 2 or P.shape[1] != 3:
            return np.asarray(cam_mm, float), None
        T = np.asarray(T_base_cam, float)
        Pb = (T[:3, :3] @ P.T).T + T[:3, 3]
        bc = bottle_centers(Pb)
        if not bc or (bc['body'] is None and bc['neck'] is None):
            return np.asarray(cam_mm, float), None
        # 12-02: 노란 선반 가까운 자세(위에서 내려봄)에서는 몸통 옆면이 거의 안 보여 몸통 원이 안 맞음 →
        #   세워진 물통은 목과 몸통이 같은 축 → 목(입구) 원 중심을 몸통 중심으로 씀
        if bc['body'] is not None and bc['neck'] is not None and \
                np.linalg.norm(bc['body'][0][:2] - bc['neck'][0][:2]) < 25.0:
            # 12-02: 위에서 볼 때 몸통 원은 ±6 mm 흔들림, 목 원은 안정 → 같은 축이니 둘의 평균
            cb = np.r_[(bc['body'][0][:2] + bc['neck'][0][:2]) / 2.0, bc['body'][0][2]]
            r, method = bc['body'][1], 'bottle_body+neck'
        elif bc['body'] is not None:
            cb, r, method = bc['body']
        else:
            cb, _, m2 = bc['neck']
            r, method = BOTTLE['body_r'], 'neck_axis_' + m2
        Ti = np.linalg.inv(T)
        cam = Ti @ np.r_[cb, 1.0]
        a = np.linspace(0, 2 * np.pi, 36, endpoint=False)
        rings = []
        for part in ('body', 'neck'):
            if bc[part] is not None:
                cc, rr, _ = bc[part]
                rb = np.c_[cc[0] + rr * np.cos(a), cc[1] + rr * np.sin(a), np.full(len(a), cc[2]), np.ones(len(a))]
                rings += (Ti @ rb.T).T[:, :3].round(1).tolist()
        info = {'center_base': np.round(cb, 1).tolist(), 'radius': round(r, 1), 'method': method if method.startswith('bottle') or method.startswith('neck') else 'bottle_body_' + method,
                'ring_cam_mm': rings, 'center_cam_mm': np.round(cam[:3], 1).tolist(),
                'neck_base': None if bc['neck'] is None else np.round(bc['neck'][0], 1).tolist()}
        return cam[:3], info
    if cls in CENTROID_CLASSES:                       # 뽑힌 휴지: seg 영역 전체 점의 수평 중심 (가까운 깊이 쏠림 없이)
        P = np.asarray(pts_cam_m, float) * 1000.0
        if P.ndim != 2 or P.shape[1] != 3 or len(P) < 10:
            return np.asarray(cam_mm, float), None
        T = np.asarray(T_base_cam, float)
        Pb = (T[:3, :3] @ P.T).T + T[:3, 3]
        cb = np.r_[np.median(Pb[:, :2], axis=0), np.quantile(Pb[:, 2], 0.9)]
        cam = np.linalg.inv(T) @ np.r_[cb, 1.0]
        return cam[:3], {'center_base': np.round(cb, 1).tolist(), 'radius': 0.0, 'method': 'seg_centroid',
                         'ring_cam_mm': [], 'center_cam_mm': np.round(cam[:3], 1).tolist()}
    P = np.asarray(pts_cam_m, float) * 1000.0
    if P.ndim != 2 or P.shape[1] != 3:
        return np.asarray(cam_mm, float), None
    T = np.asarray(T_base_cam, float)
    Pb = (T[:3, :3] @ P.T).T + T[:3, 3]
    fit = rim_center_base(Pb, cls)
    if fit is None:
        return np.asarray(cam_mm, float), None
    cb, r, method = fit
    Ti = np.linalg.inv(T)
    cam = Ti @ np.r_[cb, 1.0]
    a = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    ring_b = np.c_[cb[0] + r * np.cos(a), cb[1] + r * np.sin(a), np.full(len(a), cb[2]), np.ones(len(a))]
    ring_c = (Ti @ ring_b.T).T[:, :3]                     # 화면에 그릴 테두리 원 (카메라 mm)
    return cam[:3], {'center_base': np.round(cb, 1).tolist(), 'radius': round(r, 1), 'method': method,
                     'ring_cam_mm': np.round(ring_c, 1).tolist(), 'center_cam_mm': np.round(cam[:3], 1).tolist()}


def block_yaw_deg(pts_base, band_mm=8.0, min_pts=15):
    """직육면체(매직블록) 윗면 점들의 긴 축 방향 (베이스 xy, 도, 0~180) | None — 마스크 PCA"""
    if pts_base is None or len(pts_base) < min_pts:
        return None
    P = np.asarray(pts_base, float)
    ztop = float(np.quantile(P[:, 2], 0.97))
    top = P[P[:, 2] >= ztop - band_mm][:, :2]
    if len(top) < min_pts:
        return None
    w, v = np.linalg.eigh(np.cov((top - top.mean(0)).T))
    if w[1] < 1.3 * w[0]:                    # 거의 정사각형으로 보이면 방향 모름
        return None
    a = v[:, 1]
    return float(np.degrees(np.arctan2(a[1], a[0])) % 180.0)
