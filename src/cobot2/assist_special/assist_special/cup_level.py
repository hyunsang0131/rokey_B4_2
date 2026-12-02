"""컵 안쪽 depth 로 채운 높이 재기 + 따르기 회차 판단 (ROS 없음, 순수 계산).

설계 (특수 동작 설계 문서, 물 따르기):
  - 컵 바로 위 수직 관찰 자세에서 멈춘 뒤 잰다.
  - 컵 안쪽 원판(안지름 반지름의 inner_ratio=60%) 픽셀 depth 중앙값 → 안쪽 면(바닥 또는 돌멩이 윗면) 높이
  - 테두리: 반지름 rim_ratio 0.9~1.1 띠에서 가까운 20% 중앙값
  - 채운 높이 h = (빈 컵 바닥 높이) 와 (지금 안쪽 면 높이) 의 차이 (베이스 z, mm)
  - 넘침 방지: h_max = 안쪽 깊이 − rim_margin_mm(15). 다음 회차 예측 h + Δh > h_max 면 더 붓지 않음.

입력은 '비전이 주는 컵 좌표 + depth 이미지 + 카메라 내부값 + 카메라 자세'. 실제 인식은 아직이라
FakeCupLevel(시뮬레이터)로 같은 인터페이스를 흉내 낸다.
"""
import numpy as np

from scipy.spatial.transform import Rotation


def pose_matrix(posx):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler('ZYZ', posx[3:6], degrees=True).as_matrix()
    T[:3, 3] = posx[:3]
    return T


def base_to_pixel(p_base, T_g2c, posx, intr):
    """베이스 점(mm) → (u, v, 카메라 z mm). 카메라 뒤면 None"""
    T_b2c = pose_matrix(posx) @ T_g2c
    pc = np.linalg.inv(T_b2c) @ np.r_[np.asarray(p_base, float)[:3], 1.0]
    if pc[2] <= 1e-6:
        return None
    return (intr['fx'] * pc[0] / pc[2] + intr['ppx'], intr['fy'] * pc[1] / pc[2] + intr['ppy'], float(pc[2]))


def camera_to_base_z(u, v, z_cam, T_g2c, posx, intr):
    pc = np.array([(u - intr['ppx']) * z_cam / intr['fx'], (v - intr['ppy']) * z_cam / intr['fy'], z_cam, 1.0])
    return float((pose_matrix(posx) @ T_g2c @ pc)[2])


def ring_depths(depth, u, v, r_in_px, r_out_px, min_mm=150.0, max_mm=1500.0):
    h, w = depth.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    rr = np.hypot(xx - u, yy - v)
    m = (rr >= r_in_px) & (rr <= r_out_px)
    d = depth[m].astype(float)
    return d[(d > min_mm) & (d < max_mm)]


def measure_cup(depth, intr, T_g2c, posx, cup_xyz, inner_radius_mm, inner_ratio=0.6, rim_ratio=(0.9, 1.15),
                min_pixels=80, depth_scale=1.0):
    """depth 한 장으로 컵 안쪽 면·테두리 높이 (베이스 z mm).
    cup_xyz: 비전이 준 컵 위치 (x, y 는 중심, z 는 아무 값 — 화면 투영용으로 테두리 근처 z 를 주면 정확)
    → dict(inner_z, rim_z, n_inner, ok, reason)"""
    pix = base_to_pixel(cup_xyz, T_g2c, posx, intr)
    if pix is None:
        return {'ok': False, 'reason': '컵이 카메라 뒤'}
    u, v, zc = pix
    h, w = depth.shape[:2]
    if not (0 <= u < w and 0 <= v < h):
        return {'ok': False, 'reason': f'컵 중심이 화면 밖 ({u:.0f},{v:.0f})'}
    r_px = inner_radius_mm * intr['fx'] / zc
    d = depth.astype(float) * depth_scale
    inner = ring_depths(d, u, v, 0.0, inner_ratio * r_px)
    if inner.size < min_pixels:
        return {'ok': False, 'reason': f'안쪽 depth 픽셀 부족 ({inner.size})', 'n_inner': int(inner.size)}
    rim = ring_depths(d, u, v, rim_ratio[0] * r_px, rim_ratio[1] * r_px)
    inner_z = camera_to_base_z(u, v, float(np.median(inner)), T_g2c, posx, intr)
    rim_z = None
    if rim.size >= 20:
        near = np.sort(rim)[:max(5, rim.size // 5)]          # 가까운 20% = 테두리 꼭대기
        rim_z = camera_to_base_z(u, v, float(np.median(near)), T_g2c, posx, intr)
    return {'ok': True, 'inner_z': inner_z, 'rim_z': rim_z, 'n_inner': int(inner.size),
            'spread_mm': float(np.percentile(inner, 75) - np.percentile(inner, 25)), 'reason': ''}


class PourPlan:
    """따르기 회차 판단. 빈 컵 측정으로 시작해서 회차마다 update(h) 하고 next_angle() 로 다음 각도를 받는다."""

    def __init__(self, cfg, empty_inner_z, rim_z=None, inner_depth_mm=None):
        self.c = cfg
        self.floor_z = float(empty_inner_z)
        depth = inner_depth_mm if inner_depth_mm is not None else (
            (rim_z - empty_inner_z) if rim_z is not None else float(cfg['cup_inner_depth_mm']))
        self.depth = float(depth)
        self.h_lo = self.depth * float(cfg['target_fill'][0])
        self.h_hi = self.depth * float(cfg['target_fill'][1])
        self.h_max = min(self.h_hi, self.depth - float(cfg['rim_margin_mm']))
        self.hist = []                 # (angle, h)
        self.h = 0.0
        self.angle = None

    def level(self, inner_z):
        return float(inner_z) - self.floor_z

    def update(self, angle, h):
        self.hist.append((float(angle), float(h)))
        self.h, self.angle = float(h), float(angle)

    def last_gain(self):
        if not self.hist:
            return None
        prev = self.hist[-2][1] if len(self.hist) >= 2 else 0.0
        return self.hist[-1][1] - prev

    def decide(self):
        """→ ('done' | 'limit' | 'max_rounds' | 'max_angle' | 'continue', 다음 각도 or None)"""
        c = self.c
        if self.h >= self.h_lo:
            return 'done', None
        if len(self.hist) >= int(c['max_rounds']):
            return 'max_rounds', None
        nxt = (float(c['first_angle_deg']) if self.angle is None
               else self.angle + float(c['angle_step_round_deg']))
        if nxt > float(c['max_angle_deg']) + 1e-6:
            if self.angle is not None and self.angle >= float(c['max_angle_deg']) - 1e-6:
                return 'max_angle', None
            nxt = float(c['max_angle_deg'])
        gain = self.last_gain()
        if gain is not None and gain > 0 and self.h + gain > self.h_max:
            return 'limit', None                          # 한 번 더 부으면 상한을 넘을 것 같음
        if self.h >= self.h_max:
            return 'limit', None
        return 'continue', nxt

    def summary(self):
        return {'h_mm': round(self.h, 1), 'h_lo': round(self.h_lo, 1), 'h_hi': round(self.h_hi, 1),
                'h_max': round(self.h_max, 1), 'inner_depth_mm': round(self.depth, 1),
                'rounds': len(self.hist), 'angles': [a for a, _ in self.hist],
                'levels': [round(h, 1) for _, h in self.hist]}


class FakeCupLevel:
    """시뮬레이터: 따른 각도에 따라 돌멩이가 쌓인다. measure() 는 실제 함수와 같은 dict 를 준다."""

    def __init__(self, floor_z=-2.8 + 8.0, inner_depth_mm=80.0, flow_angle_deg=95.0, gain_mm_per_deg=0.9,
                 stock_mm=55.0, noise_mm=1.0, seed=0):
        self.floor_z, self.depth = floor_z, inner_depth_mm
        self.flow, self.gain, self.stock = flow_angle_deg, gain_mm_per_deg, stock_mm
        self.noise, self.rng = noise_mm, np.random.default_rng(seed)
        self.h = 0.0
        self.max_seen = flow_angle_deg

    def pour(self, angle):
        """이번 회차 최대 각도까지 기울였다 → 지난 최대 각도보다 더 기울인 만큼만 새로 나온다 (돌멩이 덩어리)"""
        if angle > self.max_seen:
            dh = min((angle - self.max_seen) * self.gain, self.stock)
            self.stock -= dh
            self.h += dh
            self.max_seen = angle

    def measure(self, *_a, **_k):
        n = float(self.rng.normal(0, self.noise))
        return {'ok': True, 'inner_z': self.floor_z + self.h + n, 'rim_z': self.floor_z + self.depth,
                'n_inner': 500, 'spread_mm': 3.0, 'reason': 'fake'}
